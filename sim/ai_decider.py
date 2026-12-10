"""真 AI 决策器：用 DeepSeek 做 plan 和逐根 decide。

卡片来源通过 card_provider 注入（可为 None）：
  card_provider(cycle, around_time) -> str  返回拼好的经验卡文本。
"""
from __future__ import annotations
import pandas as pd
from . import llm, prompt as P, config as C
from .engine import ZonePlan, BarDecision, EpisodeState


class AIDecider:
    def __init__(self, card_provider=None, around_time: int | None = None,
                 max_tokens_plan=3000, max_tokens_decide=2048, temperature=0.3):
        self.card_provider = card_provider
        self.around_time = around_time
        self.mtp = max_tokens_plan
        self.mtd = max_tokens_decide
        self.temp = temperature
        self.usage = {"prompt": 0, "completion": 0, "calls": 0}
        self.last_cycle = "震荡区间"   # 上一根模型报告的周期，用于选 seed/卡
        self.last_trace = None          # 最近一次调用的回放数据(prompt/卡/原始输出)
        self.stream_sink = None         # 兼容旧接口：callable(piece,kind)
        self.stream_factory = None      # 实盘：callable(phase)->sink，每次调用模型开新的一段
        self.stream_end = None          # 实盘：callable()，一段结束

    def _chat(self, system, user, max_tokens, phase="decide"):
        if self.stream_factory is not None:
            sink = self.stream_factory(phase)
            try:
                return llm.chat_stream(system, user, max_tokens=max_tokens,
                                       temperature=self.temp, on_piece=sink)
            finally:
                if self.stream_end:
                    self.stream_end()
        if self.stream_sink is not None:
            return llm.chat_stream(system, user, max_tokens=max_tokens,
                                   temperature=self.temp, on_piece=self.stream_sink)
        return llm.chat(system, user, max_tokens=max_tokens, temperature=self.temp)

    def _acc(self, usage):
        self.usage["prompt"] += usage.get("prompt_tokens", 0)
        self.usage["completion"] += usage.get("completion_tokens", 0)
        self.usage["calls"] += 1

    def plan(self, warmup: pd.DataFrame) -> ZonePlan:
        system, user = P.build_plan_prompt(warmup)
        d = None
        raw = ""
        for attempt in range(2):  # 偶发空输出 -> 重试一次
            txt, usage = self._chat(system, user, self.mtp, "plan")
            self._acc(usage)
            raw = txt
            try:
                d = llm.extract_json(txt)
                break
            except ValueError:
                continue
        self.last_trace = {"phase": "plan", "system": system, "user": user,
                           "cards_text": "", "raw_output": raw}
        if d is None:
            # 兜底：用 warmup 高低点，周期默认震荡
            upper = float(warmup["high"].tail(50).max())
            lower = float(warmup["low"].tail(50).min())
            self.last_cycle = "震荡区间"
            return ZonePlan("震荡区间", upper, lower, reason="模型两次无JSON，兜底用高低点")
        cycle = d.get("cycle", "震荡区间")
        if cycle not in C.CYCLES:
            cycle = "震荡区间"
        upper = float(d["upper"])
        lower = float(d["lower"])
        if upper < lower:
            upper, lower = lower, upper
        self.last_cycle = cycle
        # 跳过：AI 给的 skip 根数，夹在 [SKIP_MIN, SKIP_MAX]；0 或缺省=不跳
        skip = 0
        try:
            sv = int(d.get("skip", 0) or 0)
            if sv > 0:
                skip = max(C.SKIP_MIN, min(C.SKIP_MAX, sv))
        except (TypeError, ValueError):
            skip = 0
        return ZonePlan(cycle=cycle, upper=upper, lower=lower,
                        reason=str(d.get("reason", ""))[:300], skip=skip)

    def decide(self, ctx: pd.DataFrame, state: EpisodeState) -> BarDecision:
        # 用上一根模型报告的周期选 seed 和卡（第一根用开局 plan 的周期）。
        # 这样不需要为选周期多调一次模型。
        cycle = self.last_cycle
        cards_text = ""
        if self.card_provider is not None:
            cards_text = self.card_provider(cycle, self.around_time) or ""
        state_text = P.state_to_text(state)
        system, user = P.build_decide_prompt(ctx, state_text, cycle, cards_text)
        d = None
        raw = ""
        for attempt in range(2):  # 偶发空输出 -> 重试一次
            txt, usage = self._chat(system, user, self.mtd, "decide")
            self._acc(usage)
            raw = txt
            try:
                d = llm.extract_json(txt)
                break
            except ValueError:
                continue
        # 记回放数据：这步发给 AI 的全文 + 经验卡 + 原始输出
        self.last_trace = {"phase": "decide", "system": system, "user": user,
                           "cards_text": cards_text, "raw_output": raw}
        if d is None:
            return BarDecision("hold", reason="模型两次无JSON，保守不动")
        action = d.get("action", "hold")
        if action not in ("hold", "place_stop", "place_limit", "cancel", "modify", "close"):
            action = "hold"
        # 记下模型本根报告的周期，供下一根选 seed/卡
        rep_cycle = d.get("cycle", "") or ""
        if rep_cycle in C.CYCLES:
            self.last_cycle = rep_cycle
        norm_cycle = rep_cycle if rep_cycle in C.CYCLES else cycle
        return BarDecision(
            action=action,
            side=d.get("side", "") or "",
            entry=_f(d.get("entry")),
            sl=_f(d.get("sl")),
            tp1=_f(d.get("tp1")),
            tp2=_f(d.get("tp2")),
            cycle=norm_cycle,
            reason=str(d.get("reason", ""))[:500],
        )


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


if __name__ == "__main__":
    import random
    from . import data as D
    from .engine import run_episode
    df = D.load_m15()
    rng = random.Random(2026)
    ai = AIDecider()
    ep = run_episode(df, ai, "ep_ai_0001", rng, train_only=True)
    print("周期:", ep.cycle, "上下价:", round(ep.upper, 2), round(ep.lower, 2))
    print("plan理由:", ep.zone_plan_reason)
    print("步数:", len(ep.steps), "结局:", ep.outcome, "R:", ep.result_R)
    print("token用量:", ai.usage)
    # 打印前几步决策看看
    for s in ep.steps[:6]:
        d = s["decision"]
        print(f"  bar{s['bar_index']} {d['action']} {d.get('side','')} "
              f"理由={d['reason'][:40]}")
