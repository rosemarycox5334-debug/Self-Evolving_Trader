"""经验卡：从完整记录抽卡、按周期存 jsonl、发卡（赢3亏3）。

卡只用文件，按周期分文件，不用向量库。
发给 AI 的字段：bars(决策时看到的100根) / cycle / reason / decision / result / lesson。
meta 只给程序用（排重、淘汰）。
"""
from __future__ import annotations
import json
import random
from pathlib import Path
import pandas as pd
from . import config as C, data as D


def _card_file(cycle: str) -> Path:
    return C.CARDS_DIR / f"{cycle}.jsonl"


def _bars_text(df: pd.DataFrame) -> str:
    """把一段 K 线压成紧凑字符串存进卡（隐藏时间）。"""
    out = []
    for _, r in df.iterrows():
        out.append(f"{r['open']:.2f},{r['high']:.2f},{r['low']:.2f},{r['close']:.2f}")
    return ";".join(out)


# ---------- 抽卡 ----------

def extract_cards_from_episode(ep_dict: dict, df: pd.DataFrame,
                               lesson: str = "") -> list[dict]:
    """从一局记录里抽卡。
    规则：把"下单的那一步"做成卡（挂突破单/限价单/改止损止盈/撤单），
    每张卡挂上这局的最终结果 R。hold 不做卡。
    结果由程序给（来自 ep 的最终 R），不由 AI 说。
    """
    cards = []
    cycle = ep_dict.get("cycle", "震荡区间")
    result_R = ep_dict.get("result_R")
    outcome = ep_dict.get("outcome", "")
    if result_R is None:
        return cards  # 没成交的局不产卡

    for s in ep_dict["steps"]:
        if "decision" not in s:   # 跳过 init_zone / rezone 事件行
            continue
        dec = s["decision"]
        act = dec["action"]
        if act not in ("place_stop", "place_limit", "modify", "cancel"):
            continue
        j = s["bar_index"]
        ctx = df.iloc[max(0, j - C.CONTEXT_BARS + 1):j + 1]
        step_cycle = dec.get("cycle") or cycle
        card = {
            "card_id": f"{ep_dict['episode_id']}_b{j}",
            "cycle": step_cycle,
            "bars": _bars_text(ctx),
            "reason": dec.get("reason", ""),
            "decision": {"action": act, "side": dec.get("side", ""),
                         "entry": dec.get("entry", 0), "sl": dec.get("sl", 0),
                         "tp1": dec.get("tp1", 0), "tp2": dec.get("tp2", 0)},
            "result": {"outcome": outcome, "R": round(result_R, 4)},
            "lesson": lesson,
            "meta": {"episode": ep_dict["episode_id"], "bar_index": j,
                     "real_time_start": ep_dict.get("real_time_start", 0),
                     "used": 0},
        }
        cards.append(card)
    return cards


def save_cards(cards: list[dict]):
    """按周期追加写入 jsonl，并做每周期上限淘汰。"""
    C.CARDS_DIR.mkdir(parents=True, exist_ok=True)
    by_cycle: dict[str, list] = {}
    for c in cards:
        by_cycle.setdefault(c["cycle"], []).append(c)
    for cycle, cs in by_cycle.items():
        f = _card_file(cycle)
        with f.open("a", encoding="utf-8") as fh:
            for c in cs:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        _evict(cycle)


def _load_cards(cycle: str) -> list[dict]:
    f = _card_file(cycle)
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _evict(cycle: str):
    """每周期超过上限就删：先删最旧(real_time_start)且用得最少(used)的。"""
    cards = _load_cards(cycle)
    if len(cards) <= C.MAX_CARDS_PER_CYCLE:
        return
    cards.sort(key=lambda c: (c["meta"].get("used", 0), c["meta"].get("real_time_start", 0)))
    keep = cards[len(cards) - C.MAX_CARDS_PER_CYCLE:]
    _rewrite(cycle, keep)


def _rewrite(cycle: str, cards: list[dict]):
    f = _card_file(cycle)
    with f.open("w", encoding="utf-8") as fh:
        for c in cards:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")


# ---------- 发卡 ----------

_DAY = 86400


def _overlaps(card: dict, around_time: int | None) -> bool:
    """卡的时间窗与当前局前后 N 天重叠则排除（防偷看答案）。"""
    if around_time is None:
        return False
    ct = card["meta"].get("real_time_start", 0)
    return abs(ct - around_time) <= C.OVERLAP_EXCLUDE_DAYS * _DAY


def pick_cards(cycle: str, around_time: int | None = None,
               per_side: int | None = None, rng: random.Random | None = None) -> list[dict]:
    """按周期取卡：赢 per_side 张 + 亏 per_side 张。
    - 只从训练期的卡里取（测试期的局不写卡，这里再保一道）。
    - 排除与当前局时间重叠的卡。
    - 两边数量对齐：某边不够就两边都减到一样多。
    """
    per_side = per_side or C.CARDS_PER_SIDE
    rng = rng or random.Random()
    cards = _load_cards(cycle)
    pool = [c for c in cards
            if D.is_train(c["meta"].get("real_time_start", 0))
            and not _overlaps(c, around_time)]
    wins = [c for c in pool if c["result"]["R"] > C.CARD_WIN_R]
    losses = [c for c in pool if c["result"]["R"] < C.CARD_LOSS_R]
    rng.shuffle(wins)
    rng.shuffle(losses)
    n = min(per_side, len(wins), len(losses))
    if n == 0:
        return []
    return wins[:n] + losses[:n]


def pick_cards_text(cycle: str, around_time: int | None = None,
                    rng: random.Random | None = None) -> str:
    """发卡文本：拼成给模型看的字符串。空则返回空串。"""
    chosen = pick_cards(cycle, around_time, rng=rng)
    if not chosen:
        return ""
    lines = []
    for i, c in enumerate(chosen, 1):
        d = c["decision"]
        res = c["result"]
        tag = "赢" if res["R"] > 0 else "亏"
        lines.append(
            f"[例{i} {tag} R={res['R']} 周期={c['cycle']}]\n"
            f"当时看到的K线(开高低收): {c['bars']}\n"
            f"当时判断: {c['reason']}\n"
            f"当时决策: {d['action']} {d['side']} 入场{d['entry']} 止损{d['sl']} tp1={d['tp1']} tp2={d['tp2']}\n"
            f"最终结果: {res['outcome']} R={res['R']}" +
            (f"\n复盘: {c['lesson']}" if c.get("lesson") else "")
        )
    return "\n\n".join(lines)


def make_provider(rng: random.Random | None = None):
    """给 AIDecider 用的卡提供函数：provider(cycle, around_time) -> str。"""
    rng = rng or random.Random()
    def provider(cycle: str, around_time: int | None) -> str:
        return pick_cards_text(cycle, around_time, rng=rng)
    return provider
