"""实盘引擎：币安实时 K 线 → 和回测同一个 EpisodeRunner 逐根推进 → 模拟成交。

- 只把已收盘的 M15/H1 交给 AI（正在走的那根只给页面画图）。
- AI 只在每根 M15 收盘时调用一次。
- 不真下单：挂单/成交/止盈止损都按收盘 K 线模拟，规则与回测完全一致。
- 读回测攒下的经验卡给 AI 参考；实盘结果写进单独的 cards_live / episodes_live。
"""
from __future__ import annotations
import collections
import dataclasses
import json
import os
import threading
import time
import traceback
from pathlib import Path

import pandas as pd

from sim import config as C, data as D, cards as CARDS, labels as LAB
from sim import llm as LLM
from web import orderflow as OF
from sim.engine import EpisodeRunner
from sim.ai_decider import AIDecider
from sim.runner import _chart_data
from . import binance_feed as F
from . import heat as HEAT

ROOT = C.ROOT
LIVE_EP_DIR = ROOT / "episodes_live"
LIVE_CARDS_DIR = ROOT / "knowledge" / "cards_live"
BOOT_M15 = 600
BOOT_H1 = 300
POLL_SEC = 1.5
MAX_CATCHUP = 8          # 暂停后恢复时，积压超过这么多根就放弃当前局重新开局


SETTINGS_FILE = Path(__file__).resolve().parent / ".live_settings.json"   # 设置页的值存盘（已 gitignore）


def load_settings(path: Path | None = SETTINGS_FILE) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8")) if path else {}
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def saved_market(path: Path | None = SETTINGS_FILE) -> tuple[str, str]:
    """上次用的品种和周期；没有或不合法就用默认。"""
    s = load_settings(path)
    sym, iv = str(s.get("symbol", "XAUUSDT")).upper().strip(), s.get("interval", "15m")
    if not (3 <= len(sym) <= 20 and sym.isalnum()):
        sym = "XAUUSDT"
    if iv not in C.TF_PAIR:
        iv = "15m"
    return sym, iv


class LiveEngine:
    def __init__(self, symbol: str = "XAUUSDT", interval: str = "15m",
                 settings_path: Path | None = SETTINGS_FILE, heat_cache: Path | None = HEAT.CACHE_FILE):
        self.settings_path = settings_path       # None = 不存盘（测试用）
        self.symbol = symbol
        self.interval = interval
        self.high_interval = C.set_timeframe(interval)
        self.tf_sec = C.TF_SECONDS[interval]
        self.lock = threading.RLock()
        self.m15: pd.DataFrame | None = None
        self.h1: pd.DataFrame | None = None
        self.forming: dict | None = None
        self.forming_h1: dict | None = None
        self.price: float | None = None
        self.queue: collections.deque[int] = collections.deque()
        self.runner: EpisodeRunner | None = None
        self.ai: AIDecider | None = None
        self.paused = False
        self.ai_busy = False
        self.ai_task = ""
        self.error = ""
        self.orderflow_on = False               # 勾选：用订单流/期权数据辅助判断
        self.heat_ai_on = False                 # 勾选：把挂单热力图/成交量分布的数字发给 AI
        self._restore_settings()                # 读回上次设置页存的值（没有就用默认）
        self.heat = HEAT.HeatFeed(cache_path=heat_cache)   # 挂单热力图 + 成交量分布的数据源
        self.history: list[dict] = []          # 已结束的实盘局（新的在后）
        self.pending_labels: list[str] = []
        self.started = False
        # 流式：当前这次 AI 调用的思考/正文缓冲 + 历史段落（SSE 推给页面）
        self.stream_cond = threading.Condition(self.lock)
        self.stream_seq = 0
        self.stream_cur = {"id": 0, "reasoning": "", "content": "", "t": 0, "phase": "", "done": True}
        self.stream_log: list[dict] = []       # 过去几段，新的在后
        self.switch_req: dict | None = None     # 待处理的切换请求
        LIVE_EP_DIR.mkdir(parents=True, exist_ok=True)
        LIVE_CARDS_DIR.mkdir(parents=True, exist_ok=True)
        self._load_history()
        self._load_pending()      # 恢复上次没补完标签的局（重启不丢，B 修复）

    # ---------------- 启动 ----------------
    def start(self):
        if self.started:
            return
        self.started = True
        D.H1_PROVIDER = self._h1_provider       # AI 提示词/经验卡/回放图都改用实时 H1
        self._bootstrap()
        self.heat.start(self.symbol, self.price)
        threading.Thread(target=self._poll_loop, name="live-poll", daemon=True).start()
        threading.Thread(target=self._worker_loop, name="live-ai", daemon=True).start()

    def _bootstrap(self):
        while True:
            try:
                m, fm = F.klines(self.symbol, self.interval, BOOT_M15)
                h, fh = F.klines(self.symbol, self.high_interval, BOOT_H1)
                with self.lock:
                    self.m15 = F.add_indicators(m, self.interval)
                    self.h1 = F.add_indicators(h, self.high_interval)
                    self.forming, self.forming_h1 = fm, fh
                    self.price = fm["close"] if fm else float(self.m15["close"].iloc[-1])
                    self.error = ""
                return
            except Exception as e:
                self.error = f"行情连接失败：{e}"
                time.sleep(5)

    def _h1_provider(self, m15_close_time: int, n: int | None):
        h = self.h1
        hi_sec = C.TF_SECONDS[self.high_interval]
        closed = h[h["time"] + hi_sec <= m15_close_time]
        if n:
            closed = closed.tail(n)
        return closed.reset_index(drop=True)

    # ---------------- 流式：AI 边想边推 ----------------
    def _open_stream(self, phase: str):
        """一根 K 线的决策开始：开一段新流（本段内的重试都并进来）。"""
        with self.stream_cond:
            self.stream_seq += 1
            self.stream_cur = {"id": self.stream_seq, "reasoning": "", "content": "",
                               "t": int(time.time()), "phase": phase, "done": False}
            self.ai_busy = True
            self.ai_task = "开局判周期" if phase == "plan" else "逐根决策"
            self.stream_cond.notify_all()

    def _make_sink(self, phase: str, try_idx: int = 0):
        """返回写入当前段的 sink。try_idx>0 表示本段内的重试，先插一个分隔标记。
        若还没开段（兼容直接调用），则补开一段。"""
        with self.stream_cond:
            if self.stream_cur.get("done", True):
                self._open_stream_locked(phase)
            if try_idx > 0:
                sep = f"\n\n── 第 {try_idx + 1} 次（重挑，上次不合规）──\n"
                self.stream_cur["content"] += sep
                self.stream_cond.notify_all()

        def sink(piece: str, kind: str):
            with self.stream_cond:
                if kind == "reasoning":
                    self.stream_cur["reasoning"] += piece
                else:
                    self.stream_cur["content"] += piece
                self.stream_cond.notify_all()
        return sink

    def _open_stream_locked(self, phase: str):
        """已持 stream_cond 时开段。"""
        self.stream_seq += 1
        self.stream_cur = {"id": self.stream_seq, "reasoning": "", "content": "",
                           "t": int(time.time()), "phase": phase, "done": False}
        self.ai_busy = True
        self.ai_task = "开局判周期" if phase == "plan" else "逐根决策"
        self.stream_cond.notify_all()

    def _flush_stream(self):
        with self.stream_cond:
            cur = self.stream_cur
            cur["done"] = True
            if cur["reasoning"] or cur["content"]:
                self.stream_log.append(dict(cur))
                self.stream_log = self.stream_log[-12:]
            self.stream_cond.notify_all()

    def _orderflow_ctx(self, phase: str) -> str:
        """订单流/期权 与 挂单热力图/成交量分布，各有一个开关；取不到的部分跳过，都关就返回空串。"""
        parts = []
        if self.orderflow_on:
            try:
                parts.append(OF.snapshot(self.symbol, self.interval))
            except Exception:
                pass
        if self.heat_ai_on:
            try:
                atr = float(self.m15["atr"].iloc[-1])
                parts.append(self.heat.ai_text(self.price, atr))
            except Exception:
                pass
        return "\n".join(p for p in parts if p)

    def stream_events(self):
        """SSE 生成器：先发快照，再按片段推增量。只比较长度，不排队，断线重连也不会乱。"""
        def ev(name, data):
            return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        with self.stream_cond:
            log = [dict(x) for x in self.stream_log[-6:]]
            cur = dict(self.stream_cur)
        yield ev("snapshot", {"log": log, "cur": cur})
        cid, r_len, c_len, done = cur["id"], len(cur["reasoning"]), len(cur["content"]), cur["done"]
        idle = 0
        while True:
            with self.stream_cond:
                self.stream_cond.wait(timeout=1.0)
                cur = dict(self.stream_cur)
            if cur["id"] != cid:
                yield ev("start", cur)
                cid, r_len, c_len, done = cur["id"], len(cur["reasoning"]), len(cur["content"]), cur["done"]
                idle = 0
                continue
            out = {}
            if len(cur["reasoning"]) > r_len:
                out["reasoning"] = cur["reasoning"][r_len:]; r_len = len(cur["reasoning"])
            if len(cur["content"]) > c_len:
                out["content"] = cur["content"][c_len:]; c_len = len(cur["content"])
            if out:
                out["id"] = cid
                yield ev("delta", out)
                idle = 0
            if cur["done"] and not done:
                done = True
                yield ev("end", {"id": cid})
            idle += 1
            if idle >= 15:
                idle = 0
                yield ": ping\n\n"

    # ---------------- 行情轮询 ----------------
    def _poll_loop(self):
        h1_tick = 0
        step = self.tf_sec
        while True:
            try:
                self._apply_switch()
                m, fm = F.klines(self.symbol, self.interval, 8)
                new_idx = []
                with self.lock:
                    last_t = int(self.m15["time"].iloc[-1])
                    fresh = m[m["time"] > last_t]
                    if len(fresh):
                        if int(fresh["time"].iloc[0]) - last_t > step:   # 断档太久：补抓
                            m, fm = F.klines(self.symbol, self.interval, 200)
                            fresh = m[m["time"] > last_t]
                        start = len(self.m15)
                        base = self.m15[["time", "open", "high", "low", "close", "tick_volume"]]
                        self.m15 = F.add_indicators(pd.concat([base, fresh], ignore_index=True), self.interval)
                        new_idx = list(range(start, len(self.m15)))
                    self.forming = fm
                    if fm:
                        self.price = fm["close"]
                    self.error = ""
                if new_idx or h1_tick <= 0:
                    h, fh = F.klines(self.symbol, self.high_interval, BOOT_H1)
                    with self.lock:
                        self.h1 = F.add_indicators(h, self.high_interval)
                        self.forming_h1 = fh
                    h1_tick = 20
                h1_tick -= 1
                if new_idx:
                    with self.lock:
                        self.queue.extend(new_idx)
                    self._check_labels()
            except Exception as e:
                self.error = f"行情轮询出错：{e}"
            time.sleep(POLL_SEC)

    # ---------------- AI 决策线程 ----------------
    def _worker_loop(self):
        while True:
            try:
                if self.paused:
                    time.sleep(1)
                    continue
                if self.runner is None or self.runner.done:
                    if self.runner is not None and self.runner.done:
                        self._finalize(self.runner)
                    self._new_episode()
                    continue
                with self.lock:
                    if len(self.queue) > MAX_CATCHUP:      # 暂停太久：放弃当前局
                        self._abandon("暂停后积压太多，放弃本局")
                        continue
                    j = self.queue[0] if self.queue else None
                    df = self.m15
                if j is None:
                    time.sleep(0.5)
                    continue
                self._set_busy(True, self._task_name())
                self.runner.feed(df, j)
                with self.lock:
                    if self.queue and self.queue[0] == j:
                        self.queue.popleft()
                self._set_busy(False)
            except Exception as e:
                self._set_busy(False)
                self.error = f"AI 调用出错，20 秒后重试：{e}"
                traceback.print_exc()
                time.sleep(20)

    def _task_name(self) -> str:
        ph = self.runner.phase if self.runner else "planning"
        return {"skipping": "跳过计数", "waiting": "等价格碰区间",
                "engaged": "逐根决策", "planning": "开局判周期"}.get(ph, ph)

    def _set_busy(self, busy: bool, task: str = ""):
        with self.lock:
            self.ai_busy = busy
            self.ai_task = task if busy else ""

    def _next_id(self) -> str:
        nums = [int(p.stem.split("_")[-1]) for p in LIVE_EP_DIR.glob("live_*.json")
                if p.stem.split("_")[-1].isdigit()]
        return f"live_{(max(nums) + 1 if nums else 1):04d}"

    def _new_episode(self):
        with self.lock:
            df = self.m15
            last_idx = len(df) - 1
            self.queue = collections.deque(j for j in self.queue if j > last_idx)
            self._prepare_ai(df, last_idx)
        self._set_busy(True, "开局判周期")
        self.runner.begin(df, last_idx)
        self._set_busy(False)

    def _prepare_ai(self, df, last_idx: int):
        """建好 AIDecider + runner（开局 plan 之前）。调用方已持锁或在单线程里。"""
        self.ai = AIDecider(card_provider=CARDS.make_provider(),
                            around_time=int(df["time"].iloc[last_idx]))
        self.ai.stream_open = self._open_stream      # 一根K线决策开始时开一段
        self.ai.stream_factory = self._make_sink     # 每次调用模型写入当前段，重试并进来
        self.ai.stream_end = self._flush_stream
        self.ai.extra_context = self._orderflow_ctx  # 勾选时注入订单流辅助
        self.runner = EpisodeRunner(self.ai, self._next_id())

    def _new_episode_at(self, df, last_idx: int):
        """从指定下标开局（历史回放用）：last_idx 是开局 plan 能看到的最后一根已收盘。
        与 _new_episode 唯一区别是起点可指定，其余（AI/卡/流式/落盘）完全一致。"""
        with self.lock:
            self._prepare_ai(df, last_idx)
        self._set_busy(True, "开局判周期")
        self.runner.begin(df, last_idx)
        self._set_busy(False)

    def _abandon(self, why: str):
        r = self.runner
        if r is not None and r.ep is not None and not r.done:
            r._finish(why)
            self._finalize(r)
        self.runner = None
        self.queue.clear()

    # ---------------- 设置存盘 ----------------
    def _restore_settings(self):
        s = load_settings(self.settings_path)
        if not s:
            return
        self.orderflow_on = bool(s.get("orderflow", False))
        self.heat_ai_on = bool(s.get("heat_ai", False))
        try:
            if "atr_mult" in s:
                C.ATR_MULT = max(0.1, min(3.0, float(s["atr_mult"])))
            if "min_tp1_atr" in s:
                C.MIN_TP1_ATR = max(0.0, min(10.0, float(s["min_tp1_atr"])))
            if "cards_per_side" in s:
                C.CARDS_PER_SIDE = max(1, min(60, int(s["cards_per_side"])))
        except (TypeError, ValueError):
            pass

    def _save_settings(self):
        if not self.settings_path:
            return
        data = {"symbol": self.symbol, "interval": self.interval,
                "orderflow": self.orderflow_on, "heat_ai": self.heat_ai_on,
                "atr_mult": C.ATR_MULT, "min_tp1_atr": C.MIN_TP1_ATR,
                "cards_per_side": C.CARDS_PER_SIDE}
        try:
            tmp = self.settings_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.settings_path)
        except OSError as e:
            self.error = f"设置没能存盘：{e}"

    # ---------------- 切换品种 / 周期 ----------------
    def get_config(self) -> dict:
        return {
            "symbol": self.symbol, "interval": self.interval, "high_interval": self.high_interval,
            "presets": C.PRESET_SYMBOLS, "intervals": list(C.TF_PAIR.keys()),
            "source": "binance", "sources": [["binance", "币安 U 本位永续"]],
            "atr_mult": C.ATR_MULT, "min_tp1_atr": C.MIN_TP1_ATR,
            "cards_per_side": C.CARDS_PER_SIDE, "min_tp1_retry": C.MAX_TP1_RETRY,
            "orderflow": self.orderflow_on,
            "heat_ai": self.heat_ai_on,
            "model": LLM.model_config(),
        }

    def set_config(self, body: dict) -> dict:
        changed = []
        try:
            if "atr_mult" in body:
                C.ATR_MULT = max(0.1, min(3.0, float(body["atr_mult"]))); changed.append("区间ATR")
            if "min_tp1_atr" in body:
                C.MIN_TP1_ATR = max(0.0, min(10.0, float(body["min_tp1_atr"]))); changed.append("TP1最小ATR")
            if "cards_per_side" in body:
                C.CARDS_PER_SIDE = max(1, min(60, int(body["cards_per_side"]))); changed.append("发卡数")
            if "orderflow" in body:
                self.orderflow_on = bool(body["orderflow"]); changed.append("订单流辅助")
            if "heat_ai" in body:
                self.heat_ai_on = bool(body["heat_ai"]); changed.append("热力图/成交量辅助")
        except (TypeError, ValueError) as e:
            return {"ok": False, "error": f"参数错误：{e}"}
        # 模型 base/model/key（key 留空=不改）
        m = body.get("model")
        if isinstance(m, dict) and ("base" in m or "model" in m or "key" in m):
            LLM.set_overrides(base=m.get("base"), model=m.get("model"), key=m.get("key"))
            changed.append("模型")
        # 品种/周期切换走 request_switch（会作废当前局重开）
        if body.get("symbol") or body.get("interval"):
            r = self.request_switch(body.get("symbol"), body.get("interval"))
            if not r.get("ok"):
                return r
            changed.append("品种/周期")
        if changed:
            self._save_settings()
        return {"ok": True, "changed": changed, "config": self.get_config()}

    def request_switch(self, symbol: str | None, interval: str | None) -> dict:
        sym = (symbol or self.symbol).upper().strip()
        iv = interval or self.interval
        if iv not in C.TF_PAIR:
            return {"ok": False, "error": f"不支持的周期：{iv}"}
        try:
            F.price(sym)                       # 核对币安有这个合约
        except Exception:
            return {"ok": False, "error": f"币安没有合约 {sym}"}
        with self.lock:
            self.switch_req = {"symbol": sym, "interval": iv}
        return {"ok": True, "symbol": sym, "interval": iv}

    def _apply_switch(self):
        with self.lock:
            req = self.switch_req
            self.switch_req = None
        if not req:
            return
        if req["symbol"] == self.symbol and req["interval"] == self.interval:
            return
        self._abandon(f"切换到 {req['symbol']} {req['interval']}")
        old_symbol = self.symbol
        self.symbol = req["symbol"]
        self.interval = req["interval"]
        self.high_interval = C.set_timeframe(req["interval"])
        self.tf_sec = C.TF_SECONDS[req["interval"]]
        self.stream_log = []
        with self.stream_cond:
            self.stream_seq += 1
            self.stream_cur = {"id": self.stream_seq, "reasoning": "", "content": "", "t": 0,
                               "phase": "", "done": True}
            self.stream_cond.notify_all()
        self._bootstrap()
        if self.symbol != old_symbol:          # 只换周期时，挂单和成交量数据不受影响
            self.heat.set_symbol(self.symbol, self.price)
        self._save_settings()                  # 品种/周期真正切过去了，才存盘

    # ---------------- 一局结束 ----------------
    def _finalize(self, r: EpisodeRunner):
        ep = r.ep
        if ep is None:
            return
        with self.lock:
            df = self.m15
        d = dataclasses.asdict(ep)
        d["symbol"] = self.symbol
        d["meta"] = {"model": "deepseek", "calls": self.ai.usage["calls"] if self.ai else 0,
                     "prompt_tokens": self.ai.usage["prompt"] if self.ai else 0,
                     "source": "binance_live", "symbol": self.symbol}
        try:
            d["meta"]["chart"] = _chart_data(df, ep)
        except Exception:
            pass
        path = LIVE_EP_DIR / f"{ep.episode_id}.json"
        path.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        if ep.result_R is not None:
            try:
                new_cards = CARDS.extract_cards_from_episode(d, df)
                for c in new_cards:
                    c["symbol"] = self.symbol
                    f = LIVE_CARDS_DIR / f"{c['cycle'] if c['cycle'] in C.CYCLES else '震荡区间'}.jsonl"
                    with f.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(c, ensure_ascii=False) + "\n")
            except Exception:
                traceback.print_exc()
            self.pending_labels.append(ep.episode_id)
            self._save_pending()      # 新结束的局立刻记盘，万一重启也不丢（B 修复）
        with self.lock:
            self.history.append(self._summary(d))
            self.history = self.history[-30:]
        self.runner = None

    def _check_labels(self):
        """局结束就算三重障碍标签。compute_labels 已改为用"已有的 K 线"算，
        不再死等满 MAX_BARS 根未来数据（实盘里那要等很久，重启还会丢）。
        算出即定、从 pending 移除；成交但数据实在不足(seg 为空)的极少数才保留重试。"""
        with self.lock:
            df = self.m15
        if df is None:
            return
        keep = []
        for eid in self.pending_labels:
            p = LIVE_EP_DIR / f"{eid}.json"
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                lab = LAB.compute_labels(d, df)
                if lab:
                    d["labels"] = lab
                    p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
                else:
                    keep.append(eid)      # 成交步之后还没有一根可用 K 线，下个 tick 再试
            except Exception:
                pass
        self.pending_labels = keep
        self._save_pending()

    def _pending_file(self) -> Path:
        return LIVE_EP_DIR / ".pending_labels.json"

    def _save_pending(self):
        """待补标签的局 ID 落盘，重启能恢复（否则重启后这些局永远补不上标签）。"""
        try:
            self._pending_file().write_text(
                json.dumps(self.pending_labels, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def _load_pending(self):
        try:
            data = json.loads(self._pending_file().read_text(encoding="utf-8"))
            if isinstance(data, list):
                self.pending_labels = [str(x) for x in data]
        except (OSError, ValueError):
            pass

    def _load_history(self):
        files = sorted(LIVE_EP_DIR.glob("live_*.json"))[-20:]
        for p in files:
            try:
                self.history.append(self._summary(json.loads(p.read_text(encoding="utf-8"))))
            except Exception:
                pass

    @staticmethod
    def _summary(d: dict) -> dict:
        return {"episode_id": d["episode_id"], "cycle": d.get("cycle"),
                "outcome": d.get("outcome"), "R": d.get("result_R"),
                "upper": d.get("upper"), "lower": d.get("lower"),
                "steps": [_compact(s, d["episode_id"]) for s in d.get("steps", [])]}

    # ---------------- 给页面的数据 ----------------
    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        return self.paused

    def state(self) -> dict:
        with self.lock:
            r = self.runner
            plan = r.plan if r else None
            st = r.state if r else None
            steps = [_compact(s, r.episode_id) for s in (r.ep.steps if r and r.ep else [])]
            if r and not r.ep and r.skip_events:
                steps = [_compact(s, r.episode_id) for s in r.skip_events]
            last_dec = next((s for s in reversed(steps) if s["kind"] == "decision"), None)
            if last_dec is None:
                for h in reversed(self.history):
                    last_dec = next((s for s in reversed(h["steps"]) if s["kind"] == "decision"), None)
                    if last_dec:
                        break
            now = time.time()
            countdown = int(self.forming["time"] + self.tf_sec - now) if self.forming else None
            pos_v, pend_v, tent = self._view_pos_pend(st)
            ub, lb = (r.upper_band, r.lower_band) if r else (None, None)
            if plan is not None and ub is None and r.skip_left == 0 and self.m15 is not None:
                half = C.ATR_MULT * float(self.m15["atr"].iloc[-1])   # 区间还没激活：用最新 ATR 预览
                ub = (plan.upper - half, plan.upper + half)
                lb = (plan.lower - half, plan.lower + half)
            return {
                "symbol": self.symbol, "interval": self.interval, "high_interval": self.high_interval,
                "presets": C.PRESET_SYMBOLS, "intervals": list(C.TF_PAIR.keys()),
                "price": self.price, "atr_mult": C.ATR_MULT,
                "atr": (float(self.m15["atr"].iloc[-1])
                        if self.m15 is not None and len(self.m15)
                        and pd.notna(self.m15["atr"].iloc[-1]) else None),
                "min_tp1_atr": C.MIN_TP1_ATR,
                "countdown": max(0, countdown) if countdown is not None else None,
                "tf_sec": self.tf_sec,
                "error": self.error,
                "ai": {"paused": self.paused, "busy": self.ai_busy, "task": self.ai_task,
                       "phase": r.phase if r else "planning",
                       "skip_left": r.skip_left if r else 0,
                       "queue": len(self.queue)},
                "episode": {"id": r.episode_id if r else None,
                            "start_t": r.ep.real_time_start if r and r.ep else None},
                "plan": None if plan is None else {
                    "cycle": plan.cycle, "upper": plan.upper, "lower": plan.lower,
                    "reason": plan.reason, "skip": plan.skip,
                    "upper_band": list(ub) if ub else None,
                    "lower_band": list(lb) if lb else None},
                "position": pos_v,
                "pending": pend_v,
                "tentative_fill": tent,
                "last_decision": last_dec,
                "timeline": steps,
                "history": self.history[-8:],
            }

    def _view_pos_pend(self, st):
        """给页面的持仓/挂单视图。挂单被正在走的这根 K 线碰到时，页面立刻显示"已成交"
        (tentative=True)。只改显示，不动引擎状态：真正的成交、出场、AI 决策仍按收盘 K 线，
        所以结果和回测一致。AI 还在想或有积压时不提前显示（那一步 AI 可能撤单）。"""
        if st is None:
            return None, None, False
        if st.position:
            return _pos(st.position, self.price, st.risk), None, False
        if st.pending is None:
            return None, None, False
        if self.forming and not self.queue and not self.ai_busy:
            from sim.engine import _fill_pending, Position
            o = st.pending
            if _fill_pending(o, self.forming):
                p = Position(o.side, o.entry, o.sl, o.tp1, o.tp2)
                return _pos(p, self.price, abs(o.entry - o.sl)), None, True
        return None, dataclasses.asdict(st.pending), False

    def bars(self) -> dict:
        with self.lock:
            m = self.m15.tail(400)
            h = self.h1.tail(200)
            pack = lambda df: [{"time": int(t), "open": o, "high": hi, "low": lo, "close": c,
                                "ema20": None if pd.isna(e) else round(float(e), 3),
                                "vol": 0.0 if pd.isna(v) else float(v)}
                               for t, o, hi, lo, c, e, v in zip(df["time"], df["open"], df["high"],
                                                                df["low"], df["close"], df["ema20"],
                                                                df["tick_volume"])]
            return {"m15": pack(m), "h1": pack(h),
                    "forming": self.forming, "forming_h1": self.forming_h1}

    def heat_payload(self, since: int = 0) -> dict:
        """页面画挂单热力图和成交量分布用。只给图上能看到的那段时间。"""
        with self.lock:
            m = self.m15
            first = int(m["time"].iloc[-min(400, len(m))])
            tf, price = self.tf_sec, self.price
        return self.heat.payload(tf, max(int(since or 0), first), price)

    def trace(self) -> dict:
        with self.lock:
            t = self.ai.last_trace if self.ai else None
        return t or {}


def _pos(p, price, risk) -> dict:
    d = dataclasses.asdict(p)
    if price is not None and risk:
        d["float_R"] = round(((price - p.entry) if p.side == "buy" else (p.entry - price)) / risk, 3)
    d["risk"] = risk
    return d


def _compact(s: dict, eid: str) -> dict:
    """把一步压成页面用的小结构（不带 trace 全文）。"""
    if "event" in s:
        return {"kind": "event", "event": s["event"], "t": s.get("t"), "ep": eid,
                "upper": s.get("upper"), "lower": s.get("lower"), "cycle": s.get("cycle"),
                "n": s.get("n"), "reason": s.get("reason", "")}
    d = s.get("decision", {})
    ex = s.get("extra", {}) or {}
    return {"kind": "decision", "action": d.get("action"), "side": d.get("side"),
            "entry": d.get("entry"), "sl": d.get("sl"), "tp1": d.get("tp1"), "tp2": d.get("tp2"),
            "cycle": d.get("cycle"), "reason": d.get("reason", ""), "t": s.get("t"), "ep": eid,
            "filled_at": ex.get("filled_at"), "exit": ex.get("exit"), "outcome": ex.get("outcome")}
