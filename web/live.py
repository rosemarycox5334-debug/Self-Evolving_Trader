"""实盘引擎：币安实时 K 线 → 和回测同一个 EpisodeRunner 逐根推进 → 模拟成交。

- 只把已收盘的 M15/H1 交给 AI（正在走的那根只给页面画图）。
- AI 只在每根 M15 收盘时调用一次。
- 不真下单：挂单/成交/止盈止损都按收盘 K 线模拟，规则与回测完全一致。
- 读回测攒下的经验卡给 AI 参考；实盘结果写进单独的 cards_live / episodes_live。
"""
from __future__ import annotations
import collections
import copy
import dataclasses
import json
import logging
import re
import os
import threading
import time
import traceback
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

import pandas as pd

from sim import config as C, data as D, cards as CARDS, labels as LAB
from sim import llm as LLM
from web import orderflow as OF
from sim.engine import EpisodeRunner
from sim.ai_decider import AIDecider
from sim.runner import _chart_data
from . import binance_feed as F
from . import binance_spot as SPOT
from . import heat as HEAT
from . import mt5_feed as MT5
from . import tradingview_feed as TV

ROOT = C.ROOT
LIVE_EP_DIR = ROOT / "episodes_live"
LIVE_CARDS_DIR = ROOT / "knowledge" / "cards_live"
BOOT_M15 = 600
BOOT_H1 = 300
POLL_SEC = 1.5
MAX_CATCHUP = 8          # 暂停后恢复时，积压超过这么多根就放弃当前局重新开局


SETTINGS_FILE = Path(__file__).resolve().parent / ".live_settings.json"   # 设置页的值存盘（已 gitignore）


_FEISHU_URL = re.compile(r"https://open\.feishu\.cn/open-apis/bot/v2/hook/[A-Za-z0-9_-]{1,128}")
_LOG = logging.getLogger(__name__)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _send_feishu_order(url: str, symbol: str, interval: str, order, reason: str):
    side = "做多" if order.side == "buy" else "做空"
    kind = "突破单" if order.kind == "stop" else "限价单"
    text = (f"【模拟挂单信号】{symbol} · {interval} · {side}{kind}\n"
            f"入场：{order.entry} | 止损：{order.sl}\n"
            f"止盈 1：{order.tp1} | 止盈 2：{order.tp2}")
    if reason:
        text += f"\n理由：{reason[:1000]}"
    _send_feishu_text(url, text)


def _send_feishu_text(url: str, text: str) -> dict:
    if not url or not _FEISHU_URL.fullmatch(url):
        return {"ok": False, "error": "请先保存飞书 Webhook URL"}
    try:
        payload = {"msg_type": "text", "content": {"text": text}}
        req = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
        with build_opener(_NoRedirect()).open(req, timeout=5) as resp:
            result = json.load(resp)
        if not isinstance(result, dict) or result.get("code", result.get("StatusCode")) != 0:
            _LOG.warning("飞书机器人拒绝了通知，请检查机器人安全设置")
            return {"ok": False, "error": "飞书拒绝了消息，请检查机器人关键词、签名或 IP 白名单设置"}
        return {"ok": True}
    except Exception as exc:
        # 异常和响应正文可能包含 webhook，日志只记录错误类型。
        _LOG.warning("飞书通知发送失败：%s", type(exc).__name__)
        return {"ok": False, "error": "未能发送到飞书，请检查网络和 Webhook URL"}


def load_settings(path: Path | None = SETTINGS_FILE) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8")) if path else {}
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


DEFAULT_SOURCE = "binance_spot"
SOURCES = [(DEFAULT_SOURCE, "币安现货"), ("binance", "币安合约"), ("mt5", "MetaTrader 5 (MT5)"),
           ("tradingview", "TradingView")]
_SOURCE_NAMES = dict(SOURCES)
_FEEDS = {DEFAULT_SOURCE: SPOT, "binance": F, "mt5": MT5, "tradingview": TV}
_BINANCE_SOURCES = {DEFAULT_SOURCE, "binance"}


def _normalize_symbol(symbol: str, source: str) -> str | None:
    symbol = symbol.strip()
    if source == "tradingview":
        return TV.normalize_symbol(symbol)
    if source in _BINANCE_SOURCES:
        symbol = symbol.upper()
        pattern = r"[A-Z0-9]{3,20}"
    else:
        pattern = r"[A-Za-z0-9_.#&+/-]{1,64}"
    return symbol if re.fullmatch(pattern, symbol) else None


def _presets(source: str) -> list[str]:
    return getattr(_FEEDS[source], "PRESETS", C.PRESET_SYMBOLS)


def saved_market(path: Path | None = SETTINGS_FILE) -> tuple[str, str, str]:
    """上次用的品种和周期；没有或不合法就用默认。"""
    s = load_settings(path)
    source = s.get("source")
    has_source = isinstance(source, str) and source in _FEEDS
    source = source if has_source else DEFAULT_SOURCE
    stored_symbol = s.get("symbol") if has_source else None
    sym = _normalize_symbol(stored_symbol, source) if isinstance(stored_symbol, str) else None
    sym = sym or _presets(source)[0]
    iv = s.get("interval", "15m")
    if not isinstance(iv, str) or iv not in C.TF_PAIR:
        iv = "15m"
    return sym, iv, source


class LiveEngine:
    def __init__(self, symbol: str | None = None, interval: str = "15m",
                 settings_path: Path | None = SETTINGS_FILE, heat_cache: Path | None = HEAT.CACHE_FILE,
                 *, source: str = DEFAULT_SOURCE):
        self.settings_path = settings_path       # None = 不存盘（测试用）
        self.symbol = symbol if symbol is not None else _presets(source)[0]
        self.source = source
        self._market_lock = threading.Lock()  # 切源与 AI 推进互斥；不会在持锁时等待行情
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
        self._plan_retry_index: int | None = None
        self.paused = False
        self.ai_busy = False
        self.ai_task = ""
        self.error = ""
        self.connectivity_failed = False
        self.orderflow_on = True                # 默认开启订单流/期权辅助
        self.heat_ai_on = True                  # 默认开启热力图/成交量辅助
        self.feishu_webhook_url = ""
        self._restore_settings()                # 读回上次设置页存的值（没有就用默认）
        spot_cache = heat_cache.with_name(".heat_spot_cache.jsonl") if heat_cache else None
        self._heat_feeds = {"binance": HEAT.HeatFeed(cache_path=heat_cache),
                            DEFAULT_SOURCE: HEAT.HeatFeed(cache_path=spot_cache, feed=SPOT)}
        self.history: list[dict] = []          # 已结束的实盘局（新的在后）
        self.pending_labels: list[str] = []
        self.started = False
        # 流式：当前这次 AI 调用的思考/正文缓冲 + 历史段落（SSE 推给页面）
        self.stream_cond = threading.Condition(self.lock)
        self.stream_seq = 0
        self.stream_cur = {"id": 0, "reasoning": "", "content": "", "t": 0, "phase": "", "done": True}
        self.stream_log: list[dict] = []       # 过去几段，新的在后
        self.switch_req: dict | None = None     # 待处理的切换请求
        self._preview_requested = False
        self._poll_wakeup = threading.Event()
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
        threading.Thread(target=self._poll_loop, name="live-poll", daemon=True).start()
        threading.Thread(target=self._worker_loop, name="live-ai", daemon=True).start()

    @property
    def _feed(self):
        return _FEEDS[self.source]

    @property
    def heat(self):
        return self._heat_feeds.get(self.source)

    def _bootstrap(self):
        m, fm = self._feed.klines(self.symbol, self.interval, BOOT_M15)
        h, fh = self._feed.klines(self.symbol, self.high_interval, BOOT_H1)
        if len(m) < C.WARMUP_BARS or h.empty:
            raise RuntimeError(f"{self.symbol} 历史行情不足，等待至少 {C.WARMUP_BARS} 根主周期 K 线")
        m, h = F.add_indicators(m, self.interval), F.add_indicators(h, self.high_interval)
        price = fm["close"] if fm else float(m["close"].iloc[-1])
        if self.heat is not None:
            self.heat.start(self.symbol, price)
            if self.heat.symbol != self.symbol:
                self.heat.set_symbol(self.symbol, price)
        with self.lock:
            self.m15, self.h1 = m, h
            self.forming, self.forming_h1 = fm, fh
            self.price = price
            self.error = ""
            self.connectivity_failed = False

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
            self.ai_task = {"plan": "开局判周期", "preview": "手动收盘分析"}.get(phase, "逐根决策")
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
        self.ai_task = {"plan": "开局判周期", "preview": "手动收盘分析"}.get(phase, "逐根决策")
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
        if self.heat is None:
            return ""
        parts = []
        if self.orderflow_on and self.source in _BINANCE_SOURCES:
            try:
                flow = OF.snapshot(self.symbol, self.interval)
                if flow:
                    if self.source == DEFAULT_SOURCE:
                        flow = f"币安合约／期权参考（{self.symbol}，非现货订单流）：{flow}"
                    parts.append(flow)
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
    def _poll_market(self, h1_tick: int) -> int:
        m, fm = self._feed.klines(self.symbol, self.interval, 8)
        with self.lock:
            previous = self.m15
        last_t = int(previous["time"].iloc[-1])
        fresh = m[m["time"] > last_t]
        if len(fresh) and int(fresh["time"].iloc[0]) - last_t > self.tf_sec:
            m, fm = self._feed.klines(self.symbol, self.interval, 200)
            fresh = m[m["time"] > last_t]
        updated = previous
        if len(fresh):
            base = previous[["time", "open", "high", "low", "close", "tick_volume"]]
            updated = F.add_indicators(pd.concat([base, fresh], ignore_index=True), self.interval)
        refresh_high = len(fresh) > 0 or h1_tick <= 0
        if refresh_high:
            h, fh = self._feed.klines(self.symbol, self.high_interval, BOOT_H1)
            if h.empty:
                raise RuntimeError("大周期无已收盘 K 线")
            h = F.add_indicators(h, self.high_interval)
            h1_tick = 2 if self.source == "tradingview" else 20
        price = fm["close"] if fm else float(updated["close"].iloc[-1])
        # 指标和大周期成功后才一起提交主图游标与决策队列，失败留待下轮补抓。
        with self.lock:
            self.m15, self.forming, self.price = updated, fm, price
            if refresh_high:
                self.h1, self.forming_h1 = h, fh
            self.queue.extend(range(len(previous), len(updated)))
            self.error = ""
            self.connectivity_failed = False
        if len(fresh):
            self._check_labels()
        return h1_tick - 1

    def _poll_loop(self):
        h1_tick = 0
        while True:
            self._poll_wakeup.clear()
            try:
                self._apply_switch()
                if self.m15 is None:
                    self._bootstrap()
                    h1_tick = 2 if self.source == "tradingview" else 20
                    continue
                h1_tick = self._poll_market(h1_tick)
            except Exception as e:
                name = _SOURCE_NAMES[self.source]
                with self.lock:
                    self.error = f"{name}行情获取失败：{e}"
                    self.connectivity_failed = (
                        (self.source == "binance" and isinstance(e, F.FeedUnavailable))
                        or (self.source == "tradingview" and isinstance(e, TV.FeedUnavailable))
                    )
            delay = 15 if self.source == "tradingview" else (5 if self.m15 is None else POLL_SEC)
            self._poll_wakeup.wait(delay)

    # ---------------- AI 决策线程 ----------------
    def _worker_loop(self):
        while True:
            try:
                with self._market_lock:
                    delay = self._worker_step()
                if delay:
                    time.sleep(delay)
            except Exception as e:
                self._set_busy(False)
                self.error = f"AI 调用出错，20 秒后重试：{e}"
                traceback.print_exc()
                time.sleep(20)

    def _worker_step(self):
        if self.m15 is None or self.switch_req:
            return 1
        if self._preview_requested:
            self._preview_requested = False
            if self.runner is None or self.runner.phase != "skipping":
                self._analyze_latest_close()
            return 0
        if self.paused:
            return 1
        if self.runner is None or self.runner.done:
            if self.runner is not None and self.runner.done:
                self._finalize(self.runner)
            self._new_episode()
            return 0
        with self.lock:
            if len(self.queue) > MAX_CATCHUP:      # 暂停太久：放弃当前局
                self._abandon("暂停后积压太多，放弃本局")
                return 0
            j = self.queue[0] if self.queue else None
            df = self.m15
        if j is None:
            return 0.5
        self._set_busy(True, self._task_name())
        previous_order = self.runner.state.pending
        self.runner.feed(df, j)
        with self.lock:
            if self.queue and self.queue[0] == j:
                self.queue.popleft()
        self._set_busy(False)
        url = self.feishu_webhook_url
        order = self.runner.state.pending
        if url and order is not None and order is not previous_order and order != previous_order:
            decision = self.runner.ep.steps[-1]["decision"]
            threading.Thread(target=_send_feishu_order, name="feishu-notify", daemon=True,
                             args=(url, self.symbol, self.interval, order,
                                   decision.get("reason") or "")).start()
        return 0

    def _analyze_latest_close(self):
        """手动快照只供查看，不推进模拟局，也不创建挂单或发通知。"""
        if self.runner is not None and self.runner.phase == "skipping":
            return
        if self.ai is None or self.runner is None:
            self._new_episode()
        with self.lock:
            ctx = self.m15.tail(C.CONTEXT_BARS).reset_index(drop=True)
            state = copy.deepcopy(self.runner.state)
        previous_cycle = self.ai.last_cycle
        try:
            self.ai.decide(ctx, state, phase="preview")
        finally:
            self.ai.last_cycle = previous_cycle
            self._set_busy(False)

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
            if self._plan_retry_index is None:
                self._plan_retry_index = len(df) - 1
            last_idx = self._plan_retry_index
            self._prepare_ai(df, last_idx)
        self._begin_episode(df, last_idx)
        with self.lock:
            self.queue = collections.deque(j for j in self.queue if j > last_idx)
            self._plan_retry_index = None

    def _begin_episode(self, df, last_idx: int):
        self._set_busy(True, "开局判周期")
        try:
            self.runner.begin(df, last_idx)
        except Exception:
            # 失败的局不能留给逐根处理；保留起点和队列，下次重新开局。
            with self.lock:
                self.runner = self.ai = None
            raise
        finally:
            self._set_busy(False)

    def _prepare_ai(self, df, last_idx: int):
        """建好 AIDecider + runner（开局 plan 之前）。调用方已持锁或在单线程里。"""
        self.ai = AIDecider(card_provider=CARDS.make_provider(),
                            around_time=int(df["time"].iloc[last_idx]),
                            max_tokens_plan=None, max_tokens_decide=None)
        self.ai.stream_open = self._open_stream      # 一根K线决策开始时开一段
        self.ai.stream_factory = self._make_sink     # 每次调用模型写入当前段，重试并进来
        self.ai.stream_end = self._flush_stream
        self.ai.extra_context = self._orderflow_ctx  # 勾选时注入订单流辅助
        # 本地历史报价属于固定品种和周期，不能用于实时行情的同根先后判定。
        self.runner = EpisodeRunner(self.ai, self._next_id(), use_ticks=False)

    def _new_episode_at(self, df, last_idx: int):
        """从指定下标开局（历史回放用）：last_idx 是开局 plan 能看到的最后一根已收盘。
        与 _new_episode 唯一区别是起点可指定，其余（AI/卡/流式/落盘）完全一致。"""
        with self.lock:
            self._prepare_ai(df, last_idx)
        self._begin_episode(df, last_idx)

    def _abandon(self, why: str):
        r = self.runner
        if r is not None and r.ep is not None and not r.done:
            r._finish(why)
            self._finalize(r)
        self.runner = None
        self._plan_retry_index = None
        self.queue.clear()

    # ---------------- 设置存盘 ----------------
    def _restore_settings(self):
        s = load_settings(self.settings_path)
        if not s:
            return
        self.orderflow_on = bool(s.get("orderflow", self.orderflow_on))
        self.heat_ai_on = bool(s.get("heat_ai", self.heat_ai_on))
        url = s.get("feishu_webhook_url")
        if isinstance(url, str) and _FEISHU_URL.fullmatch(url):
            self.feishu_webhook_url = url
        try:
            if "atr_mult" in s:
                C.ATR_MULT = max(0.1, min(3.0, float(s["atr_mult"])))
            if "min_tp1_atr" in s:
                C.MIN_TP1_ATR = max(0.0, min(10.0, float(s["min_tp1_atr"])))
            if "cards_per_side" in s:
                C.CARDS_PER_SIDE = max(1, min(60, int(s["cards_per_side"])))
        except (TypeError, ValueError):
            pass

    def _save_settings(self) -> bool:
        if not self.settings_path:
            return True
        data = {"symbol": self.symbol, "interval": self.interval, "source": self.source,
                "orderflow": self.orderflow_on, "heat_ai": self.heat_ai_on,
                "atr_mult": C.ATR_MULT, "min_tp1_atr": C.MIN_TP1_ATR,
                "cards_per_side": C.CARDS_PER_SIDE, "feishu_webhook_url": self.feishu_webhook_url}
        try:
            tmp = self.settings_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.settings_path)
            return True
        except OSError as e:
            self.error = f"设置没能存盘：{e}"
            return False

    # ---------------- 切换品种 / 周期 ----------------
    def get_config(self) -> dict:
        with self.lock:
            market = self.switch_req or {"source": self.source, "symbol": self.symbol, "interval": self.interval}
        source, interval = market["source"], market["interval"]
        return {
            "source": source, "symbol": market["symbol"], "interval": interval,
            "high_interval": C.TF_PAIR[interval],
            "presets": _presets(source), "intervals": list(C.TF_PAIR.keys()),
            "sources": SOURCES,
            "atr_mult": C.ATR_MULT, "min_tp1_atr": C.MIN_TP1_ATR,
            "cards_per_side": C.CARDS_PER_SIDE, "min_tp1_retry": C.MAX_TP1_RETRY,
            "orderflow": self.orderflow_on,
            "heat_ai": self.heat_ai_on,
            "feishu_configured": bool(self.feishu_webhook_url),
            "model": LLM.model_config(),
        }

    def test_feishu(self) -> dict:
        with self.lock:
            url = self.feishu_webhook_url
        return _send_feishu_text(url, "【飞书通知测试】Self-Evolving Trader 测试消息。此消息不是交易信号。")

    def set_config(self, body: dict) -> dict:
        changed = []
        url = body.get("feishu_webhook_url", "")
        if not isinstance(url, str) or (url.strip() and not _FEISHU_URL.fullmatch(url.strip())):
            return {"ok": False, "error": "请填写飞书自定义机器人的 HTTPS Webhook URL"}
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
        if any(k in body for k in ("symbol", "interval", "source")):
            analyze_now = body.get("analyze_now") is True
            r = self.request_switch(body.get("symbol"), body.get("interval"), body.get("source"),
                                    analyze_now=analyze_now)
            if not r.get("ok"):
                return r
            changed.append("行情设置（已请求分析最新收盘 K 线）" if analyze_now else "行情设置")
        with self.lock:
            previous_url = self.feishu_webhook_url
            if "feishu_webhook_url" in body:
                self.feishu_webhook_url = url.strip()
                changed.append("飞书通知")
            if changed and not self._save_settings():
                self.feishu_webhook_url = previous_url
                return {"ok": False, "error": "设置未能存盘"}
        return {"ok": True, "changed": changed, "config": self.get_config()}

    def request_switch(self, symbol: str | None, interval: str | None, source: str | None = None,
                       *, analyze_now: bool = False) -> dict:
        with self.lock:
            current = self.switch_req or {"source": self.source, "symbol": self.symbol, "interval": self.interval}
        target = current["source"] if source is None else source
        if not isinstance(target, str) or target not in _FEEDS:
            return {"ok": False, "error": "不支持的数据源"}
        iv = current["interval"] if interval is None else interval
        if not isinstance(iv, str) or iv not in C.TF_PAIR:
            return {"ok": False, "error": "不支持的周期"}
        if symbol is None:
            symbol = current["symbol"] if target == current["source"] else _presets(target)[0]
        if not isinstance(symbol, str):
            return {"ok": False, "error": "无效的品种"}
        sym = _normalize_symbol(symbol, target)
        if sym is None:
            error = "请填写交易所:品种，例如 OANDA:XAUUSD" if target == "tradingview" else "无效的品种"
            return {"ok": False, "error": error}
        # MT5 与 TradingView 在行情线程连接；离线时仍能保存并切回。
        if target in _BINANCE_SOURCES and sym not in _presets(target) and (target, sym) != (self.source, self.symbol):
            try:
                _FEEDS[target].price(sym)
            except F.FeedUnavailable:
                if target != "binance":
                    return {"ok": False, "error": f"{_SOURCE_NAMES[target]}行情暂时不可用"}
                # 合约网络不通仍允许切换，交给行情线程报告连通性故障。
            except Exception:
                return {"ok": False, "error": f"{_SOURCE_NAMES[target]}行情不可用或未找到品种：{sym}"}
        with self.lock:
            self.switch_req = {"source": target, "symbol": sym, "interval": iv, "analyze_now": analyze_now}
            self._poll_wakeup.set()
        return {"ok": True, "pending": True}

    def _apply_switch(self):
        if self.switch_req is None or not self._market_lock.acquire(blocking=False):
            return
        try:
            with self.lock:
                req = self.switch_req
                self.switch_req = None
                if not req:
                    return
                if (req["source"], req["symbol"], req["interval"]) == (self.source, self.symbol, self.interval):
                    self._preview_requested |= req["analyze_now"]
                    return
                self._preview_requested = req["analyze_now"]
                self._abandon(f"切换到 {req['source']} {req['symbol']} {req['interval']}")
                old_heat = self.heat
                self.source, self.symbol, self.interval = req["source"], req["symbol"], req["interval"]
                self.high_interval = C.set_timeframe(self.interval)
                self.tf_sec = C.TF_SECONDS[self.interval]
                self.m15 = self.h1 = self.forming = self.forming_h1 = self.price = None
                self.ai = None
                self.stream_log = []
                self.error = "正在连接新行情…"
                self.connectivity_failed = False
                self.stream_seq += 1
                self.stream_cur = {"id": self.stream_seq, "reasoning": "", "content": "", "t": 0,
                                   "phase": "", "done": True}
                self.stream_cond.notify_all()
                self._save_settings()
            if old_heat is not None and old_heat.symbol:
                old_heat.set_symbol("", 0)  # 暂停旧市场的订单簿和成交量采集
        finally:
            self._market_lock.release()

    # ---------------- 一局结束 ----------------
    def _finalize(self, r: EpisodeRunner):
        ep = r.ep
        if ep is None:
            return
        with self.lock:
            df = self.m15
        d = dataclasses.asdict(ep)
        d["symbol"] = self.symbol
        d["meta"] = {"model": "ai", "calls": self.ai.usage["calls"] if self.ai else 0,
                     "prompt_tokens": self.ai.usage["prompt"] if self.ai else 0,
                     "source": f"{self.source}_live", "symbol": self.symbol, "interval": self.interval}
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
                # 实盘卡和回测卡写进同一个卡库 knowledge/cards/（不再分 cards_live）
                CARDS.save_cards(new_cards)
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
                meta = d.get("meta", {})
                if (meta.get("source"), d.get("symbol"), meta.get("interval", "15m")) != (
                        f"{self.source}_live", self.symbol, self.interval):
                    keep.append(eid)
                    continue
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
        meta = d.get("meta", {})
        return {"episode_id": d["episode_id"], "cycle": d.get("cycle"),
                "market": (meta.get("source"), d.get("symbol"), meta.get("interval", "15m")),
                "outcome": d.get("outcome"), "R": d.get("result_R"),
                "upper": d.get("upper"), "lower": d.get("lower"),
                "steps": [_compact(s, d["episode_id"]) for s in d.get("steps", [])]}

    # ---------------- 给页面的数据 ----------------
    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        return self.paused

    def state(self) -> dict:
        with self.lock:
            if self.m15 is None:
                return {"booting": True, "source": self.source, "symbol": self.symbol,
                        "interval": self.interval, "error": self.error,
                        "connectivity_failed": self.connectivity_failed}
            r = self.runner
            plan = r.plan if r else None
            st = r.state if r else None
            steps = [_compact(s, r.episode_id) for s in (r.ep.steps if r and r.ep else [])]
            if r and not r.ep and r.skip_events:
                steps = [_compact(s, r.episode_id) for s in r.skip_events]
            market = (f"{self.source}_live", self.symbol, self.interval)
            history = [h for h in self.history if h.get("market") == market]
            last_dec = next((s for s in reversed(steps) if s["kind"] == "decision"), None)
            if last_dec is None:
                for h in reversed(history):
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
                "source": self.source, "presets": _presets(self.source), "intervals": list(C.TF_PAIR.keys()),
                "price": self.price, "atr_mult": C.ATR_MULT,
                "atr": (float(self.m15["atr"].iloc[-1])
                        if self.m15 is not None and len(self.m15)
                        and pd.notna(self.m15["atr"].iloc[-1]) else None),
                "min_tp1_atr": C.MIN_TP1_ATR,
                "countdown": max(0, countdown) if countdown is not None else None,
                "tf_sec": self.tf_sec,
                "error": self.error,
                "connectivity_failed": self.connectivity_failed,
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
                "history": history[-8:],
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
            if self.m15 is None:
                return {"booting": True}
            m = self.m15.tail(400)
            h = self.h1.tail(200)
            pack = lambda df: [{"time": int(t), "open": o, "high": hi, "low": lo, "close": c,
                                "ema20": None if pd.isna(e) else round(float(e), 3),
                                "vol": 0.0 if pd.isna(v) else float(v)}
                               for t, o, hi, lo, c, e, v in zip(df["time"], df["open"], df["high"],
                                                                df["low"], df["close"], df["ema20"],
                                                                df["tick_volume"])]
            return {"market": [self.source, self.symbol, self.interval], "m15": pack(m), "h1": pack(h),
                    "forming": self.forming, "forming_h1": self.forming_h1}

    def heat_payload(self, since: int = 0) -> dict:
        """页面画挂单热力图和成交量分布用。只给图上能看到的那段时间。"""
        with self.lock:
            if self.heat is None:
                return {"available": False}
            m = self.m15
            if m is None:
                return {"booting": True}
            first = int(m["time"].iloc[-min(400, len(m))])
            tf, price = self.tf_sec, self.price
            data = self.heat.payload(tf, max(int(since or 0), first), price)
            data["key"] = f"{self.source}:{data['key']}"
            return data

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