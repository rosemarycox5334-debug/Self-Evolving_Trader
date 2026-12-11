"""实盘链路回放：用真实币安【历史】K 线喂进实盘同一套引擎，几分钟跑完整一局。

目的：验证"实盘一局 从头→落盘→写 cards_live→补三重障碍标签"这条
从没端到端跑过的链路（LiveEngine._finalize / _check_labels）有没有问题。

- 复用 LiveEngine 的引擎、经验卡、提示词、落盘逻辑，保证和真实盘完全一致。
- 行情来自币安历史 K 线（真实数据），但按可调速度快进，不等真实收盘。
- 真 AI 调用（DeepSeek），会花钱。
- settings_path=None / heat_cache=None：绝不碰用户真实的设置和热力图存盘。
- 辅助数据（订单流/热力图）在历史时点取不到实时盘口，默认关闭，避免噪音。

启动：python -m web.replay_live   然后打开 http://127.0.0.1:8778/
只绑 127.0.0.1。
"""
from __future__ import annotations
import dataclasses
import json
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from sim import config as C, labels as LAB
from web import binance_feed as F
from web.live import LiveEngine, LIVE_EP_DIR, LIVE_CARDS_DIR

STATIC = Path(__file__).resolve().parent / "static"
PORT = 8778

# 历史回放要拉多少根，确保 warmup(200) + 推进(最多80) 足够，并多留冗余
HIST_M15 = 1000
HIST_H1 = 400


class ReplayRunner:
    """驱动一局历史回放。自己逐根 feed，把每步状态快照出来给前端。"""

    def __init__(self):
        self.lock = threading.RLock()
        self.eng: LiveEngine | None = None
        self.thread: threading.Thread | None = None
        self.symbol = "XAUUSDT"
        self.interval = "15m"
        self.speed = 1.2            # 每根 K 线之间 sleep 秒数（越小越快）
        self.running = False
        self.phase = "idle"          # idle / booting / planning / feeding / done / error
        self.cursor = 0              # 当前喂到第几根（相对 start_index）
        self.total = 0               # 本局计划最多走多少根
        self.start_index = 0
        self.log: list[dict] = []    # 体检/事件日志（给前端的报告）
        self.report: dict | None = None   # 结局体检报告
        self.error = ""
        self.df_m15: pd.DataFrame | None = None
        self.df_h1: pd.DataFrame | None = None
        self.start_t = 0

    # ---------------- 日志 ----------------
    def _say(self, level: str, msg: str):
        with self.lock:
            self.log.append({"t": int(time.time()), "level": level, "msg": msg})
            self.log = self.log[-200:]

    # ---------------- 启动一局 ----------------
    def start(self, symbol: str, interval: str, speed: float, bars_back: int):
        if self.running:
            return {"ok": False, "error": "已有一局在跑，先停掉"}
        self.symbol = (symbol or "XAUUSDT").upper().strip()
        self.interval = interval if interval in C.TF_PAIR else "15m"
        self.speed = max(0.0, min(10.0, float(speed)))
        self.bars_back = max(0, int(bars_back))
        self.running = True
        self.phase = "booting"
        self.cursor = 0
        self.total = C.MAX_BARS
        self.log = []
        self.report = None
        self.error = ""
        self.thread = threading.Thread(target=self._run, name="replay", daemon=True)
        self.thread.start()
        return {"ok": True}

    def stop(self):
        self.running = False
        return {"ok": True}

    # ---------------- 主流程 ----------------
    def _run(self):
        try:
            self._say("info", f"开始回放 {self.symbol} {self.interval}（真实币安历史行情 + 真 AI）")
            C.set_timeframe(self.interval)
            high = C.TF_PAIR.get(self.interval, "1h")

            # 1) 拉历史 K 线（真实币安数据）
            self._say("info", "拉取币安历史 K 线…")
            m, _ = F.klines(self.symbol, self.interval, HIST_M15)
            h, _ = F.klines(self.symbol, high, HIST_H1)
            if len(m) < C.WARMUP_BARS + C.MAX_BARS + 5:
                raise RuntimeError(f"历史 K 线不够：只有 {len(m)} 根")
            m = F.add_indicators(m, self.interval)
            h = F.add_indicators(h, high)
            self.df_m15, self.df_h1 = m, h
            self._say("ok", f"拿到 M15 {len(m)} 根、{high} {len(h)} 根")

            # 2) 建实盘引擎（安全参数：不碰真实存盘）
            eng = LiveEngine(self.symbol, self.interval,
                             settings_path=None, heat_cache=None, source="binance")
            eng.orderflow_on = False     # 历史时点没有实时盘口，关掉辅助避免噪音
            eng.heat_ai_on = False
            eng.m15 = m
            eng.h1 = h
            eng.price = float(m["close"].iloc[-1])
            # 实盘用实时 H1 provider；回放也让它从历史 df_h1 取"已收盘"H1
            import sim.data as D
            D.H1_PROVIDER = self._h1_provider
            self.eng = eng
            self._say("ok", "实盘引擎就绪（settings_path=None, heat_cache=None，未碰真实存盘）")

            # 3) 选开局点：从 warmup 之后、留足推进空间处起步
            #    bars_back>0 则回看更久的历史起点，便于复现；否则用最接近当下的可用点
            last = len(m) - 1
            start_idx = last - C.MAX_BARS - self.bars_back
            start_idx = max(C.WARMUP_BARS, min(start_idx, last - C.MAX_BARS))
            self.start_index = start_idx
            self.start_t = int(m["time"].iloc[start_idx])

            # 4) 开局 plan
            self.phase = "planning"
            self._say("info", f"开局 plan（看第 {start_idx} 根之前的 {C.WARMUP_BARS} 根）…")
            eng._new_episode_at(m, start_idx - 1)
            r = eng.runner
            self._say("ok", f"开局周期={r.plan.cycle} 阻力={r.plan.upper:.2f} "
                            f"支撑={r.plan.lower:.2f} skip={r.plan.skip}")
            if r.plan.skip > 0:
                self._say("warn", f"AI 判铁丝网，开局就 skip={r.plan.skip}")

            # 5) 逐根喂到结局
            self.phase = "feeding"
            j = start_idx
            fed = 0
            while self.running and not r.done and j <= last:
                r.feed(m, j)
                fed += 1
                with self.lock:
                    self.cursor = fed
                    eng.price = float(m["close"].iloc[j])
                j += 1
                if self.speed > 0:
                    time.sleep(self.speed)
            if not self.running:
                self._say("warn", "被手动停止")
                self.phase = "done"
                return
            if not r.done:
                r.finish_data_end()
                self._say("warn", "历史数据用尽，按未成交超时收尾")

            self._say("ok", f"本局结束：{r.ep.outcome if r.ep else '无'} "
                            f"R={r.ep.result_R if r.ep else None}（走了 {fed} 根）")

            # 6) 验证落盘链路（这是本次的核心目的）
            self._verify_finalize(eng, r, m)

            self.phase = "done"
        except Exception as e:
            self.error = str(e)
            self.phase = "error"
            self._say("err", f"回放崩了：{e}")
            traceback.print_exc()
        finally:
            self.running = False

    def _h1_provider(self, m15_close_time: int, n):
        h = self.df_h1
        hi = C.TF_SECONDS[C.TF_PAIR.get(self.interval, "1h")]
        closed = h[h["time"] + hi <= m15_close_time]
        if n:
            closed = closed.tail(n)
        return closed.reset_index(drop=True)

    # ---------------- 落盘链路体检 ----------------
    def _verify_finalize(self, eng: LiveEngine, r, m):
        rep = {"checks": [], "ok": True}

        def chk(name, ok, detail=""):
            rep["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
            if not ok:
                rep["ok"] = False
            self._say("ok" if ok else "err", f"[体检] {name}：{'通过' if ok else '失败'} {detail}")

        ep = r.ep
        chk("一局有 Episode 对象", ep is not None)
        if ep is None:
            self.report = rep
            return

        # 记下落盘前的卡库行数，验证实盘是否真写了新卡
        before = _count_live_cards()

        # 真正调用实盘的落盘流程
        try:
            eng._finalize(r)
            chk("_finalize 没有抛异常", True)
        except Exception as e:
            chk("_finalize 没有抛异常", False, str(e))
            self.report = rep
            return

        # 产物文件
        ep_path = LIVE_EP_DIR / f"{ep.episode_id}.json"
        chk("episodes_live 落盘文件存在", ep_path.exists(), str(ep_path))
        d = {}
        if ep_path.exists():
            try:
                d = json.loads(ep_path.read_text(encoding="utf-8"))
                chk("落盘 JSON 可解析", True,
                    f"id={d.get('episode_id')} outcome={d.get('outcome')} R={d.get('result_R')}")
                chk("带 symbol 字段", d.get("symbol") == self.symbol, str(d.get("symbol")))
                chk("带 meta.source=binance_live",
                    d.get("meta", {}).get("source") == "binance_live")
            except Exception as e:
                chk("落盘 JSON 可解析", False, str(e))

        # 写卡（只有成交出结果的局才写卡）
        after = _count_live_cards()
        new_cards = after - before
        if ep.result_R is not None:
            chk("成交局写了 cards_live", new_cards > 0,
                f"新增 {new_cards} 张（{before}→{after}）")
            # 检查新卡带 symbol
            try:
                cyc_file = LIVE_CARDS_DIR / f"{ep.cycle if ep.cycle in C.CYCLES else '震荡区间'}.jsonl"
                if cyc_file.exists():
                    last_line = cyc_file.read_text(encoding="utf-8").strip().splitlines()[-1]
                    card = json.loads(last_line)
                    chk("新卡带 symbol 字段", card.get("symbol") == self.symbol, str(card.get("symbol")))
            except Exception as e:
                chk("新卡带 symbol 字段", False, str(e))
        else:
            chk("未成交局不写卡（符合预期）", new_cards == 0, f"新增 {new_cards} 张")

        # 三重障碍标签：实盘要等局末 K 线走完才算。回放里历史 K 线已全在，手动触发一次。
        if ep.result_R is not None:
            try:
                eng.pending_labels = [ep.episode_id]
                eng.m15 = m    # 确保 _check_labels 能看到足够长的 df
                eng._check_labels()
                d2 = json.loads(ep_path.read_text(encoding="utf-8"))
                has_label = "labels" in d2 and bool(d2["labels"])
                # 成交局才可能有标签；没成交的 compute_labels 返回 {}
                detail = json.dumps(d2.get("labels", {}), ensure_ascii=False)[:200]
                chk("三重障碍标签已补上", has_label, detail)
            except Exception as e:
                chk("三重障碍标签已补上", False, str(e))

        rep["episode"] = {
            "id": ep.episode_id, "cycle": ep.cycle, "outcome": ep.outcome,
            "R": ep.result_R, "upper": ep.upper, "lower": ep.lower,
            "steps": len(ep.steps),
            "calls": eng.ai.usage["calls"] if eng.ai else 0,
            "prompt_tokens": eng.ai.usage["prompt"] if eng.ai else 0,
            "ep_path": str(ep_path),
            "labels": json.loads(ep_path.read_text(encoding="utf-8")).get("labels", {})
                      if ep_path.exists() else {},
        }
        self.report = rep

    # ---------------- 给前端的状态 ----------------
    def state(self) -> dict:
        eng = self.eng
        with self.lock:
            r = eng.runner if eng else None
            st = r.state if r else None
            plan = r.plan if r else None
            steps = []
            if r and r.ep:
                from web.live import _compact
                steps = [_compact(s, r.episode_id) for s in r.ep.steps]
            elif r and r.skip_events:
                from web.live import _compact
                steps = [_compact(s, r.episode_id) for s in r.skip_events]
            last_dec = next((s for s in reversed(steps) if s.get("kind") == "decision"
                             and s.get("action") not in ("filled", "auto_exit")), None)
            ub = list(r.upper_band) if r and r.upper_band else None
            lb = list(r.lower_band) if r and r.lower_band else None
            price = eng.price if eng else None
            out = {
                "phase": self.phase, "running": self.running, "error": self.error,
                "symbol": self.symbol, "interval": self.interval,
                "high_interval": C.TF_PAIR.get(self.interval, "1h"),
                "speed": self.speed,
                "cursor": self.cursor, "total": self.total,
                "start_index": self.start_index, "start_t": self.start_t,
                "price": price,
                "ai": {"busy": eng.ai_busy if eng else False,
                       "task": eng.ai_task if eng else "",
                       "phase": r.phase if r else "planning",
                       "skip_left": r.skip_left if r else 0},
                "episode": {"id": r.episode_id if r else None},
                "plan": None if plan is None else {
                    "cycle": plan.cycle, "upper": plan.upper, "lower": plan.lower,
                    "reason": plan.reason, "skip": plan.skip,
                    "upper_band": ub, "lower_band": lb},
                "position": _pos(st.position, price, st.risk) if st and st.position else None,
                "pending": dataclasses.asdict(st.pending) if st and st.pending else None,
                "last_decision": last_dec,
                "timeline": steps,
                "log": self.log[-60:],
                "report": self.report,
            }
        return out

    def bars(self) -> dict:
        with self.lock:
            m = self.df_m15
            h = self.df_h1
            cur = self.start_index + self.cursor if m is not None else 0
        if m is None:
            return {"booting": True}
        # 只给到"当前已喂到"的那根为止，制造逐根展开的效果
        vm = m.iloc[:cur + 1].tail(400)
        vh = h[h["time"] <= int(m["time"].iloc[min(cur, len(m) - 1)])].tail(200)
        pack = lambda df: [{"time": int(t), "open": float(o), "high": float(hi),
                            "low": float(lo), "close": float(c),
                            "ema20": None if pd.isna(e) else round(float(e), 3)}
                           for t, o, hi, lo, c, e in zip(df["time"], df["open"], df["high"],
                                                         df["low"], df["close"], df["ema20"])]
        return {"m15": pack(vm), "h1": pack(vh)}

    def trace(self) -> dict:
        eng = self.eng
        t = eng.ai.last_trace if eng and eng.ai else None
        return t or {}

    def stream_events(self):
        # 复用 LiveEngine 的 SSE 流（AI 边想边推）
        eng = self.eng
        if eng is None:
            def _empty():
                yield "event: snapshot\ndata: {\"log\":[],\"cur\":{\"id\":0,\"done\":true}}\n\n"
            return _empty()
        return eng.stream_events()


def _count_live_cards() -> int:
    total = 0
    if not LIVE_CARDS_DIR.exists():
        return 0
    for p in LIVE_CARDS_DIR.glob("*.jsonl"):
        try:
            total += sum(1 for _ in p.open("r", encoding="utf-8"))
        except OSError:
            pass
    return total


def _pos(p, price, risk) -> dict:
    d = dataclasses.asdict(p)
    if price is not None and risk:
        d["float_R"] = round(((price - p.entry) if p.side == "buy" else (p.entry - price)) / risk, 3)
    d["risk"] = risk
    return d


# ======================= Web =======================
RUN = ReplayRunner()
app = FastAPI(title="Self-Evolving Trader · 实盘链路回放")


@app.get("/")
def index():
    return FileResponse(STATIC / "replay_live.html", headers={"Cache-Control": "no-store"})


@app.get("/api/state")
def api_state():
    return JSONResponse(RUN.state())


@app.get("/api/bars")
def api_bars():
    return JSONResponse(RUN.bars())


@app.get("/api/trace")
def api_trace():
    return JSONResponse(RUN.trace())


@app.post("/api/start")
async def api_start(req: Request):
    body = await req.json()
    return JSONResponse(RUN.start(body.get("symbol", "XAUUSDT"),
                                  body.get("interval", "15m"),
                                  body.get("speed", 1.2),
                                  body.get("bars_back", 0)))


@app.post("/api/stop")
def api_stop():
    return JSONResponse(RUN.stop())


@app.get("/api/stream")
def api_stream():
    return StreamingResponse(RUN.stream_events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


from fastapi.staticfiles import StaticFiles
app.mount("/static", StaticFiles(directory=STATIC), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
