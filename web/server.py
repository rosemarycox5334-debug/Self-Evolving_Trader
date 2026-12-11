"""实战看盘服务。启动：python -m web.server  然后打开 http://127.0.0.1:8777/

只绑定 127.0.0.1。/replay/ 下是原来的回放器（viz 目录）。
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from sim.config import CYCLES
from web.card_browser import browse_cards
from web.live import LiveEngine, saved_market

STATIC = Path(__file__).resolve().parent / "static"
VIZ = ROOT / "viz"
PORT = 8777

app = FastAPI(title="Self-Evolving Trader Live")
symbol, interval, source = saved_market()
engine = LiveEngine(symbol, interval, source=source)


@app.on_event("startup")
def _start():
    import threading
    threading.Thread(target=engine.start, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/state")
def api_state():
    return JSONResponse(engine.state())


@app.get("/api/bars")
def api_bars():
    return JSONResponse(engine.bars())


@app.get("/api/heat")
def api_heat(since: int = 0):
    return JSONResponse(engine.heat_payload(since))


@app.get("/api/trace")
def api_trace():
    return JSONResponse(engine.trace())


@app.post("/api/toggle")
def api_toggle():
    return JSONResponse({"paused": engine.toggle_pause()})


@app.post("/api/switch")
async def api_switch(req: Request):
    body = await req.json()
    return JSONResponse(engine.request_switch(body.get("symbol"), body.get("interval"), body.get("source")))


@app.get("/api/config")
def api_config():
    return JSONResponse(engine.get_config())


@app.post("/api/config")
async def api_set_config(req: Request):
    body = await req.json()
    return JSONResponse(engine.set_config(body))


@app.get("/api/experience-cards")
def api_experience_cards(source: str = "backtest", cycle: str = CYCLES[0], page: int = Query(1, ge=1)):
    if source not in ("backtest", "live") or cycle not in CYCLES:
        return JSONResponse({"error": "无效的经验卡来源或市场周期"}, status_code=400)
    return JSONResponse(browse_cards(source, cycle, page), headers={"Cache-Control": "no-store"})


@app.post("/api/feishu/test")
def api_feishu_test(req: Request):
    if req.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        return JSONResponse({"ok": False, "error": "请从飞书通知设置中发起测试"}, status_code=415)
    return JSONResponse(engine.test_feishu())


@app.get("/api/stream")
def api_stream():
    """AI 实时分析：SSE 流式推送（思考 + 正文增量）。"""
    return StreamingResponse(engine.stream_events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")
if VIZ.exists():
    app.mount("/replay", StaticFiles(directory=VIZ, html=True), name="replay")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
