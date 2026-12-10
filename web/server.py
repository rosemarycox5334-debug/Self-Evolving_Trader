"""实战看盘服务。启动：python -m web.server  然后打开 http://127.0.0.1:8777/

只绑定 127.0.0.1。/replay/ 下是原来的回放器（viz 目录）。
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from web.live import LiveEngine, saved_market

STATIC = Path(__file__).resolve().parent / "static"
VIZ = ROOT / "viz"
PORT = 8777

app = FastAPI(title="Self-Evolving Trader Live")
engine = LiveEngine(*saved_market())      # 上次用的品种和周期；第一次用默认的 XAUUSDT 15m


@app.on_event("startup")
def _start():
    import threading
    threading.Thread(target=engine.start, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/state")
def api_state():
    if engine.m15 is None:
        return JSONResponse({"booting": True, "error": engine.error})
    return JSONResponse(engine.state())


@app.get("/api/bars")
def api_bars():
    if engine.m15 is None:
        return JSONResponse({"booting": True})
    return JSONResponse(engine.bars())


@app.get("/api/heat")
def api_heat(since: int = 0):
    if engine.m15 is None:
        return JSONResponse({"booting": True})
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
    return JSONResponse(engine.request_switch(body.get("symbol"), body.get("interval")))


@app.get("/api/config")
def api_config():
    return JSONResponse(engine.get_config())


@app.post("/api/config")
async def api_set_config(req: Request):
    body = await req.json()
    return JSONResponse(engine.set_config(body))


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
