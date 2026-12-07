from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import jwt
from fastapi import (
    FastAPI,
    Header,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .ai import Pipeline
from .config import settings
from .hub import BroadcastHub
from .opus_codec import OPUS_AVAILABLE, OPUS_ERROR
from .tokens import create_mic_token, decode_app_token

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("api")
START_TIME = time.time()

pipeline: Pipeline | None = None
hub: BroadcastHub | None = None


def _hub() -> BroadcastHub:
    assert hub is not None
    return hub


def _pipeline() -> Pipeline:
    assert pipeline is not None
    return pipeline


def _bearer(authorization: str | None) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    try:
        return decode_app_token(authorization[7:])
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="invalid token") from exc


def _require_mic(authorization: str | None) -> dict:
    payload = _bearer(authorization)
    if payload.get("role") != "mic":
        raise HTTPException(status_code=403, detail="mic token required")
    return payload


def _require_admin(key: str) -> None:
    if not settings.admin_key or key != settings.admin_key:
        raise HTTPException(status_code=401, detail="bad admin key")


def _recording_rows(limit: int | None = None) -> list[dict]:
    base = settings.recordings_dir
    if not base.exists():
        return []

    rows: list[dict] = []
    for session in base.iterdir():
        if not session.is_dir():
            continue
        meta = {}
        meta_file = session / "meta.json"
        if meta_file.exists():
            with contextlib.suppress(Exception):
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
        rows.append(
            {
                "session": session.name,
                "files": sorted(f.name for f in session.iterdir() if f.is_file()),
                "meta": meta,
                "mtime": session.stat().st_mtime,
            }
        )
    rows.sort(key=lambda row: row["mtime"], reverse=True)
    return rows[:limit] if limit else rows


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global pipeline, hub

    settings.prepare()
    log.info("recordings: %s", settings.recordings_dir)
    if settings.app_secret == "change-me" or settings.admin_key == "change-me":
        log.warning("default secrets in use — set APP_SECRET and ADMIN_KEY")

    pipeline = Pipeline()
    try:
        await asyncio.to_thread(pipeline.load)
    except Exception:
        log.exception("AI pipeline failed to load; /ws/mic will reject connections")
    hub = BroadcastHub(pipeline)

    try:
        yield
    finally:
        if hub is not None:
            await hub.close_all()
        if pipeline is not None:
            # Give the VRAM back (Ollama would otherwise keep the model loaded).
            await asyncio.to_thread(pipeline.close)


app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


# ── Broadcast control ────────────────────────────────────────────────
@app.post("/api/mic/token")
async def mic_token(x_admin_key: str = Header(default="", alias="X-Admin-Key")):
    _require_admin(x_admin_key)
    return {"token": create_mic_token(), "sample_rate": 16000}


@app.get("/api/live")
async def live_status():
    return _hub().snapshot()


@app.delete("/api/mic")
async def end_broadcast(
    x_admin_key: str = Header(default="", alias="X-Admin-Key"),
    authorization: str | None = Header(default=None),
):
    if x_admin_key:
        _require_admin(x_admin_key)
    else:
        _require_mic(authorization)
    await _hub().close_all()
    return {"ok": True}


# ── Media WebSockets ─────────────────────────────────────────────────
async def _ws_mic_auth(ws: WebSocket) -> bool:
    token = ws.query_params.get("token", "")
    if not token:
        await ws.close(code=4401, reason="missing token")
        return False
    try:
        payload = decode_app_token(token)
    except jwt.PyJWTError:
        await ws.close(code=4401, reason="bad token")
        return False
    if payload.get("role") != "mic":
        await ws.close(code=4403, reason="wrong role")
        return False
    return True


@app.websocket("/ws/mic")
async def ws_mic(ws: WebSocket):
    if not await _ws_mic_auth(ws):
        return

    await ws.accept()
    try:
        mic = await _hub().attach_mic(ws)
    except RuntimeError as exc:
        await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
        await ws.close(code=4409)
        return

    await ws.send_text(json.dumps({"type": "ready", "sample_rate": 16000}))

    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            data = message.get("bytes")
            if data:
                mic.feed(data)
            elif message.get("text") == "ping":
                await ws.send_text('{"type":"pong"}')
    except WebSocketDisconnect:
        pass
    except RuntimeError:
        pass
    finally:
        await _hub().detach_mic(ws)


@app.websocket("/ws/listen")
async def ws_listen(ws: WebSocket):
    requested_codec = ws.query_params.get("codec", "pcm")
    await ws.accept()

    try:
        listener = await _hub().attach_listener(ws, requested_codec)
    except RuntimeError as exc:
        await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
        await ws.close(code=4409)
        return

    await ws.send_text(
        json.dumps(
            {
                "type": "state",
                "status": "live" if _hub().mic_ws is not None else "waiting",
                "sample_rate": settings.audio_out_rate,
                "codec": listener.codec,
            }
        )
    )
    listener.start()

    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            text = message.get("text")
            if not text:
                continue
            if text == "ping":
                listener.offer_text('{"type":"pong"}')
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                continue
            if payload.get("type") == "codec" and payload.get("value") == "pcm":
                listener.codec = "pcm"
    except WebSocketDisconnect:
        pass
    except RuntimeError:
        pass
    finally:
        await _hub().detach_listener(listener)


# ── Recordings ───────────────────────────────────────────────────────
@app.get("/api/admin/recordings")
async def admin_recordings(x_admin_key: str = Header(default="", alias="X-Admin-Key")):
    _require_admin(x_admin_key)
    return {"sessions": _recording_rows()}


@app.get("/api/admin/recordings/{session}/{filename}")
async def admin_download_recording(
    session: str,
    filename: str,
    x_admin_key: str = Header(default="", alias="X-Admin-Key"),
):
    _require_admin(x_admin_key)

    base = settings.recordings_dir.resolve()
    folder = (base / Path(session).name).resolve()
    file_path = (folder / Path(filename).name).resolve()

    if not str(folder).startswith(str(base)) or not str(file_path).startswith(
        str(folder)
    ):
        raise HTTPException(status_code=400, detail="bad path")
    if file_path.suffix.lower() not in {".opus", ".wav", ".jsonl", ".json"}:
        raise HTTPException(status_code=400, detail="bad file type")
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="not found")

    return FileResponse(file_path, filename=file_path.name)


# ── Admin ────────────────────────────────────────────────────────────
@app.get("/api/admin/overview")
async def admin_overview(x_admin_key: str = Header(default="", alias="X-Admin-Key")):
    _require_admin(x_admin_key)
    current = _pipeline()
    return {
        "pipeline": {"loaded": current.loaded, "error": current.load_error},
        "opus": {"available": OPUS_AVAILABLE, "error": OPUS_ERROR},
        "broadcast": _hub().snapshot(),
        "recordings": _recording_rows(limit=8),
        "uptime_s": round(time.time() - START_TIME, 1),
        "mock_ai": settings.mock_ai,
        "max_listeners": settings.max_listeners,
    }


@app.delete("/api/admin/broadcast")
async def admin_end_broadcast(
    x_admin_key: str = Header(default="", alias="X-Admin-Key"),
):
    _require_admin(x_admin_key)
    await _hub().close_all()
    return {"ok": True}


# ── Health ───────────────────────────────────────────────────────────
@app.get("/healthz")
async def healthz():
    current = _pipeline()
    return {
        "api": "ok",
        "mock_ai": settings.mock_ai,
        "pipeline": {
            "loaded": current.loaded,
            "error": current.load_error,
        },
        "mt": current.mt_status(),
        "tts": current.tts_status(),
        "opus": {"available": OPUS_AVAILABLE, "error": OPUS_ERROR},
        "broadcast": _hub().snapshot(),
    }


# ── Web ──────────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory=str(settings.web_dir)), name="static")


@app.get("/home")
async def home_page():
    return FileResponse(settings.web_dir / "home.html")


@app.get("/")
async def listener_page():
    return FileResponse(settings.web_dir / "listener.html")


@app.get("/mic")
async def mic_page():
    return FileResponse(settings.web_dir / "mic.html")


@app.get("/test")
async def test_page():
    return FileResponse(settings.web_dir / "test.html")


@app.get("/server")
async def server_page():
    return FileResponse(settings.web_dir / "server.html")
