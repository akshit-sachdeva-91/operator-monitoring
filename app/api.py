"""REST API, live stream and dashboard. Run with: uvicorn app.api:app --host 0.0.0.0"""
import asyncio
import json
import os
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv

load_dotenv()

from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from . import auth  # noqa: E402
from .config import (  # noqa: E402
    CONFIG_DIR, EVIDENCE_DIR, LIVE_DIR, ROOT, UPLOAD_DIR, atomic_write, load_config, webcam_file)
from .db import EventRow, Source, SourceSettings, init_db, session  # noqa: E402

WEB_DIR = Path(os.getenv("WEB_DIR", ROOT / "web" / "out"))      # built dashboard
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_FRAME_BYTES = 3_000_000


@asynccontextmanager
async def lifespan(_app):
    init_db()
    auth.seed_admin()
    yield


app = FastAPI(title="Operator Monitoring", version="1.0", lifespan=lifespan)
app.include_router(auth.router)
api = APIRouter(prefix="/api", dependencies=[Depends(auth.require_user)])


@app.get("/api/health", tags=["system"])
def health():
    return {"status": "ok"}


def _check_config(name: str):
    try:
        load_config(name)
    except (OSError, ValueError) as e:
        raise HTTPException(422, f"bad config '{name}': {e}") from e


def _source_dict(s: Source) -> dict:
    return {"id": s.id, "name": s.name, "config": s.config, "kind": s.kind,
            "status": s.status, "error": s.error}


def _add_source(name, config, url, kind, settings=None) -> dict:
    with session() as s:
        src = Source(name=name[:100], config=config, url=url, kind=kind)
        s.add(src)
        s.flush()
        if settings:
            s.add(SourceSettings(source_id=src.id, data=settings))
        s.commit()
        return _source_dict(src)


@api.get("/configs", tags=["sources"])
def list_configs():
    """Names of the camera settings files, to choose from when adding a source."""
    return sorted((p.stem for p in CONFIG_DIR.glob("*.yaml")), key=lambda n: (n != "default", n))


@api.get("/rules", tags=["events"])
def alert_rules():
    """Level and time limits of every alert type, per camera settings file."""
    keys = ("duration_s", "threshold", "escalate_after_s", "escalate_unacked_s", "escalate_to")
    out = {}
    for name in list_configs():
        try:
            cfg = load_config(name)
        except (OSError, ValueError):
            continue
        out[name] = {t: {"level": level, **{k: cfg["rules"][t][k] for k in keys if k in cfg["rules"][t]}}
                     for t, level in cfg["levels"].items()}
    return out


class Camera(BaseModel):
    name: str
    url: str
    config: str = "default"


@api.post("/cameras", tags=["sources"], status_code=201)
def add_camera(cam: Camera):
    if not re.match(r"^rtsps?://", cam.url):
        raise HTTPException(422, "url must start with rtsp://")
    _check_config(cam.config)
    with session() as s:                        # the same camera again: keep the areas marked last time
        known = s.query(SourceSettings).join(Source, Source.id == SourceSettings.source_id) \
            .filter(Source.url == cam.url).order_by(Source.id.desc()).first()
    return _add_source(cam.name, cam.config, cam.url, "rtsp", known.data if known else None)


class Webcam(BaseModel):
    config: str = "default"


@api.post("/webcam", tags=["sources"], status_code=201)
def add_webcam(cam: Webcam):
    """Start a webcam source. The browser then sends its pictures to /sources/{id}/frame."""
    _check_config(cam.config)
    return _add_source("Webcam", cam.config, "", "webcam")


@api.post("/sources/{source_id}/frame", tags=["sources"])
async def webcam_frame(source_id: int, request: Request):
    """One JPEG picture from the browser's webcam. Only the newest one is kept."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_FRAME_BYTES:
            raise HTTPException(413, "picture too large")
    if data[:2] != b"\xff\xd8":
        raise HTTPException(422, "expected a JPEG picture")

    def save():
        with session() as s:
            src = s.get(Source, source_id)
        if not src or src.kind != "webcam":
            raise HTTPException(404, "no such webcam")
        if src.status in ("pending", "running"):
            atomic_write(webcam_file(source_id), bytes(data))
        return {"status": src.status}
    return await asyncio.to_thread(save)


Share = Annotated[float, Field(ge=0, le=1)]
Area = Annotated[list[tuple[Share, Share]], Field(min_length=3, max_length=20)]


class Settings(BaseModel):
    door: Area | None = None                # corners as shares of the picture size; None = as in the settings file
    workstation: Area | None = None
    empty_alert: bool | None = None         # raise an alert when nobody is at the workstation


@api.get("/sources/{source_id}/settings", tags=["sources"])
def get_settings(source_id: int) -> Settings:
    with session() as s:
        row = s.get(SourceSettings, source_id)
        return Settings.model_validate_json(row.data) if row else Settings()


@api.put("/sources/{source_id}/settings", tags=["sources"])
def change_settings(source_id: int, settings: Settings):
    """Mark the restricted door or the seat on a running camera or webcam, or switch the empty-workstation alert on or off."""
    with session() as s:
        src = s.get(Source, source_id)
        if not src or src.kind not in ("webcam", "rtsp"):
            raise HTTPException(404, "no such camera")
        s.merge(SourceSettings(source_id=source_id, data=settings.model_dump_json()))
        s.commit()
    return settings


@api.post("/videos", tags=["sources"], status_code=201)
def add_video(file: UploadFile = File(...), config: str = Form("default")):
    """Upload a video or a photo."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXT | IMAGE_EXT:
        raise HTTPException(422, f"unsupported file type: {ext or 'none'}")
    _check_config(config)
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    with open(path, "wb") as out:
        shutil.copyfileobj(file.file, out)
    return _add_source(Path(file.filename).name, config, str(path), "image" if ext in IMAGE_EXT else "file")


@api.get("/sources", tags=["sources"])
def list_sources():
    with session() as s:
        return [_source_dict(x) for x in s.query(Source).order_by(Source.id.desc()).limit(50)]


@api.post("/sources/{source_id}/stop", tags=["sources"])
def stop_source(source_id: int):
    with session() as s:
        src = s.get(Source, source_id)
        if not src:
            raise HTTPException(404, "no such source")
        src.status = "stopped"
        s.commit()
        return _source_dict(src)


def _live_json(source_id: int) -> dict:
    try:
        state = json.loads((LIVE_DIR / f"{source_id}.json").read_text())
        if time.time() - state["time"] < 5:
            return state
    except (OSError, ValueError):
        pass
    return {"people": [], "fps": 0, "progress": {}, "door_watched": False, "door_open": None, "door_must_open": True,
            "empty_alert": True}


@api.get("/sources/{source_id}/state", tags=["live"])
def live_state(source_id: int):
    return _live_json(source_id)


@api.get("/sources/{source_id}/live.mjpg", tags=["live"])
async def live_video(source_id: int):
    async def stream():
        path, last, idle = LIVE_DIR / f"{source_id}.jpg", None, 0

        def finished():
            with session() as s:
                src = s.get(Source, source_id)
                return not src or src.status not in ("pending", "running")
        # Each frame ends with the next boundary: browsers only draw a frame once they see it.
        yield b"--frame\r\n"
        while True:
            try:
                mtime = path.stat().st_mtime_ns
                if mtime != last:
                    last, idle = mtime, 0
                    yield b"Content-Type: image/jpeg\r\n\r\n" + path.read_bytes() + b"\r\n--frame\r\n"
            except OSError:
                pass
            idle += 1
            # End the stream after the last picture: a browser allows only six open connections.
            if idle % 40 == 0 and await asyncio.to_thread(finished):
                return
            await asyncio.sleep(0.05)
    return StreamingResponse(stream(), media_type="multipart/x-mixed-replace; boundary=frame")


def _query_events(type=None, level=None, status=None, camera=None, since=None, limit=100):
    with session() as s:
        q = s.query(EventRow)
        for column, value in ((EventRow.type, type), (EventRow.level, level),
                              (EventRow.status, status), (EventRow.camera, camera)):
            if value:
                q = q.filter(column == value)
        if since:
            q = q.filter(EventRow.start_time >= since)
        return [e.as_dict() for e in q.order_by(EventRow.created_at.desc()).limit(min(limit, 500))]


@api.get("/events", tags=["events"])
def list_events(type: str | None = None, level: str | None = None, status: str | None = None,
                camera: str | None = None, since: float | None = None, limit: int = 100):
    return _query_events(type, level, status, camera, since, limit)


@api.get("/events/stream", tags=["events"])
async def event_stream():
    """Server-Sent Events: the latest events, sent whenever they change."""
    async def gen():
        last = None
        while True:
            data = json.dumps(await asyncio.to_thread(_query_events, limit=200))
            if data != last:
                last = data
                yield f"data: {data}\n\n"
            else:
                yield ": keep-alive\n\n"
            await asyncio.sleep(1)
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def _get(s, event_id) -> EventRow:
    row = s.get(EventRow, event_id)
    if not row:
        raise HTTPException(404, "no such event")
    return row


@api.get("/events/{event_id}", tags=["events"])
def get_event(event_id: str):
    with session() as s:
        d = _get(s, event_id).as_dict()
    d["clip_url"] = f"/api/events/{event_id}/clip"
    d["snapshot_url"] = f"/api/events/{event_id}/snapshot"
    return d


def _evidence(event_id, attr):
    with session() as s:
        name = getattr(_get(s, event_id), attr)
    path = EVIDENCE_DIR / name if name else None
    if not path or not path.exists():
        raise HTTPException(404, "evidence not ready")
    return FileResponse(path)


@api.get("/events/{event_id}/clip", tags=["events"])
def get_clip(event_id: str):
    return _evidence(event_id, "clip")


@api.get("/events/{event_id}/snapshot", tags=["events"])
def get_snapshot(event_id: str):
    return _evidence(event_id, "snapshot")


def _set_status(event_id: str, status: str) -> dict:
    with session() as s:
        row = _get(s, event_id)
        if row.status == "resolved":
            raise HTTPException(409, "event is already resolved")
        row.status = status
        row.acknowledged_at = row.acknowledged_at or time.time()
        s.commit()
        return row.as_dict()


@api.post("/events/{event_id}/acknowledge", tags=["events"])
def acknowledge(event_id: str):
    return _set_status(event_id, "acknowledged")


@api.post("/events/{event_id}/resolve", tags=["events"])
def resolve(event_id: str):
    return _set_status(event_id, "resolved")


app.include_router(api)
if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True))       # last, so /api and /docs win
else:
    print(f"dashboard not built ({WEB_DIR} is missing): run npm install and npm run build in web/", flush=True)
