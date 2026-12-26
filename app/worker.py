"""Video worker: a separate process that analyses every pending source.

Run with: python -m app.worker
The API only writes rows in `sources`; this supervisor starts one child process per source.
"""
import copy
import json
import multiprocessing as mp
import queue
import signal
import sys
import threading
import time

import cv2
import numpy as np

from .config import (
    EVIDENCE_DIR, LIVE_DIR, apply_settings, atomic_write, ensure_dirs, load_config, webcam_file)
from .db import EventRow, Source, SourceSettings, init_db, session
from .evidence import EvidenceRecorder
from .pipeline import Pipeline, blur_faces, draw

PHOTO_FPS = 2               # a photo never changes, so a few looks per second are enough
PHOTO_SECONDS = 30          # longest rule (20 s) + 5 s of clip after the alert, with some margin
WEBCAM_START_S = 60         # wait this long for the first webcam picture
WEBCAM_GONE_S = 15          # the browser page was closed: finish


class LatestFrameReader:
    """Read an RTSP stream in a thread and keep only the newest frame, so lag cannot build up."""

    def __init__(self, url):
        self.url = url
        self.q: queue.Queue = queue.Queue(maxsize=1)
        self.stopped = False
        self.decode_s = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        cap = cv2.VideoCapture(self.url)
        start = time.monotonic()
        while not self.stopped:
            a = time.perf_counter()
            ok, frame = cap.read()
            self.decode_s = time.perf_counter() - a
            if not ok:
                cap.release()
                time.sleep(2)                      # reconnect
                cap = cv2.VideoCapture(self.url)
                continue
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put((time.monotonic() - start, frame))
        cap.release()

    def frames(self):
        while True:
            try:
                t, frame = self.q.get(timeout=1)
            except queue.Empty:
                yield None
                continue
            yield t, frame, self.decode_s


def file_frames(path, target_fps, realtime=True):
    """Frames of a video file at roughly target_fps, timestamped in video time."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("cannot open video file")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    index, next_t, start = 0, 0.0, time.monotonic()
    while True:
        a = time.perf_counter()
        if not cap.grab():
            break
        t = index / fps
        index += 1
        if t + 1e-6 < next_t:
            continue                               # skipped frame: not converted
        ok, frame = cap.retrieve()
        if not ok:
            break
        next_t += 1 / target_fps
        decode = time.perf_counter() - a
        if realtime and (delay := t - (time.monotonic() - start)) > 0:
            time.sleep(delay)
        yield t, frame, decode
    cap.release()


def photo_frames(path):
    """A photo, treated as a scene that stays exactly like this, so the normal time rules apply."""
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError("cannot open photo")
    scale = 1280 / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for i in range(PHOTO_SECONDS * PHOTO_FPS + 1):
        yield i / PHOTO_FPS, img, 0.0


def webcam_frames(source_id: int, first_wait=WEBCAM_START_S, gone=WEBCAM_GONE_S):
    """The newest picture sent by the browser. Yields None while nothing arrives."""
    path = webcam_file(source_id)
    begin = last = time.monotonic()
    seen, said = None, begin
    limit = first_wait
    while True:
        now = time.monotonic()
        try:
            stat = path.stat()
            fresh = stat.st_mtime_ns != seen and time.time() - stat.st_mtime < 5
            data = path.read_bytes() if fresh else b""
        except OSError:
            data = b""
        if data:
            seen = stat.st_mtime_ns
            a = time.perf_counter()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                last = said = now
                limit = gone
                yield now - begin, frame, time.perf_counter() - a
                continue
        if now - last > limit:
            return
        if now - said >= 1:
            said = now
            yield None
        time.sleep(0.01)


def run_source(source_id: int):
    init_db()
    with session() as s:
        src = s.get(Source, source_id)
        url, kind, config_name, camera = src.url, src.kind, src.config, src.name
    cfg = load_config(config_name)
    if kind == "image":
        cfg["processing"].update(target_fps=PHOTO_FPS, phone_every=1)
        # Speed does not matter for a photo, and the larger model also finds people lying on the floor.
        cfg["models"].update(pose=cfg["models"]["pose_backup"], new_person_conf=0.4)
    target = cfg["processing"]["target_fps"]
    pipe = Pipeline(cfg)
    rec = EvidenceRecorder(cfg["evidence"], EVIDENCE_DIR, target)
    reader = LatestFrameReader(url) if kind == "rtsp" else None
    live = kind in ("rtsp", "webcam")
    frames = (reader.frames() if reader else webcam_frames(source_id) if kind == "webcam"
              else photo_frames(url) if kind == "image" else file_frames(url, target))

    base, drawn = copy.deepcopy(cfg), None          # areas drawn on the dashboard replace those in the file
    next_check, next_t, t = 0.0, 0.0, 0.0
    fps_ema, last = None, None
    last_frame, no_video = time.monotonic(), False

    def wall(video_s):
        """Clock time of a moment in the video, relative to the frame being processed now."""
        return time.time() - (t - video_s)

    def set_error(text):
        with session() as s:
            s.get(Source, source_id).error = text
            s.commit()

    def save(ev_id, **fields):
        with session() as s:
            row = s.get(EventRow, ev_id)
            for k, v in fields.items():
                setattr(row, k, v)
            s.commit()

    for item in frames:
        if time.monotonic() >= next_check:          # stop requests and changed areas
            next_check = time.monotonic() + 1.0
            with session() as s:
                if s.get(Source, source_id).status == "stopped":
                    break
                row = s.get(SourceSettings, source_id)
                if row and row.data != drawn:
                    drawn = row.data
                    apply_settings(cfg, base, json.loads(drawn))
        if item is None:                            # camera silent: say so instead of looking fine
            if not no_video and time.monotonic() - last_frame > 5:
                no_video = True
                rec.finish_pending()                # keep the clip of an alert just before the dropout
                set_error("No picture from the webcam. Keep the page open where you started it." if kind == "webcam"
                          else "No video from the camera. Trying to reconnect.")
                print(f"[{camera}] no video, reconnecting", flush=True)
            continue
        last_frame = time.monotonic()
        if no_video:
            no_video = False
            set_error(None)
            print(f"[{camera}] video is back", flush=True)
        t, frame, decode = item
        if live and t < next_t:
            continue
        next_t = t + 1 / target - 0.005
        pipe.timings.add("decode", decode)

        now = time.monotonic()
        if last:
            inst = 1 / max(now - last, 1e-6)
            fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst
        last = now

        people, update, overlay = pipe.process(frame, t)
        shown = frame.copy()
        if cfg["privacy"]["blur_faces"]:
            blur_faces(shown, overlay["heads"])
        draw(shown, cfg, overlay)
        rec.add(t, shown)

        for ev in update.opened:
            row = EventRow(type=ev.type, level=ev.level, camera=camera, source_id=source_id,
                           track_id=ev.track_id, confidence=ev.confidence,
                           start_time=wall(ev.start_s))
            with session() as s:
                s.add(row)
                s.commit()
            ev.uid = row.id
            snap, clip = rec.start(row.id, t)
            save(row.id, snapshot=snap, clip=clip)
            print(f"[{camera}] ALERT {ev.level} {ev.type} track={ev.track_id} t={t:.1f}s", flush=True)
        for ev in update.changed:
            save(ev.uid, level=ev.level)
        for ev in update.closed:
            save(ev.uid, end_time=wall(ev.end_s))

        atomic_write(LIVE_DIR / f"{source_id}.jpg", rec.buffer[-1][1])
        atomic_write(LIVE_DIR / f"{source_id}.json", json.dumps({
            "time": time.time(), "fps": round(fps_ema or 0, 1), "stage_ms": pipe.timings.report(),
            "progress": pipe.rules.progress(t), "door_watched": bool(cfg["zones"].get("door")) and pipe.rules.door_restricted(),
            "door_open": pipe.door_open, "door_must_open": pipe.rules.door_must_open(),
            "empty_alert": cfg["rules"]["no_operator"].get("enabled", True),
            "people": [{"track_id": p.track_id, "fatigue": round(p.fatigue), "phone": p.phone_use,
                        "down": p.down, "in_workstation": p.in_workstation} for p in people],
        }).encode())

    if reader:
        reader.stopped = True
    webcam_file(source_id).unlink(missing_ok=True)
    for ev in pipe.rules.finish():
        save(ev.uid, end_time=wall(ev.end_s))
    rec.flush()


def escalate_unacknowledged() -> None:
    """Raise the level of alerts nobody acknowledged in time, also after the video or the incident has ended."""
    now = time.time()
    with session() as s:
        for row, config in s.query(EventRow, Source.config).join(Source, Source.id == EventRow.source_id) \
                .filter(EventRow.status == "open"):
            try:
                rule = load_config(config)["rules"][row.type]
            except (OSError, ValueError, KeyError):         # settings file removed or broken
                continue
            limit = rule.get("escalate_unacked_s")
            if limit and row.level < rule["escalate_to"] and now - row.created_at >= limit:
                row.level = rule["escalate_to"]
                print(f"[{row.camera}] {row.type} not acknowledged: now {row.level}", flush=True)
        s.commit()


def _child(source_id: int):
    try:
        run_source(source_id)
        status, error = "done", None
    except Exception as e:                          # report the failure on the source row
        print(f"source {source_id} failed: {e}", file=sys.stderr, flush=True)
        status, error = "error", str(e)[:500]
    with session() as s:
        src = s.get(Source, source_id)
        if src.status != "stopped":
            src.status, src.error = status, error
            s.commit()


def main():
    ensure_dirs()
    init_db()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    with session() as s:                            # resume after a restart
        for src in s.query(Source).filter(Source.status == "running"):
            src.status = "pending"
        # Incidents cut off by the restart would otherwise look as if they never ended.
        s.query(EventRow).filter(EventRow.end_time.is_(None)).update({"end_time": time.time()})
        s.commit()
    children: dict[int, mp.Process] = {}
    print("worker ready", flush=True)
    while True:
        with session() as s:
            for src in s.query(Source).filter(Source.status == "pending"):
                if src.id not in children:
                    src.status = "running"
                    s.commit()
                    children[src.id] = mp.Process(target=_child, args=(src.id,), daemon=True)
                    children[src.id].start()
            for sid, proc in list(children.items()):
                if not proc.is_alive():
                    src = s.get(Source, sid)
                    if src.status == "running":     # child crashed without reporting
                        src.status, src.error = "error", f"worker exited with code {proc.exitcode}"
                        s.commit()
                    del children[sid]
        escalate_unacknowledged()
        time.sleep(1)


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()
