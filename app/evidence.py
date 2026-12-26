"""Rolling frame buffer and evidence writing (snapshot + clip around the alert start)."""
import shutil
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def write_clip(path: Path, frames: list, fps: float) -> None:
    """Encode JPEG frames to H.264 (plays in browsers); fall back to mp4v without ffmpeg."""
    if not frames:
        return
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", f"{fps:.3f}",
             "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
             "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            input=b"".join(frames), check=True)
        return
    first = cv2.imdecode(np.frombuffer(frames[0], np.uint8), cv2.IMREAD_COLOR)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, first.shape[1::-1])
    for j in frames:
        out.write(cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR))
    out.release()


class EvidenceRecorder:
    """Clip window is [alert - pre_s, alert + post_s].

    The incident "start" for evidence is the moment the alert fires: the condition
    itself began duration_s earlier, which can be far longer than a 5 s pre-roll.
    """

    def __init__(self, cfg: dict, out_dir: Path, fps: float):
        self.pre, self.post = cfg["pre_s"], cfg["post_s"]
        self.width, self.fps = cfg["width"], fps
        self.dir = out_dir
        self.buffer: deque = deque()     # (t, jpeg bytes)
        self.pending: list = []          # (end_time, clip_path, [(t, jpeg bytes)])
        self.encoder = ThreadPoolExecutor(1)    # encoding must not pause the video analysis

    def encode(self, frame) -> bytes:
        if frame.shape[1] > self.width:
            frame = cv2.resize(frame, (self.width, frame.shape[0] * self.width // frame.shape[1]))
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def add(self, t: float, frame) -> None:
        jpg = self.encode(frame)
        self.buffer.append((t, jpg))
        while self.buffer and t - self.buffer[0][0] > self.pre:
            self.buffer.popleft()
        for item in self.pending[:]:
            item[2].append((t, jpg))
            if t >= item[0]:
                self._finish(item)

    def start(self, name: str, t: float) -> tuple[str, str]:
        """Save a snapshot now and schedule the clip. Returns (snapshot name, clip name)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        frames = list(self.buffer)
        if frames:
            (self.dir / f"{name}.jpg").write_bytes(frames[-1][1])
        self.pending.append((t + self.post, self.dir / f"{name}.mp4", frames))
        return f"{name}.jpg", f"{name}.mp4"

    def _finish(self, item) -> None:
        self.pending.remove(item)
        self.encoder.submit(self._encode_clip, item[1], item[2])

    def _encode_clip(self, path: Path, frames: list) -> None:
        # Use the frame rate actually reached, so the clip plays at real speed.
        seconds = frames[-1][0] - frames[0][0] if frames else 0
        fps = (len(frames) - 1) / seconds if seconds > 0 else self.fps
        tmp = path.with_name(f"{path.stem}.part.mp4")
        try:
            write_clip(tmp, [j for _, j in frames], fps)
            tmp.replace(path)            # a half-written clip is never visible
        except (subprocess.CalledProcessError, OSError) as e:
            print(f"evidence clip failed for {path.name}: {e}", flush=True)

    def finish_pending(self) -> None:
        """Write unfinished clips with the frames so far, e.g. when the camera drops out."""
        for item in self.pending[:]:
            self._finish(item)

    def flush(self) -> None:
        self.finish_pending()
        self.encoder.shutdown(wait=True)
