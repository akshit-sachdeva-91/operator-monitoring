"""Model wrappers: YOLO pose, YOLO phone detector, MediaPipe face landmarks."""
import atexit
import math
import os
from types import SimpleNamespace

import cv2
import numpy as np

from ..config import resolve
from .fatigue import FaceSignals

# Face mesh indices for the eye aspect ratio: (corner, top1, top2, corner, bottom2, bottom1)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)


DEVICE = os.getenv("DEVICE", "cpu")


def _load_yolo(path: str, task: str):
    """Load the configured weights: ONNX on the CPU, or the .pt file on a GPU or if the ONNX export is missing."""
    from ultralytics import YOLO

    p = resolve(path)
    # ONNX is for the CPU. On a GPU, ONNX Runtime tunes itself again for every new crop size, which is far slower.
    if p.suffix == ".onnx" and (not p.exists() or (DEVICE != "cpu" and p.with_suffix(".pt").exists())):
        p = p.with_suffix(".pt")
    if not p.exists():
        raise FileNotFoundError(f"model not found: {p} (run scripts/download_models.py)")
    return YOLO(str(p), task=task)


class PoseDetector:
    def __init__(self, cfg, path_key="pose", conf_key="pose_conf"):
        self.model = _load_yolo(cfg[path_key], "pose")
        self.conf, self.imgsz = cfg[conf_key], cfg["imgsz"]

    def __call__(self, frame):
        """Return (boxes[n,6]: x1,y1,x2,y2,conf,cls ; keypoints[n,17,3])."""
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                               device=DEVICE, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 6)), np.zeros((0, 17, 3))
        return r.boxes.data.cpu().numpy(), r.keypoints.data.cpu().numpy()


class PhoneDetector:
    def __init__(self, cfg, key="phone", margins=(0.15, 0.1), model=None):
        self.model = model or _load_yolo(cfg[key], "detect")
        self.conf, self.imgsz = cfg[f"{key}_conf"], cfg.get(f"{key}_imgsz", cfg["phone_imgsz"])
        self.classes = cfg[f"{key}_classes"]
        self.margins = margins          # searched beside and above the person, as shares of the box size

    def __call__(self, frame, person_box):
        """Phones near one person, as [n,5]: x1,y1,x2,y2,conf in frame coordinates.

        Searching a crop around the person makes a small phone several times larger for the model.
        """
        x1, y1, x2, y2 = person_box
        mx, my, below = self.margins[0] * (x2 - x1), self.margins[1] * (y2 - y1), 0.1 * (y2 - y1)
        return self.search(frame, (x1 - mx, y1 - my, x2 + mx, y2 + below))

    def search(self, frame, area):
        """Phones inside one area of the frame, in the same format."""
        h, w = frame.shape[:2]
        x1, y1 = int(max(0, area[0])), int(max(0, area[1]))
        x2, y2 = int(min(w, area[2])), int(min(h, area[3]))
        if x2 - x1 < 10 or y2 - y1 < 10:
            return np.zeros((0, 5))
        r = self.model.predict(frame[y1:y2, x1:x2], conf=self.conf, imgsz=self.imgsz, classes=self.classes,
                               device=DEVICE, verbose=False)[0]
        return r.boxes.data.cpu().numpy()[:, :5] + np.array([x1, y1, x1, y1, 0])


class Tracker:
    """ByteTrack (Kalman filter + IoU matching, keeps low-score boxes for occlusion)."""

    def __init__(self, fps: float, new_conf: float):
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(track_high_thresh=0.45, track_low_thresh=0.1, new_track_thresh=new_conf,
                               track_buffer=int(fps * 5), match_thresh=0.8, fuse_score=True)
        self.tracker = BYTETracker(args)

    def __call__(self, boxes: np.ndarray):
        """Return a list of (track_id, detection_index)."""
        from ultralytics.engine.results import Boxes

        tracks = self.tracker.update(Boxes(boxes.astype(np.float32), (1, 1)))
        return [(int(t[4]), int(t[-1])) for t in tracks]


class FaceAnalyzer:
    def __init__(self, cfg):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        path = resolve(cfg["face"])
        if not path.exists():
            raise FileNotFoundError(f"model not found: {path} (run scripts/download_models.py)")
        self.mp = mp
        # IMAGE mode: each crop may belong to a different person.
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True))
        atexit.register(self.landmarker.close)      # closing it later, during shutdown, prints an error

    def __call__(self, crop) -> FaceSignals | None:
        if min(crop.shape[:2]) < 192:
            s = 192 / min(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        h, w = crop.shape[:2]
        pts = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]])

        def ear(idx):
            a, b, c, d, e, f = pts[list(idx)]
            return (np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * np.linalg.norm(a - d) + 1e-6)

        shapes = {c.category_name: c.score for c in res.face_blendshapes[0]}
        rot = np.array(res.facial_transformation_matrixes[0])[:3, :3]
        pitch = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
        return FaceSignals(
            ear=float((ear(LEFT_EYE) + ear(RIGHT_EYE)) / 2),
            blink=(shapes.get("eyeBlinkLeft", 0) + shapes.get("eyeBlinkRight", 0)) / 2,
            jaw_open=shapes.get("jawOpen", 0),
            pitch=pitch)
