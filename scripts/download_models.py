"""Fetch pretrained weights into Models/ and export the YOLO models to ONNX."""
import shutil
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "Models"
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task")


def main():
    from ultralytics import YOLO

    MODELS.mkdir(exist_ok=True)
    face = MODELS / "face_landmarker.task"
    if not face.exists():
        tmp = face.with_suffix(".part")
        urllib.request.urlretrieve(FACE_URL, tmp)
        shutil.move(tmp, face)
    for name in ("yolo11n-pose", "yolo11s-pose", "yolo11s"):
        onnx = MODELS / f"{name}.onnx"
        if not onnx.exists():
            model = YOLO(str(MODELS / f"{name}.pt"))        # downloads if missing
            model.export(format="onnx", imgsz=640, dynamic=True, simplify=True)
    print("models ready:", sorted(p.name for p in MODELS.iterdir()))


if __name__ == "__main__":
    main()
