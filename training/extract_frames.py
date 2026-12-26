"""Extract frames to label for phone-detector fine-tuning, with draft labels from the pretrained model.

    python training/extract_frames.py data/train_videos --every 1.0

Then correct the YOLO labels in CVAT / Label Studio (class 0 = mobile phone). Cups, remotes and
desk handsets must have NO box: frames without boxes are the hard negatives.
Use different recordings from the test clips, or the evaluation is not valid.
Videos whose name starts with "val_" go to the validation split.
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("videos")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    ap.add_argument("--out", default=str(ROOT / "data" / "phone_ds"))
    args = ap.parse_args()

    model = YOLO(str(ROOT / "Models" / "yolo11s.pt"))
    out = Path(args.out)
    for video in sorted(Path(args.videos).iterdir()):
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            continue
        split = "val" if video.name.startswith("val_") else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        step = max(int((cap.get(cv2.CAP_PROP_FPS) or 25) * args.every), 1)
        i = 0
        while cap.grab():
            if i % step == 0:
                frame = cap.retrieve()[1]
                name = f"{video.stem}_{i:06d}"
                label = out / "labels" / split / f"{name}.txt"
                if not label.exists():          # never overwrite corrected labels
                    boxes = model.predict(frame, classes=[67], conf=0.2, verbose=False)[0].boxes
                    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), frame)
                    label.write_text("".join(
                        "0 " + " ".join(f"{v:.6f}" for v in xywh) + "\n" for xywh in boxes.xywhn.tolist()))
            i += 1
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: phone\n")
    print(f"draft dataset in {out} - correct the labels before training")


if __name__ == "__main__":
    main()
