"""Fine-tune the phone detector and report before/after on the same validation set.

    python training/build_phone_set.py
    python training/finetune_phone.py --device 0        # GPU; leave out --device for the CPU
"""
import argparse
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
COCO_PHONE = 67


def evaluate(weights, data, device, conf=0.4, iou_thr=0.5, classes=None):
    """Precision/recall/F1 at the app's confidence, in total and per kind of image (first part of the file name)."""
    import yaml

    spec = yaml.safe_load(Path(data).read_text())
    images = sorted((Path(spec["path"]) / spec["val"]).glob("*.jpg"))
    model = YOLO(str(weights))
    counts = defaultdict(lambda: [0, 0, 0])
    for img in images:
        tp = fp = fn = 0
        r = model.predict(str(img), conf=conf, classes=classes, device=device, verbose=False)[0]
        h, w = r.orig_shape
        label = Path(str(img).replace("images", "labels")).with_suffix(".txt")
        truth = []
        for line in label.read_text().split("\n"):
            if line.strip():
                _, cx, cy, bw, bh = map(float, line.split())
                truth.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        used = set()
        for box in r.boxes.xyxy.tolist():
            best = max((i for i in range(len(truth)) if i not in used),
                       key=lambda i: iou(box, truth[i]), default=None)
            if best is not None and iou(box, truth[best]) >= iou_thr:
                used.add(best)
                tp += 1
            else:
                fp += 1
        fn += len(truth) - len(used)
        for group in ("all", img.stem.split("_")[0]):
            counts[group] = [a + b for a, b in zip(counts[group], (tp, fp, fn))]
    lines = []
    for group, (tp, fp, fn) in counts.items():
        p = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
        lines.append(f"  {group:<7} TP={tp:<3} FP={fp:<3} FN={fn:<3} precision={p:.2f} recall={rec:.2f} F1={f1:.2f}")
    return "\n".join(lines)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data" / "phone_ds" / "data.yaml"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    base = ROOT / "Models" / "yolo11s.pt"
    before = evaluate(base, args.data, args.device, classes=[COCO_PHONE])
    result = YOLO(str(base)).train(data=args.data, epochs=args.epochs, batch=args.batch, imgsz=640,
                                   device=args.device, freeze=10, patience=15, workers=2,
                                   project=str(ROOT / "data" / "runs"), name="phone")
    best = Path(result.save_dir) / "weights" / "best.pt"
    after = evaluate(best, args.data, args.device)

    onnx = Path(YOLO(str(best)).export(format="onnx", imgsz=640, dynamic=True, simplify=True))
    target = ROOT / "Models" / "phone_ft.onnx"
    target.write_bytes(onnx.read_bytes())
    print(f"\nBEFORE (pretrained yolo11s)\n{before}\nAFTER (fine-tuned)\n{after}")
    print("To use it, set in config: models.phone: Models/phone_ft.onnx and models.phone_classes: [0]")


if __name__ == "__main__":
    main()
