"""Build the small fine-tuning set for the phone detector in data/phone_ds.

    python training/build_phone_set.py

- hand_labels.csv: phone held to the ear, far from the camera (boxes drawn by hand on GMDCSA24 clip 01)
- close-up phones (linoyts/wan_*): boxes drafted by the pretrained model, then checked by eye
- "not a phone": glasses, books, cups, a laptop; these frames have no box
- public images: harshdadiya-wappnet/phone_detection (Apache 2.0), a random 120 + 40
No clip used here appears in the test set (data/clips).
"""
import csv
import json
import random
import shutil
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from download_samples import OUT, ROOM, WAN, fetch  # noqa: E402

DS = ROOT / "data" / "phone_ds"
PUBLIC = "https://huggingface.co/datasets/harshdadiya-wappnet/phone_detection/resolve/main/"
HAND_VAL_FROM = 9.0         # hand-labelled frames after this second are for validation
CLOSE = {"train": ["scrolling_on_phone_1", "scrolling_on_phone_2", "scrolling_on_phone_4", "scrolling_on_phone_6",
                   "scrolling_on_phone_9"],
         "val": ["scrolling_on_phone_7", "scrolling_on_phone_8"]}
NOT_PHONE = {"train": ["01-5", "18-3", "07-7", "06-6", "17-3", "04-5"], "val": ["14-3", "12-5", "13-5"]}


def save(split, name, image, boxes):
    """boxes: x1,y1,x2,y2 in pixels of the image."""
    h, w = image.shape[:2]
    cv2.imwrite(str(DS / "images" / split / f"{name}.jpg"), image)
    lines = [f"0 {(a + c) / 2 / w:.6f} {(b + d) / 2 / h:.6f} {(c - a) / w:.6f} {(d - b) / h:.6f}" for a, b, c, d in boxes]
    (DS / "labels" / split / f"{name}.txt").write_text("\n".join(lines))


def frame_at(clip, seconds=None, part=None):
    cap = cv2.VideoCapture(str(OUT / f"{clip}.mp4"))
    if part is not None:
        seconds = part * cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    return cap.read()[1]


def person_crop(pose, frame):
    """The same crop the app searches for a phone."""
    boxes = pose.predict(frame, conf=0.25, verbose=False, device="cpu")[0].boxes
    if not len(boxes):
        return 0, 0, frame.shape[1], frame.shape[0]
    x1, y1, x2, y2 = boxes.xyxy[int(boxes.conf.argmax())].tolist()
    mx, my = 0.15 * (x2 - x1), 0.1 * (y2 - y1)
    return (int(max(0, x1 - mx)), int(max(0, y1 - my)),
            int(min(frame.shape[1], x2 + mx)), int(min(frame.shape[0], y2 + my)))


def main():
    shutil.rmtree(DS, ignore_errors=True)
    for split in ("train", "val"):
        (DS / "images" / split).mkdir(parents=True)
        (DS / "labels" / split).mkdir(parents=True)
    room = ["01"] + NOT_PHONE["train"] + NOT_PHONE["val"]
    for name in room:
        fetch(f"room_{name}.mp4", f"{ROOM}{name}.mp4")
    for name in CLOSE["train"] + CLOSE["val"]:
        action, number = name.rsplit("_", 1)
        fetch(f"wan_{name}.mp4", f"{WAN}{action}/resolve/main/{number}.mp4")
    pose, detect = YOLO(str(ROOT / "Models" / "yolo11n-pose.pt")), YOLO(str(ROOT / "Models" / "yolo11s.pt"))

    with open(Path(__file__).with_name("hand_labels.csv"), newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            t, box = float(row["time_s"]), [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
            frame = frame_at(row["clip"], t)
            x1, y1, x2, y2 = person_crop(pose, frame)
            split = "val" if t >= HAND_VAL_FROM else "train"
            # In training also a tighter crop (upper half), so the phone is seen at two sizes.
            for n, bottom in enumerate([y2, y1 + (y2 - y1) * 6 // 10] if split == "train" else [y2]):
                a, b, c, d = max(box[0], x1), max(box[1], y1), min(box[2], x2), min(box[3], bottom)
                save(split, f"ear_{i:02d}_{n}", frame[y1:bottom, x1:x2], [(a - x1, b - y1, c - x1, d - y1)])

    for split in ("train", "val"):
        for name in CLOSE[split]:
            for part in (0.05, 0.35, 0.65, 0.95):
                frame = frame_at(f"wan_{name}", part=part)
                boxes = detect.predict(frame, classes=[67], conf=0.2, verbose=False, device="cpu")[0].boxes.xyxy.tolist()
                if boxes:
                    save(split, f"close_{name}_{int(part * 100):02d}", frame, boxes)
        for name in NOT_PHONE[split]:
            for part in (0.1, 0.3, 0.5, 0.7, 0.9):
                frame = frame_at(f"room_{name}", part=part)
                x1, y1, x2, y2 = person_crop(pose, frame)
                save(split, f"none_{name}_{int(part * 100)}", frame[y1:y2, x1:x2], [])

    random.seed(1)
    for remote, split, count in (("train", "train", 120), ("valid", "val", 40)):
        with urllib.request.urlopen(PUBLIC + remote + "/_annotations.coco.json") as r:
            coco = json.load(r)
        boxes = defaultdict(list)
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            boxes[a["image_id"]].append((x, y, x + w, y + h))

        def add(image, remote=remote, split=split, boxes=boxes):
            tmp = DS / f"{split}_{image['id']}.tmp"
            urllib.request.urlretrieve(PUBLIC + remote + "/" + image["file_name"], tmp)
            save(split, f"public_{image['id']:04d}", cv2.imread(str(tmp)), boxes[image["id"]])
            tmp.unlink()

        with ThreadPoolExecutor(12) as pool:
            list(pool.map(add, random.sample(coco["images"], count)))

    (DS / "data.yaml").write_text(
        f"path: {DS.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: phone\n")
    for split in ("train", "val"):
        files = list((DS / "labels" / split).glob("*.txt"))
        print(split, len(files), "images,", sum(1 for f in files if f.stat().st_size), "with a phone")


if __name__ == "__main__":
    main()
