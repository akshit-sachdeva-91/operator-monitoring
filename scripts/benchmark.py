"""Per-stage timing on one video resized to 720p.

    python scripts/benchmark.py path/to/video.mp4 [--device cpu|0] [--frames 200]
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--config", default="default")
    args = ap.parse_args()
    os.environ["DEVICE"] = args.device

    import cv2

    from app.config import load_config
    from app.pipeline import Pipeline, Timings
    from app.worker import file_frames

    cfg = load_config(args.config)
    pipe = Pipeline(cfg)
    n = people = 0
    start = None
    for t, frame, decode in file_frames(args.video, cfg["processing"]["target_fps"], realtime=False):
        frame = cv2.resize(frame, (1280, 720))
        found, _, _ = pipe.process(frame, t)
        if start is None:                      # first frame is warm-up, for the models that run rarely too
            pipe.backup_pose(frame)
            pipe.phone(frame, (0, 0, 1280, 720))
            if pipe.phone_reach:
                pipe.phone_reach(frame, (0, 0, 1280, 720))
            pipe.timings, start = Timings(), time.perf_counter()
            continue
        pipe.timings.add("decode", decode)
        n, people = n + 1, people + len(found)
        if n >= args.frames:
            break
    if not n:
        sys.exit("video too short")
    print(f"device={args.device} frames={n} mean people={people / n:.1f} "
          f"fps={n / (time.perf_counter() - start):.1f}")
    print("ms per frame:", pipe.timings.report())


if __name__ == "__main__":
    main()
