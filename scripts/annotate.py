"""Draw boxes, track ids and zones on a video and print a short tracking summary.

    python scripts/annotate.py data/samples/leaves_seat.mp4 --config sample_room
"""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, load_config  # noqa: E402
from app.evidence import EvidenceRecorder, write_clip  # noqa: E402
from app.pipeline import Pipeline, draw  # noqa: E402
from app.worker import file_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument("--config", default="default")
    args = ap.parse_args()

    cfg = load_config(args.config)
    fps = cfg["processing"]["target_fps"]
    pipe = Pipeline(cfg)
    encode = EvidenceRecorder(cfg["evidence"], DATA_DIR, fps).encode
    frames, seen, zone = [], defaultdict(list), []
    busy = 0.0
    for t, frame, _ in file_frames(str(args.video), fps, realtime=False):
        start = time.perf_counter()
        people, update, overlay = pipe.process(frame, t)
        busy += time.perf_counter() - start
        for p in people:
            seen[p.track_id].append((t, p.in_workstation, p.fatigue))
        count = sum(p.in_workstation for p in people)
        if not zone or zone[-1][1] != count:
            zone.append((round(t, 1), count))
        for e in update.opened:
            print(f"ALERT {e.level} {e.type} at {t:.1f}s")
        frames.append(encode(draw(frame, cfg, overlay)))

    out = DATA_DIR / "annotated" / f"{args.video.stem}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_clip(out, frames, fps)
    print(f"{args.video.name}: {len(frames)} frames, {len(frames) / busy:.1f} fps, ms {pipe.timings.report()}")
    for tid, obs in seen.items():
        print(f"  person #{tid}: {obs[0][0]:.1f}-{obs[-1][0]:.1f}s, in zone {sum(o[1] for o in obs)}/{len(obs)} frames, "
              f"max fatigue {max(o[2] for o in obs):.0f}")
    print("  people in zone (time, count):", zone)
    print("  saved", out)


if __name__ == "__main__":
    main()
