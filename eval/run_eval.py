"""Run the pipeline on labelled clips and print event-level metrics.

    python eval/run_eval.py [--clips data/clips] [--labels data/clips/labels.csv] [--config default]

Matching: a detection matches a label of the same type and clip if the detected
interval [condition start, end] overlaps the labelled interval widened by 2 s.
Label `start_s` as the moment the behaviour begins (not when the alert is due);
`delay` is then alert time minus labelled start, including the rule duration.
A clip filmed by another camera names its settings file in cameras.csv (clip,config) next to the labels.
"""
import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TOL = 2.0


def match(labels: list, detections: list, tol: float = TOL):
    """One-to-one matching. labels: (start, end). detections: (start, end, alert).

    Returns (tp, fp, fn, delays).
    """
    used, delays = set(), []
    for d_start, d_end, alert in sorted(detections, key=lambda d: d[2]):
        for i, (l_start, l_end) in enumerate(labels):
            if i not in used and d_start <= l_end + tol and d_end >= l_start - tol:
                used.add(i)
                delays.append(alert - l_start)
                break
    tp = len(used)
    return tp, len(detections) - tp, len(labels) - tp, delays


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def run_clip(path: Path, cfg: dict):
    from app.pipeline import Pipeline
    from app.worker import file_frames

    pipe = Pipeline(cfg)
    events, t, n = [], 0.0, 0
    start = time.perf_counter()
    for t, frame, decode in file_frames(str(path), cfg["processing"]["target_fps"], realtime=False):
        pipe.timings.add("decode", decode)
        _, update, _ = pipe.process(frame, t)
        events += update.opened
        n += 1
    pipe.rules.finish()
    for e in events:
        e.end_s = e.end_s if e.end_s is not None else t
    return events, t, n, time.perf_counter() - start, pipe.timings.report()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", default="data/clips")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--config", default="default")
    ap.add_argument("--phone-model", help="try another single-class phone model, e.g. Models/phone_ft.onnx")
    ap.add_argument("--no-hand", action="store_true", help="without the close look at raised hands")
    ap.add_argument("--no-reach", action="store_true", help="without the search for phones held away from the body")
    args = ap.parse_args()

    from app.config import load_config

    cfg = load_config(args.config)
    clips_dir = Path(args.clips)
    labels_file = Path(args.labels) if args.labels else clips_dir / "labels.csv"
    labels = defaultdict(list)
    with open(labels_file, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["event_type"].strip():
                labels[(row["clip"].strip(), row["event_type"].strip())].append(
                    (float(row["start_s"]), float(row["end_s"])))

    clips = sorted(p for p in clips_dir.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})
    missing = {c for c, _ in labels} - {p.name for p in clips}
    if not clips or missing:
        sys.exit(f"missing clips in {clips_dir}: {sorted(missing) or 'no video files'}")
    cameras = {}
    if (labels_file.parent / "cameras.csv").exists():
        with open(labels_file.parent / "cameras.csv", newline="", encoding="utf-8-sig") as f:
            cameras = {row["clip"].strip(): load_config(row["config"].strip()) for row in csv.DictReader(f)}
    if args.phone_model:
        for c in (cfg, *cameras.values()):
            c["models"].update(phone=args.phone_model, phone_classes=[0])
    if args.no_reach:
        for c in (cfg, *cameras.values()):
            c["models"]["phone_reach"] = None
    if args.no_hand:
        for c in (cfg, *cameras.values()):
            c["models"]["phone_hand"] = None
    unknown = {t for _, t in labels} - set(cfg["levels"])
    if unknown:
        sys.exit(f"unknown event_type in labels: {sorted(unknown)}")

    totals = defaultdict(lambda: [0, 0, 0, []])      # type -> tp, fp, fn, delays
    seconds = frames = wall = 0.0
    stages = defaultdict(float)
    for clip in clips:
        events, duration, n, elapsed, timings = run_clip(clip, cameras.get(clip.name, cfg))
        seconds, frames, wall = seconds + duration, frames + n, wall + elapsed
        for stage, ms in timings.items():
            stages[stage] += ms * n
        for etype in cfg["levels"]:
            dets = [(e.start_s, e.end_s, e.alert_s) for e in events if e.type == etype]
            tp, fp, fn, delays = match(labels.get((clip.name, etype), []), dets)
            t = totals[etype]
            t[0] += tp
            t[1] += fp
            t[2] += fn
            t[3] += delays
            if fp or fn:
                print(f"  {clip.name}: {etype}: {fp} false, {fn} missed")
        found = ", ".join(f"{e.type} {e.start_s:.1f}-{e.end_s:.1f}s (alert {e.alert_s:.1f}s)" for e in events)
        print(f"{clip.name}: {duration:.0f}s, {found or 'no alerts'}", flush=True)

    hours = seconds / 3600
    print(f"\n{'event':<12}{'TP':>4}{'FP':>4}{'FN':>4}{'prec':>7}{'recall':>8}{'F1':>7}{'FA/h':>8}{'delay_s':>9}")
    for etype, (tp, fp, fn, delays) in totals.items():
        if not (tp or fp or fn):
            continue
        p, r, f1 = prf(tp, fp, fn)
        delay = f"{sum(delays) / len(delays):.1f}" if delays else "-"
        print(f"{etype:<12}{tp:>4}{fp:>4}{fn:>4}{p:>7.2f}{r:>8.2f}{f1:>7.2f}{fp / hours:>8.1f}{delay:>9}")
    print(f"\nvideo: {seconds / 60:.1f} min, processing speed: {frames / wall:.1f} analysed fps")
    print("ms per analysed frame: " + ", ".join(f"{s} {v / frames:.1f}" for s, v in stages.items()))


if __name__ == "__main__":
    main()
