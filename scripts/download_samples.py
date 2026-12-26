"""Fetch a few public sample clips into data/samples.

Sources on Hugging Face:
  GMDCSA24 (E. Alam et al.), copy Voxel51/GMNCSA24-FO, MIT licence: real recordings
  linoyts/wan_*, Apache 2.0: AI-generated clips (Wan 2.1), used for phone, cup and fatigue
"""
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "samples"
HF = "https://huggingface.co/datasets/"
ROOM, WAN = HF + "Voxel51/GMNCSA24-FO/resolve/main/data/", HF + "linoyts/wan_"
CLIPS = {
    "leaves_seat.mp4": ROOM + "01.mp4",        # sits, stands up, walks away
    "arrives_reads.mp4": ROOM + "14.mp4",      # walks in, sits, reads
    "sits_writing.mp4": ROOM + "22-3.mp4",     # sits and writes
    "drinks_desk.mp4": WAN + "drinking_water/resolve/main/1.mp4",
    "phone_desk.mp4": WAN + "scrolling_on_phone/resolve/main/4.mp4",
    "drinks_stage.mp4": WAN + "drinking_water/resolve/main/7.mp4",
    "phone_bench.mp4": WAN + "scrolling_on_phone/resolve/main/8.mp4",
    "fall_curled.mp4": ROOM + "18-4.mp4",
    "fall_side.mp4": ROOM + "15-2.mp4",
    "fall_back.mp4": ROOM + "14-4.mp4",
    "fall_flat.mp4": ROOM + "19-2.mp4",
    "laughs.mp4": WAN + "laughing/resolve/main/8.mp4",
    "eyes_closed.mp4": WAN + "yawning/resolve/main/0.mp4",      # eyes shut for the first 1.3 s
    "yawns.mp4": WAN + "yawning/resolve/main/7.mp4",
}


def _render(inputs, filters, out, *encode):
    """Run ffmpeg into a temporary name, so an interrupted run never leaves a half-written clip."""
    tmp = out.with_suffix(".part")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, inputs), "-filter_complex", filters,
                    "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", *encode, "-f", "mp4", str(tmp)], check=True)
    tmp.replace(out)


def loop_scenes(name, scenes, folder=OUT, effect="null"):
    """Join scenes of (clip, from_s, to_s, seconds) into one 720p video.

    Each part plays forwards then backwards, repeated for the given seconds. It is rendered first
    and repeated as an input: ffmpeg's loop filter gives other lengths in other versions.
    """
    out = folder / f"{name}.mp4"
    if out.exists():
        return
    with tempfile.TemporaryDirectory() as tmp:
        inputs = []
        for i, (clip, a, b, secs) in enumerate(scenes):
            part = Path(tmp) / f"{i}.mp4"
            _render(["-i", OUT / f"{clip}.mp4"],
                    f"trim={a}:{b},fps=30,scale=1280:-2,crop=1280:720,setsar=1,format=yuv420p,"
                    "setpts=PTS-STARTPTS,split[f][g];[g]reverse[r];[f][r]concat", part, "-crf", "14")
            inputs += ["-stream_loop", "-1", "-t", secs, "-i", part]
        _render(inputs, f"concat=n={len(scenes)},{effect}", out)


def fetch(name, url):
    if not (OUT / name).exists():
        tmp = OUT / (name + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(OUT / name)


def main():
    demo = "--demo" in sys.argv         # only what the RTSP simulator needs
    OUT.mkdir(parents=True, exist_ok=True)
    for name, remote in CLIPS.items():
        if demo and name not in ("leaves_seat.mp4", "arrives_reads.mp4"):
            continue
        fetch(name, remote)
    if not demo:
        build_test_clips()
    empty_seat()
    print("samples:", sorted(p.name for p in OUT.glob("*.mp4")))


def build_test_clips():
    # No clip has two people, so place two clips side by side: one person leaves, one stays.
    pair = OUT / "two_people_synthetic.mp4"
    if not pair.exists():
        _render(["-i", OUT / "leaves_seat.mp4", "-i", OUT / "sits_writing.mp4"],
                "[0:v]fps=30,scale=640:360[a];[1:v]fps=30,scale=640:360[b];"
                "[a][b]hstack=shortest=1,pad=1280:720:0:180", pair)
    # The generated clips last 5 s: play a part of each forwards and backwards to fill the scene.
    loop_scenes("phone_vs_cup_synthetic", [("drinks_desk", 0, 5, 16), ("phone_desk", 0, 5, 16),
                                           ("drinks_stage", 0, 5, 16), ("phone_bench", 0, 5, 16)])
    loop_scenes("fatigue_synthetic", [("laughs", 0, 5, 16), ("phone_bench", 0, 5, 16), ("eyes_closed", 0, 1.3, 24)])
    loop_scenes("yawn_synthetic", [("yawns", 0, 5, 24)])
    # Real falls; the person lies still for only 2-6 s, so the last second is repeated.
    for clip, start, end in (("fall_curled", 0, 11.5), ("fall_side", 0, 11.5), ("fall_back", 0, 12), ("fall_flat", 5, 15)):
        loop_scenes(f"{clip}_extended", [(clip, start, end, end - start), (clip, end - 1, end, 12)])
    loop_scenes("sits_still_extended", [("sits_writing", 0, 9, 24)])


def empty_seat():
    # No clip shows an empty seat for 20 s, so join: leaves, stays away 25 s, returns, leaves again 25 s.
    leaves, away = ("leaves_seat", 0, 11.4, 11.4), ("leaves_seat", 9.4, 11.2, 25)
    loop_scenes("empty_seat_synthetic", [leaves, away, ("arrives_reads", 0, 11, 11), leaves, away])


if __name__ == "__main__":
    main()
