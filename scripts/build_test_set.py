"""Build the labelled test clips in data/clips (the labels are in data/clips/labels.csv).

    python scripts/build_test_set.py

None of the source clips was used while developing the rules. Same sources and licences as
download_samples.py: room_* = GMDCSA24 (MIT, real recordings), others = linoyts/wan_* (Apache 2.0, AI-generated).
"""
from concurrent.futures import ThreadPoolExecutor

from download_samples import OUT, ROOM, WAN, _render, fetch, loop_scenes

CLIPS = OUT.parent / "clips"
NIGHT = "hue=s=0,eq=brightness=-0.18:contrast=0.75,noise=alls=6:allf=t"        # dim, grey, noisy
SCREEN = "drawbox=x=380:y=400:w=560:h=320:color=0x101418:t=fill"                 # a monitor in front

# clip: (scenes, effect); a scene is (source, from_s, to_s, seconds)
TESTS = {
    "t01_leaves_seat_returns": ([("room_16-7", 0, 3.4, 12), ("room_14-7", 0, 5.8, 5.8), ("room_14-7", 4.8, 5.8, 26),
                                 ("room_13-7", 0, 6.2, 6.2), ("room_13-7", 5, 6.2, 8)], "null"),
    "t02_falls_from_chair": ([("room_13-7", 0, 6.2, 6.2), ("room_16-8", 0, 6, 6), ("room_16-8", 5, 6, 22)], "null"),
    "t03_falls_partly_out_of_view": ([("room_01-8", 0, 2, 12), ("room_01-8", 0, 6.8, 6.8), ("room_01-8", 5.8, 6.8, 20)], "null"),
    "t04_night_slumps_on_bed": ([("room_17-6", 0, 2, 8), ("room_17-6", 0, 6.8, 6.8), ("room_17-6", 5.8, 6.8, 20)], NIGHT),
    "t05_phone_call_far": ([("room_19-5", 6.9, 9.8, 10), ("room_02-5", 0, 10.5, 24)], "null"),
    "t06_phone_close": ([("wan_writing_0", 0, 5, 12), ("wan_scrolling_on_phone_0", 0, 5, 16),
                         ("wan_eating_0", 0, 5, 12), ("wan_taking_photo_4", 0, 5, 16)], "null"),
    "t07_yawning": ([("wan_nodding_head_5", 1, 5, 12), ("wan_yawning_1", 0, 5, 30)], "null"),
    "t08_night_yawning": ([("wan_yawning_8", 0, 5, 32)], NIGHT),
    "t09_reads_and_drinks": ([("room_09-5", 0, 12, 24), ("room_20-5", 2.8, 17.4, 24)], "null"),
    "t10_nods_and_talks": ([("wan_nodding_head_1", 0, 5, 16), ("wan_laughing_1", 0, 5, 16), ("wan_nodding_head_3", 0, 5, 12)], "null"),
    "t11_behind_screen": ([("room_05-7", 3, 10.4, 40)], SCREEN),
}


def two_people():
    """Two seats side by side (no source clip shows two people): one person leaves, the other keeps reading."""
    out = CLIPS / "t12_two_people_one_leaves.mp4"
    if out.exists():
        return
    loop_scenes("pair_left", [("room_16-7", 0, 3.4, 10), ("room_14-7", 0, 3, 3), ("room_14-7", 4.8, 5.8, 27)])
    loop_scenes("pair_right", [("room_05-7", 6, 10.4, 40)])
    _render(["-i", OUT / "pair_left.mp4", "-i", OUT / "pair_right.mp4"],
            "[0:v]crop=640:720:0:0[a];[1:v]crop=640:720:320:0[b];[a][b]hstack=shortest=1", out)


def main():
    CLIPS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted({scene[0] for scenes, _ in TESTS.values() for scene in scenes})
    with ThreadPoolExecutor(8) as pool:
        def url(name):
            kind, rest = name.split("_", 1)
            action, number = rest.rsplit("_", 1) if kind == "wan" else (None, None)
            return f"{ROOM}{rest}.mp4" if kind == "room" else f"{WAN}{action}/resolve/main/{number}.mp4"
        list(pool.map(lambda n: fetch(n + ".mp4", url(n)), names))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda t: loop_scenes(t[0], t[1][0], CLIPS, t[1][1]), TESTS.items()))
    two_people()
    print("test clips:", len(list(CLIPS.glob("*.mp4"))))


if __name__ == "__main__":
    main()
