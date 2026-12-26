"""Tests for the rule engine, fatigue score, geometry, evaluation matching and API auth."""
import cv2
import numpy as np
import pytest

from app.config import load_config
from app.rules import Person, RuleEngine
from app.vision import geometry as geo
from app.vision.fatigue import FaceSignals, FatigueState
from eval.run_eval import match


@pytest.fixture
def cfg():
    return load_config("default")


def run(engine, seconds, people, start=0.0, step=0.5):
    opened, closed, changed = [], [], []
    for i in range(int(seconds / step) + 1):
        t = start + i * step
        u = engine.update(t, people(t))
        opened += u.opened
        closed += u.closed
        changed += u.changed
    return opened, closed, changed


def operator(**kw):
    return Person(track_id=1, confidence=0.9, in_workstation=True, **kw)


def test_one_incident_gives_one_event(cfg):
    opened, _, _ = run(RuleEngine(cfg), 60, lambda t: [operator(phone_use=True, phone_conf=0.8)])
    assert [e.type for e in opened] == ["phone_use"]
    assert opened[0].alert_s == 10 and opened[0].level == "L1"


def test_short_phone_use_is_ignored(cfg):
    opened, _, _ = run(RuleEngine(cfg), 30, lambda t: [operator(phone_use=t < 8, phone_conf=0.8)])
    assert opened == []


def test_flicker_within_grace_does_not_split_event(cfg):
    opened, closed, _ = run(RuleEngine(cfg), 40,
                            lambda t: [operator(phone_use=not 20 <= t < 21, phone_conf=0.8)])
    assert len(opened) == 1 and closed == []


def test_empty_zone_and_return(cfg):
    opened, closed, _ = run(RuleEngine(cfg), 50, lambda t: [] if t < 30 else [operator()])
    assert [e.type for e in opened] == ["no_operator"] and opened[0].alert_s == 20
    assert closed[0].end_s == 29.5


def test_one_of_two_leaving_does_not_alert(cfg):
    second = Person(track_id=2, confidence=0.9, in_workstation=True)
    opened, _, _ = run(RuleEngine(cfg), 60, lambda t: [operator(), second] if t < 10 else [operator()])
    assert opened == []


def test_new_track_id_continues_the_same_event(cfg):
    def people(t):
        return [Person(track_id=1 if t < 15 else 7, confidence=0.9, in_workstation=True,
                       phone_use=True, phone_conf=0.8)]
    opened, closed, _ = run(RuleEngine(cfg), 40, people)
    assert len(opened) == 1 and closed == []


def test_scattered_false_phone_detections_do_not_alert(cfg):
    opened, _, _ = run(RuleEngine(cfg), 40, lambda t: [operator(phone_use=t % 1.5 == 0, phone_conf=0.5)])
    assert opened == []


def test_phone_hidden_now_and_then_at_the_door_still_alerts(cfg):
    """The door and the phone rule work side by side, and a phone hidden for 3 s does not restart the 10 s."""
    cfg["rules"]["door_entry"].update(trigger="person", enabled=True, forbidden_from="00:00", forbidden_to="23:59:59.999999")
    opened, closed, _ = run(RuleEngine(cfg), 60,
                            lambda t: [operator(in_door=True, phone_use=t % 7 < 4, phone_conf=0.8)])
    assert [e.type for e in opened] == ["door_entry", "phone_use"] and closed == []
    assert opened[1].alert_s == 10


def test_short_glimpses_of_a_phone_do_not_add_up(cfg):
    opened, _, _ = run(RuleEngine(cfg), 60, lambda t: [operator(phone_use=t % 12 < 4, phone_conf=0.8)])
    assert opened == []                         # hidden for 8 s: starts again
    opened, _, _ = run(RuleEngine(cfg), 60, lambda t: [operator(phone_use=t % 5 < 1, phone_conf=0.8)])
    assert opened == []                         # never hidden for long, but visible too rarely


def test_two_people_on_phones_are_two_events(cfg):
    second = Person(track_id=2, confidence=0.9, in_workstation=True, phone_use=True, phone_conf=0.8)
    opened, _, _ = run(RuleEngine(cfg), 20, lambda t: [operator(phone_use=True, phone_conf=0.8), second])
    assert sorted(e.track_id for e in opened) == [1, 2]


def test_stream_dropout_does_not_count_as_absence(cfg):
    engine = RuleEngine(cfg)
    run(engine, 5, lambda t: [])
    opened, _, _ = run(engine, 10, lambda t: [], start=60)
    assert opened == []


def test_fatigue_escalates_after_60s(cfg):
    opened, _, changed = run(RuleEngine(cfg), 80, lambda t: [operator(fatigue=80)])
    assert len(opened) == 1 and changed == [opened[0]] and opened[0].level == "L3"


def test_sitting_still_is_not_a_fall(cfg):
    opened, _, _ = run(RuleEngine(cfg), 30, lambda t: [operator(still=True)])
    assert opened == []
    opened, _, _ = run(RuleEngine(cfg), 30, lambda t: [operator(still=True, down=True)])
    assert [e.type for e in opened] == ["fall"]


def face(**kw):
    return FaceSignals(**{"ear": 0.3, "blink": 0.1, "jaw_open": 0.05, "pitch": 0.0, **kw})


def test_closed_eyes_raise_score_and_talking_does_not(cfg):
    sleepy, talker = FatigueState(cfg["fatigue"]), FatigueState(cfg["fatigue"])
    for i in range(300):
        t = i / 10
        sleepy.update(t, face(ear=0.1, blink=0.7))
        talker.update(t, face(jaw_open=0.8 if i % 10 < 5 else 0.0))
    assert sleepy.score >= 60
    assert talker.score < 10


def fatigue_after(cfg, seconds, frame, **kw):
    state = FatigueState(cfg["fatigue"])
    for i in range(int(seconds * 10)):
        state.update(i / 10, frame(i / 10), **kw)
    return state.score


def test_awake_people_with_narrow_or_lowered_eyes_score_low(cfg):
    assert fatigue_after(cfg, 30, lambda t: face(ear=0.17, blink=0.3)) == 0                  # laughing
    assert fatigue_after(cfg, 30, lambda t: face(ear=0.08, blink=0.6), on_phone=True) == 0   # reading a phone


def test_rarely_visible_face_gives_no_eye_score(cfg):
    assert fatigue_after(cfg, 30, lambda t: face(ear=0.1, blink=0.7) if t % 5 < 0.5 else None) == 0


def test_yawns_raise_score_and_a_lost_face_does_not(cfg):
    assert fatigue_after(cfg, 24, lambda t: face(jaw_open=0.8 if t % 8 > 6 else 0.0)) >= 20
    assert fatigue_after(cfg, 20, lambda t: face(jaw_open=0.8) if t < 1 else None) == 0


def skeleton(points: dict):
    k = np.zeros((17, 3))
    for i, (x, y) in points.items():
        k[i] = (x, y, 1.0)
    return k


def test_posture_and_phone_position():
    upright = skeleton({geo.NOSE: (100, 50), geo.L_SHO: (130, 100), geo.R_SHO: (70, 100),
                        geo.L_HIP: (120, 220), geo.R_HIP: (80, 220), geo.R_WRI: (60, 190)})
    box = (40, 20, 160, 300)
    assert not geo.is_down(box, upright, 55)
    slumped = skeleton({geo.NOSE: (150, 120), geo.L_SHO: (130, 100), geo.R_SHO: (70, 100)})
    assert geo.is_down(box, slumped, 55)
    assert geo.phone_in_use((55, 180, 75, 200), box, upright)          # in the hand
    assert not geo.phone_in_use((135, 270, 155, 290), box, upright)    # lying on the desk


def test_large_phone_close_to_the_camera_is_in_use():
    hands = skeleton({geo.R_WRI: (860, 390)})           # numbers from test clip t06
    assert geo.phone_in_use((274, 236, 717, 424), (309, 0, 1280, 705), hands)
    assert not geo.phone_in_use((320, 600, 420, 700), (309, 0, 1280, 705), hands)


REACHING = {geo.L_SHO: (400, 200), geo.R_SHO: (500, 200), geo.R_WRI: (290, 300), geo.NOSE: (450, 120)}


def test_phone_away_from_the_body_must_be_in_the_hand_and_small():
    box, kp = np.array([300, 80, 600, 600]), skeleton(REACHING)
    assert geo.phone_in_use((230, 220, 275, 300), box, kp)              # on a selfie stick
    assert not geo.phone_in_use((100, 220, 145, 300), box, kp)          # out of reach
    assert not geo.phone_in_use((0, 0, 285, 400), box, kp)              # a monitor next to the hand
    face_only = skeleton({k: v for k, v in REACHING.items() if k != geo.R_WRI})
    assert not geo.phone_in_use((230, 90, 295, 150), np.array([300, 80, 600, 600]), face_only)


def phone_checks(close, wide, n, others=()):
    """Run n phone checks with fake detectors. Returns the detector used each time and what was kept."""
    from app.pipeline import Pipeline

    pipe, used, kept = Pipeline.__new__(Pipeline), [], []

    def fake(name, boxes):
        return lambda frame, box: used.append(name) or np.array(boxes, float).reshape(-1, 5)

    pipe.phone, pipe.phone_reach = fake("close", close), fake("wide", wide) if wide is not None else None
    pipe.phones, pipe.phone_misses, pipe.hand_phones, pipe.phone_hand = {}, {}, {}, None
    for _ in range(n):
        pipe._check_phone(None, 1, np.array([300, 80, 600, 600]), skeleton(REACHING), list(others))
        kept.append(len(pipe.phones[1]))
    return used, kept


def test_wide_phone_search_only_runs_when_the_close_one_finds_nothing():
    in_hand, on_stick, at_body = (310, 280, 340, 330, 0.8), (230, 220, 275, 300, 0.7), (420, 130, 450, 180, 0.9)
    assert phone_checks([in_hand], [on_stick], 5)[0] == ["close"] * 5
    assert phone_checks([], [on_stick], 5) == (["close", "close", "wide", "wide", "wide"], [0, 0, 1, 1, 1])
    assert phone_checks([], [at_body], 4) == (["close", "close", "wide", "close"], [0, 0, 0, 0])
    assert phone_checks([], None, 4)[0] == ["close"] * 4                # model file missing or switched off
    neighbour = np.array([100, 80, 290, 600])
    assert phone_checks([], [on_stick], 3, [neighbour])[1] == [0, 0, 0]   # the phone is somebody else's


def test_only_hands_above_the_hips_are_searched():
    box = (300, 80, 600, 600)
    points = {geo.L_HIP: (420, 380), geo.R_HIP: (480, 380), geo.R_WRI: (290, 300), geo.L_WRI: (430, 420)}
    assert [w for w, _ in geo.raised_hands(box, skeleton(points))] == [geo.R_WRI]
    points[geo.R_ELB] = (390, 300)                                      # the hand lies past the wrist
    assert geo.raised_hands(box, skeleton(points))[0][1][0] == 255


def test_phone_found_in_a_hand_moves_with_it_and_ends_when_the_hand_drops():
    from app.pipeline import Pipeline

    pipe, box, areas = Pipeline.__new__(Pipeline), np.array([300, 80, 600, 600]), []
    empty = lambda *_: np.zeros((0, 5))
    result = [np.array([[200, 210, 380, 390, 0.4]])]
    pipe.phones, pipe.phone_misses, pipe.hand_phones, pipe.phone_reach, pipe.phone = {}, {}, {}, None, empty
    pipe.phone_hand = type("Hand", (), {"search": lambda self, frame, area: areas.append(area) or result[0]})()
    pipe.cfg, frame = {"models": {"phone_hand_min_height": 0.4}}, np.zeros((1080, 1920, 3), np.uint8)
    pipe._check_phone(frame, 1, box, skeleton(REACHING), [])
    assert len(areas) == 1 and pipe._phones_in_use(1, box, skeleton(REACHING))[0][4] == 0.4
    moved = pipe._phones_in_use(1, box, skeleton({**REACHING, geo.R_WRI: (350, 250)}))[0]
    assert ((moved[0] + moved[2]) / 2, (moved[1] + moved[3]) / 2) == (350, 250)
    assert pipe._phones_in_use(1, box, skeleton({**REACHING, geo.R_WRI: (350, 500)})) == []
    result[0] = np.zeros((0, 5))
    pipe._check_phone(frame, 1, box, skeleton(REACHING), [])            # gone; the hand is searched only once
    assert len(areas) == 2 and pipe._phones_in_use(1, box, skeleton(REACHING)) == []


def test_hands_of_people_far_away_are_not_searched():
    from app.pipeline import Pipeline

    pipe, box = Pipeline.__new__(Pipeline), np.array([300, 80, 600, 600])
    pipe.cfg, pipe.hand_phones, pipe.phones = {"models": {"phone_hand_min_height": 0.4}}, {}, {}
    pipe.phone_hand = type("Hand", (), {"search": lambda *_: np.array([[200, 210, 380, 390, 0.9]])})()
    assert pipe._check_hands(np.zeros((1080, 1920, 3), np.uint8), 1, box, skeleton(REACHING))
    assert not pipe._check_hands(np.zeros((2160, 3840, 3), np.uint8), 1, box, skeleton(REACHING))


def test_phone_must_be_seen_in_half_of_the_real_checks(cfg):
    for checks, expected in (((5, 10), 1), ((4, 10), 0), ((3, 4), 0), ((4, 5), 1), (None, 1)):
        opened, _, _ = run(RuleEngine(cfg), 20, lambda t: [operator(phone_use=True, phone_conf=0.5, phone_checks=checks)])
        assert len(opened) == expected, checks


def test_close_up_is_not_a_fall():
    close_up = skeleton({geo.NOSE: (600, 200), geo.L_SHO: (900, 600), geo.R_SHO: (300, 600)})
    assert not geo.is_down((100, 0, 1200, 720), close_up, 55)
    assert not geo.is_down((100, 0, 1200, 640), skeleton({}), 55)      # head cut off by the picture
    assert geo.is_down((300, 500, 800, 700), skeleton({}), 55)         # flat on the floor, joints hidden


def test_door_alert_only_in_forbidden_hours(cfg):
    from datetime import datetime
    cfg["rules"]["door_entry"].update(trigger="person", enabled=True, forbidden_from="20:00", forbidden_to="06:00")
    for hour, expected in ((23, ["door_entry"]), (5, ["door_entry"]), (12, [])):
        engine, opened = RuleEngine(cfg), []
        for i in range(10):
            opened += engine.update(i / 5, [operator(in_door=True)], datetime(2025, 1, 1, hour)).opened
        assert [e.type for e in opened] == expected


def test_door_opening_is_seen_and_people_in_front_are_not():
    from app.vision.door import DoorWatcher
    rng = np.random.default_rng(0)
    closed = np.kron(rng.integers(60, 200, (10, 8, 3)), np.ones((40, 40, 1))).astype(np.uint8)
    opened, zone = closed.copy(), [(40, 40), (280, 40), (280, 360), (40, 360)]
    opened[40:360, 40:280] = np.kron(rng.integers(20, 250, (8, 6, 3)), np.ones((40, 40, 1))).astype(np.uint8)
    door, t = DoorWatcher(), 0.0

    def watch(frame, boxes=(), n=10):
        nonlocal t
        out = []
        for _ in range(n):
            t += 0.25
            out.append(door.update(t, frame, zone, list(boxes)))
        return out

    assert watch(closed)[0] is None and door.open is False
    person, box = closed.copy(), (100, 120, 200, 390)
    person[120:390, 100:200] = 10
    assert not any(watch(person, [box])) and not any(watch(person, [], 3))      # also if the person is missed briefly
    assert not any(watch(cv2.convertScaleAbs(closed, beta=25)))                 # the light gets brighter
    behind = opened.copy()
    behind[120:390, 100:200] = 10
    assert all(watch(behind, [box])) and all(watch(opened)) and not any(watch(closed))
    assert watch(opened, n=2450)[-1] is False                                   # unchanged for 10 minutes: the new normal


def test_zone_uses_feet_when_visible():
    zone = [(0, 0), (200, 0), (200, 200), (0, 200)]
    seated = {geo.L_SHO: (130, 100), geo.R_SHO: (70, 100)}
    box = (40, 20, 160, 300)
    assert geo.point_in_polygon(geo.anchor(box, skeleton(seated)), zone)
    standing_in_front = {**seated, geo.L_ANK: (110, 290), geo.R_ANK: (90, 290)}
    assert not geo.point_in_polygon(geo.anchor(box, skeleton(standing_in_front)), zone)


def test_camera_config_overrides_default():
    cfg = load_config("sample_room")
    assert cfg["camera"] == "sample_room" and cfg["zones"]["workstation"] != load_config()["zones"]["workstation"]
    assert cfg["rules"]["phone_use"]["duration_s"] == 10


def test_clip_covers_5s_before_and_after_at_real_speed(tmp_path):
    import cv2

    from app.evidence import EvidenceRecorder
    rec = EvidenceRecorder({"pre_s": 5, "post_s": 5, "width": 320}, tmp_path, fps=12)
    for i in range(160):                    # 8 fps reached, although 12 was the target
        rec.add(i / 8, np.zeros((180, 320, 3), np.uint8))
        if i == 80:
            rec.start("event", i / 8)
    rec.flush()
    clip = cv2.VideoCapture(str(tmp_path / "event.mp4"))
    seconds = clip.get(cv2.CAP_PROP_FRAME_COUNT) / clip.get(cv2.CAP_PROP_FPS)
    clip.release()
    assert abs(seconds - 10) < 0.3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["event.jpg", "event.mp4"]


def test_clip_is_saved_when_the_camera_drops_out(tmp_path):
    import numpy as np

    from app.evidence import EvidenceRecorder
    rec = EvidenceRecorder({"pre_s": 5, "post_s": 5, "width": 320}, tmp_path, fps=12)
    for i in range(24):
        rec.add(i / 12, np.zeros((180, 320, 3), np.uint8))
    rec.start("event", 2.0)
    rec.finish_pending()
    rec.encoder.shutdown(wait=True)
    assert (tmp_path / "event.mp4").stat().st_size > 0
    assert not rec.pending


def test_blur_hides_only_the_face_area():
    from app.pipeline import blur_faces
    frame = np.random.default_rng(0).integers(0, 255, (200, 200, 3), np.uint8)
    out = blur_faces(frame.copy(), [(50, 50, 110, 110)])
    assert np.abs(np.diff(out[50:110, 50:110].astype(int), axis=1)).max() < 20
    assert (out[120:] == frame[120:]).all()


def test_progress_counts_up_to_the_alert(cfg):
    from app.rules import RuleEngine
    rules = RuleEngine(cfg)
    for i in range(6):
        rules.update(float(i), [])
    assert rules.progress(5.0)["no_operator"] == {"seconds": 5.0, "limit": 20, "alert": False}
    for i in range(6, 22):
        rules.update(float(i), [])
    assert rules.progress(21.0)["no_operator"]["alert"]


def test_empty_workstation_alert_only_when_nobody_is_there(cfg):
    one = Person(1, 0.9, in_workstation=True)
    elsewhere = Person(2, 0.9, in_workstation=False)
    assert run(RuleEngine(cfg), 60, lambda t: [one])[0] == []
    assert run(RuleEngine(cfg), 60, lambda t: [one, elsewhere])[0] == []
    assert [e.type for e in run(RuleEngine(cfg), 60, lambda t: [])[0]] == ["no_operator"]
    cfg["rules"]["no_operator"]["enabled"] = False
    assert run(RuleEngine(cfg), 60, lambda t: [])[0] == []


def test_door_drawn_on_the_webcam_is_restricted_at_once(cfg):
    import copy

    from app.config import apply_settings
    from app.rules import Person, RuleEngine
    base, rules = copy.deepcopy(cfg), RuleEngine(cfg)
    area = [[0, 0], [0.3, 0], [0.3, 1], [0, 1]]
    apply_settings(cfg, base, {"door": area})
    assert cfg["zones"]["door"] == area and rules.door_restricted()
    person = Person(1, 0.9, in_workstation=True, in_door=True)
    assert not any(rules.update(i / 10, [person], door_open=False).opened for i in range(10))     # only standing there
    opened = [e for i in range(10, 40) for e in rules.update(i / 10, [person], door_open=True).opened]
    assert [(e.type, e.track_id) for e in opened] == [("door_entry", None)]                       # one per opening
    apply_settings(cfg, base, {"empty_alert": False})           # empty-workstation alerts switched off
    assert run(RuleEngine(cfg), 60, lambda t: [])[0] == []
    apply_settings(cfg, base, {})
    assert cfg["rules"]["no_operator"]["enabled"]
    assert cfg["zones"] == base["zones"] and not rules.door_restricted()


def test_photo_is_long_enough_for_every_rule(cfg, tmp_path):
    import cv2
    import numpy as np

    from app.worker import photo_frames
    cv2.imwrite(str(tmp_path / "p.png"), np.zeros((1500, 2000, 3), np.uint8))
    frames = list(photo_frames(str(tmp_path / "p.png")))
    longest = max(r["duration_s"] for r in cfg["rules"].values())
    assert frames[-1][0] >= longest + cfg["evidence"]["post_s"]
    assert max(frames[0][1].shape) == 1280


def test_webcam_reader_ends_when_the_page_is_closed(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from app import worker
    path = tmp_path / "cam.jpg"
    monkeypatch.setattr(worker, "webcam_file", lambda _id: path)
    path.write_bytes(cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes())
    items = list(worker.webcam_frames(1, first_wait=1, gone=0.3))
    assert [i for i in items if i][0][1].shape == (48, 64, 3)


def test_event_matching():
    tp, fp, fn, delays = match([(10, 30), (100, 120)], [(11, 29, 21), (60, 70, 65)])
    assert (tp, fp, fn, delays) == (1, 1, 1, [11])


def test_unacknowledged_alert_escalates_after_two_minutes(tmp_path, monkeypatch):
    import time

    from app import db, worker
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'e.db').as_posix()}")
    monkeypatch.setattr(db, "_engine", None)
    monkeypatch.setattr(db, "_Session", None)

    def add(s, kind, age, status="open", level="L3"):
        row = db.EventRow(type=kind, level=level, camera="c", source_id=1, confidence=1, start_time=0, end_time=5,
                          status=status, created_at=time.time() - age)
        s.add(row)
        return row

    with db.session() as s:
        s.add(db.Source(id=1, name="c", url="", kind="file", status="done"))
        rows = [add(s, "no_operator", 121), add(s, "no_operator", 100), add(s, "no_operator", 500, "acknowledged"),
                add(s, "phone_use", 500, level="L1")]
        s.commit()
        ids = [r.id for r in rows]
    worker.escalate_unacknowledged()
    with db.session() as s:
        assert [s.get(db.EventRow, i).level for i in ids] == ["L4", "L3", "L3", "L1"]
    db._engine.dispose()


def test_api_requires_sign_in(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 't.db').as_posix()}")
    monkeypatch.setenv("ADMIN_EMAIL", "admin@example.com")
    monkeypatch.setenv("ADMIN_PASSWORD", "test-password")
    from fastapi.testclient import TestClient

    from app.api import app

    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/events").status_code == 401
        bad = client.post("/api/auth/login", json={"email": "admin@example.com", "password": "x"})
        assert bad.status_code == 401
        client.post("/api/auth/login", json={"email": "admin@example.com", "password": "test-password"})
        assert client.get("/api/events").json() == []
        assert client.get("/api/rules").json()["default"]["no_operator"]["escalate_to"] == "L4"
        assert client.post("/api/cameras", json={"name": "a", "url": "file:///etc/passwd"}).status_code == 422
        cam = client.post("/api/webcam", json={}).json()
        assert client.post(f"/api/sources/{cam['id']}/frame", content=b"not a picture").status_code == 422
        area = [[0.1, 0.1], [0.3, 0.1], [0.3, 0.9]]
        url = f"/api/sources/{cam['id']}/settings"
        assert client.put(url, json={"door": area, "empty_alert": False}).status_code == 200
        assert client.put(url, json={"door": [[0, 0], [2, 0], [2, 2]]}).status_code == 422
        rtsp = {"name": "a", "url": "rtsp://cam/1"}
        first = client.post("/api/cameras", json=rtsp).json()["id"]
        assert client.get(f"/api/sources/{first}/settings").json()["door"] is None
        assert client.put(f"/api/sources/{first}/settings", json={"door": area}).status_code == 200
        again = client.post("/api/cameras", json=rtsp).json()["id"]            # same camera: door is remembered
        assert client.get(f"/api/sources/{again}/settings").json()["door"] == area
        other = client.post("/api/cameras", json={**rtsp, "url": "rtsp://cam/2"}).json()["id"]
        assert client.get(f"/api/sources/{other}/settings").json()["door"] is None
        assert client.post("/api/sources/999/frame", content=b"\xff\xd8").status_code == 404
        assert client.post("/api/videos", files={"file": ("a.txt", b"x")}).status_code == 422
