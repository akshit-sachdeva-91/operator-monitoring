"""Frame -> observations -> events. Shared by the live worker and the evaluation script."""
import time
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np

from .config import resolve
from .rules import Person, RuleEngine
from .vision import geometry as geo
from .vision.door import DoorWatcher
from .vision.fatigue import FatigueState
from .vision.models import FaceAnalyzer, PhoneDetector, PoseDetector, Tracker

LOST_SEARCH_S = 5.0     # how long to look for a person who vanished mid-picture
REACH_MARGINS = (0.5, 0.3)      # area searched for a phone on an outstretched arm or a selfie stick
REACH_TURN = 2                  # search it after this many checks in a row without a phone in use
HAND_AREA = 0.35                # side of the square searched around a raised hand, as a share of the person's height
HAND_BOX = 0.15                 # side of the box drawn around a hand with a phone
PHONE_GAP_S = 0.5               # check for phones at least this often when few frames per second are analysed

COLORS = {"ok": (80, 200, 80), "warn": (0, 165, 255), "bad": (40, 40, 230)}


class Timings:
    def __init__(self):
        self.total = defaultdict(float)
        self.count = defaultdict(int)

    def add(self, stage, seconds):
        self.total[stage] += seconds
        self.count[stage] += 1

    def report(self) -> dict:
        """Mean milliseconds per analysed frame for each stage."""
        n = max(self.count["detect"], 1)
        return {s: round(1000 * v / n, 2) for s, v in self.total.items()}


class Pipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        fps = cfg["processing"]["target_fps"]
        self.pose = PoseDetector(cfg["models"])
        self.backup_pose = PoseDetector(cfg["models"], "pose_backup", "pose_backup_conf")
        self.phone = PhoneDetector(cfg["models"])
        self.phone_reach = None
        reach = cfg["models"].get("phone_reach")
        if reach and resolve(reach).exists():
            self.phone_reach = PhoneDetector(cfg["models"], "phone_reach", REACH_MARGINS)
        elif reach:
            print(f"{reach} not found: phones held away from the body will not be detected", flush=True)
        self.phone_hand = None
        hand = cfg["models"].get("phone_hand")
        if hand and resolve(hand).exists():
            shared = self.phone_reach.model if self.phone_reach and hand == reach else None
            self.phone_hand = PhoneDetector(cfg["models"], "phone_hand", model=shared)
        elif hand:
            print(f"{hand} not found: small phones in the hand will often be missed", flush=True)
        self.face = FaceAnalyzer(cfg["models"])
        self.tracker = Tracker(fps, cfg["models"]["new_person_conf"])
        self.rules = RuleEngine(cfg)
        self.door = DoorWatcher()
        self.door_open = None                       # True, False, or None: not known or not watched
        self.timings = Timings()
        self.fatigue: dict[int, FatigueState] = {}
        self.history: dict[int, list] = defaultdict(list)   # track -> [(t, keypoints/box points)]
        self.last_seen: dict[int, float] = {}
        self.first_seen: dict[int, float] = {}
        self.last_box: dict[int, np.ndarray] = {}
        self.lost: dict[int, tuple] = {}            # track -> (time found, box+conf, keypoints) by the backup model
        self.head_boxes: list = []
        self.phones: dict[int, np.ndarray] = {}      # track -> last phone detections
        self.hand_phones: dict[int, tuple] = {}      # track -> (wrist index, confidence) of a phone found in a hand
        self.phone_seen: dict[int, int] = {}         # track -> frame number of its last phone check
        self.phone_log: dict[int, list] = defaultdict(list)     # track -> [(time, phone in use)] of recent checks
        self.slow_turn = 0.0                         # time of the last phone check or backup search
        self.phone_misses: dict[int, int] = {}       # track -> checks in a row without a phone in use
        self.n = 0

    def _polygon(self, name, w, h):
        return [(x * w, y * h) for x, y in self.cfg["zones"].get(name) or []]

    def _still(self, tid, t, box, kpts) -> bool:
        """True if visible body points barely moved over the last 2 seconds."""
        pts = np.where(kpts[:, 2:3] >= geo.KP_CONF, kpts[:, :2], np.nan)
        hist = self.history[tid]
        hist.append((t, pts))
        while hist and t - hist[0][0] > 2.0:
            hist.pop(0)
        if t - hist[0][0] < 1.0:
            return False
        moved = np.linalg.norm(pts - hist[0][1], axis=1)
        moved = moved[~np.isnan(moved)]
        size = max(box[2] - box[0], box[3] - box[1])
        return bool(len(moved) == 0 or np.median(moved) / size < self.cfg["rules"]["fall"]["motion_thresh"])

    def _private_area(self, box, kp, w, h):
        """Area to blur: the head, or the whole person if lying down (the head is then often misplaced)."""
        if geo.is_down(box, kp, self.cfg["rules"]["fall"]["torso_angle_deg"]):
            return max(int(box[0]), 0), max(int(box[1]), 0), min(int(box[2]), w), min(int(box[3]), h)
        return geo.head_box(box, kp, w, h)

    def _vanished(self, t, tracked: set, w: int) -> list:
        """People who disappeared recently without walking out at the side of the picture."""
        out = []
        for tid, seen in self.last_seen.items():
            x1, _, x2, _ = self.last_box[tid]
            if tid not in tracked and t - seen < LOST_SEARCH_S and seen - self.first_seen[tid] >= 1.0 \
                    and x1 > 0.02 * w and x2 < 0.98 * w:
                out.append(tid)
        return out

    def _find_lost(self, frame, t, vanished: list, visible_boxes: list) -> None:
        """The small model often misses a person lying on the floor; a larger one usually does not."""
        boxes, kpts = self.backup_pose(frame)
        free = [i for i in range(len(boxes)) if all(geo.iou(boxes[i], b) < 0.3 for b in visible_boxes)]
        for tid in vanished:
            x1, y1, x2, y2 = self.last_box[tid]
            cx, cy, reach = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
            near = [(np.hypot((boxes[i, 0] + boxes[i, 2]) / 2 - cx, (boxes[i, 1] + boxes[i, 3]) / 2 - cy), i)
                    for i in free]
            if near and min(near)[0] < reach:
                i = min(near)[1]
                free.remove(i)
                self.lost[tid] = (t, boxes[i, :5], kpts[i])

    def _check_phone(self, frame, tid: int, box, kpts, other_boxes: list) -> None:
        """Look for a phone at one person. Whichever search found the phone is used again next time.

        Normally that is the close search. After two misses the wide search gets one turn; it keeps only
        phones outside the person's own box, because close to the body it also takes cups for phones.
        Whenever this finds no phone in use, the raised hands are searched, enlarged.
        """
        hands_first = tid in self.hand_phones
        if hands_first and self._check_hands(frame, tid, box, kpts):
            return
        misses = self.phone_misses.get(tid, 0)
        wide = self.phone_reach is not None and misses >= REACH_TURN
        found = (self.phone_reach if wide else self.phone)(frame, box)
        if wide:
            found = np.array([p for p in found if not any(
                b[0] <= (p[0] + p[2]) / 2 <= b[2] and b[1] <= (p[1] + p[3]) / 2 <= b[3]
                for b in [box, *other_boxes])]).reshape(-1, 5)
        self.phones[tid] = found
        if any(geo.phone_in_use(p[:4], box, kpts) for p in found):
            self.phone_misses[tid] = REACH_TURN if wide else 0
        else:
            self.phone_misses[tid] = 0 if wide else misses + 1
            if not hands_first:
                self._check_hands(frame, tid, box, kpts)

    def _check_hands(self, frame, tid: int, box, kpts) -> bool:
        """Look for a phone in each raised hand. A phone some 25 pixels wide is lost in a picture of the whole person."""
        self.hand_phones.pop(tid, None)
        if self.phone_hand is None:
            return False
        if box[3] - box[1] < self.cfg["models"].get("phone_hand_min_height", 0) * frame.shape[0]:
            return False                            # too far away to tell a phone from anything else in the hand
        side = HAND_AREA * (box[3] - box[1])
        found = [(float(max(p[4] for p in phones)), wrist) for wrist, hand in geo.raised_hands(box, kpts)
                 if len(phones := self.phone_hand.search(frame, geo.square(hand, side)))]
        if found:
            conf, wrist = max(found)
            self.hand_phones[tid] = (wrist, conf)
            self.phones[tid] = np.zeros((0, 5))
        return bool(found)

    def _phones_in_use(self, tid: int, box, kpts) -> list:
        """Phones this person uses now. A phone found in a hand moves with the hand until the next check."""
        used = [p for p in self.phones.get(tid, ()) if geo.phone_in_use(p[:4], box, kpts)]
        wrist, conf = self.hand_phones.get(tid, (None, 0))
        for w, hand in geo.raised_hands(box, kpts):
            if w == wrist:
                used.append(np.append(geo.square(hand, HAND_BOX * (box[3] - box[1])), conf))
        return used

    def process(self, frame: np.ndarray, t: float, wall: datetime | None = None):
        """Analyse one frame. Returns (people, rule update, drawable overlay data)."""
        h, w = frame.shape[:2]
        clock = time.perf_counter
        self.n += 1

        a = clock()
        boxes, kpts = self.pose(frame)
        self.timings.add("detect", clock() - a)

        a = clock()
        tracks = self.tracker(boxes)
        self.timings.add("track", clock() - a)

        # Every few frames one slow model runs and its result is reused in between: the backup pose
        # model if someone vanished, otherwise the phone detector on one person, in turn.
        a = clock()
        vanished = self._vanished(t, {tid for tid, _ in tracks}, w)
        if self.n % self.cfg["processing"]["phone_every"] == 0 or t - self.slow_turn >= PHONE_GAP_S:
            self.slow_turn = t
            if vanished:
                self._find_lost(frame, t, vanished, [boxes[i, :4] for _, i in tracks])
            elif tracks:
                # The longest wait goes first; people far away, whose phone is hardly visible, wait longer.
                tid, i = max(tracks, key=lambda tr: (self.n - self.phone_seen.get(tr[0], -1))
                             * (boxes[tr[1], 3] - boxes[tr[1], 1]))
                self._check_phone(frame, tid, boxes[i, :4], kpts[i], [boxes[j, :4] for _, j in tracks if j != i])
                self.phone_seen[tid] = self.n
                self.phone_log[tid].append((t, bool(self._phones_in_use(tid, boxes[i, :4], kpts[i]))))
        self.timings.add("phone/backup", clock() - a)

        found = [(tid, boxes[i, :5], kpts[i]) for tid, i in tracks]
        for tid in vanished:
            if tid in self.lost and t - self.lost[tid][0] < 1.0 \
                    and all(geo.iou(self.lost[tid][1], b) < 0.3 for _, b, _ in found):
                found.append((tid, *self.lost[tid][1:]))

        work, door = self._polygon("workstation", w, h), self._polygon("door", w, h)
        run_face = self.n % self.cfg["processing"]["face_every"] == 0
        # Blur everyone detected, including people who do not have a track id yet.
        heads = [self._private_area(b, k, w, h) for b, k in [*zip(boxes, kpts), *((b, k) for _, b, k in found)]]
        people, drawn, phones, face_time = [], [], [], 0.0
        for tid, box5, kp in found:
            box = box5[:4]
            anchor = geo.anchor(box, kp)
            hb = geo.head_box(box, kp, w, h)
            state = self.fatigue.setdefault(tid, FatigueState(self.cfg["fatigue"]))
            down = bool(geo.is_down(box, kp, self.cfg["rules"]["fall"]["torso_angle_deg"]))
            used = self._phones_in_use(tid, box, kp)
            phones += used
            checks = [(s, seen) for s, seen in self.phone_log[tid] if t - s <= self.cfg["rules"]["phone_use"]["duration_s"]]
            self.phone_log[tid] = checks
            if run_face:
                a = clock()
                signals = self.face(frame[hb[1]:hb[3], hb[0]:hb[2]]) if hb else None
                face_time += clock() - a
                state.update(t, signals, on_phone=bool(used))
            self.last_seen[tid] = t
            self.first_seen.setdefault(tid, t)
            self.last_box[tid] = box.copy()
            people.append(Person(
                track_id=tid,
                confidence=float(box5[4]),
                in_workstation=bool(not work or geo.point_in_polygon(anchor, work)),
                in_door=bool(door and geo.point_in_polygon(anchor, door)),
                phone_use=bool(used),
                phone_conf=float(max((p[4] for p in used), default=0.0)),
                phone_checks=(sum(seen for _, seen in checks), len(checks)),
                fatigue=float(state.score),
                down=down,
                still=self._still(tid, t, box, kp)))
            drawn.append((box.copy(), people[-1]))
        self.timings.add("face", face_time)
        # Keep face regions from recent frames so a single missed detection does not unblur a face.
        self.head_boxes = [(s, b) for s, b in self.head_boxes if t - s < 1.0] + [(t, b) for b in heads if b]
        for tid in [k for k, seen in self.last_seen.items() if t - seen > 30]:
            for d in (self.last_seen, self.fatigue, self.history, self.phones, self.hand_phones, self.phone_seen, self.phone_log,
                      self.phone_misses, self.first_seen, self.last_box, self.lost):
                d.pop(tid, None)

        a = clock()
        self.door_open = None
        if door and self.rules.door_must_open() and self.rules.door_restricted(wall):
            self.door_open = self.door.update(t, frame, door, [*boxes[:, :4], *(b[:4] for _, b, _ in found)])
        self.timings.add("door", clock() - a)

        a = clock()
        update = self.rules.update(t, people, wall, self.door_open)
        self.timings.add("rules", clock() - a)
        overlay = {"people": drawn, "phones": phones, "heads": [b for _, b in self.head_boxes]}
        return people, update, overlay


def blur_faces(frame, heads):
    for x1, y1, x2, y2 in heads:
        roi = frame[y1:y2, x1:x2]
        if roi.size:
            # Shrink to 6x6 and back: removes the detail for good, and far faster than a large Gaussian.
            tiny = cv2.resize(roi, (6, 6), interpolation=cv2.INTER_AREA)
            frame[y1:y2, x1:x2] = cv2.resize(tiny, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    return frame


def draw(frame, cfg, overlay):
    h, w = frame.shape[:2]
    for name, color in (("workstation", (255, 200, 0)), ("door", (200, 0, 200))):
        poly = cfg["zones"].get(name)
        if poly:
            pts = np.array([(int(x * w), int(y * h)) for x, y in poly])
            cv2.polylines(frame, [pts], True, color, 2)
    for p in overlay["phones"]:
        cv2.rectangle(frame, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (0, 255, 255), 2)
    for box, p in overlay["people"]:
        state = "bad" if p.down else "warn" if p.phone_use or p.fatigue >= cfg["rules"]["fatigue"]["threshold"] else "ok"
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[state], 2)
        label = f"#{p.track_id} fatigue {p.fatigue:.0f}" + (" PHONE" if p.phone_use else "") + (" DOWN" if p.down else "")
        cv2.putText(frame, label, (x1, max(y1 - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[state], 2)
    return frame
