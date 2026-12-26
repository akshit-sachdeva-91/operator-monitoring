"""Fatigue score (0-100) per person from eye closure, yawning and head nodding."""
from collections import deque
from dataclasses import dataclass


@dataclass
class FaceSignals:
    ear: float          # eye aspect ratio
    blink: float        # MediaPipe eyeBlink blendshape, 0..1
    jaw_open: float     # MediaPipe jawOpen blendshape, 0..1
    pitch: float        # head pitch in degrees, positive = chin down


class FatigueState:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.samples: deque = deque()      # (t, eyes_closed, or None if not measurable)
        self.yawns: deque = deque()        # end times of completed yawns
        self.nods: deque = deque()
        self.jaw_since = None
        self.face_t = None                 # last time a face was measured
        self.phone_until = -1.0
        self.nod_since = None
        self.baseline_pitch = None
        self.score = 0.0

    def update(self, t: float, face: FaceSignals | None, on_phone: bool = False) -> float:
        c = self.cfg
        window = c["window_s"]
        if on_phone:
            # Eyelids lowered towards a phone look closed, but the person is awake.
            self.phone_until = t + 3.0
        if self.face_t is not None and t - self.face_t > 1.0:
            self.jaw_since = self.nod_since = None      # face lost: do not time what we cannot see
        closed = None
        if face is not None:
            self.face_t = t
            if t >= self.phone_until:
                # Both must agree: either one alone also fires on laughing or naturally narrow eyes.
                closed = face.ear < c["ear_closed"] and face.blink > c["blink_closed"]

            if face.jaw_open > c["yawn_jaw_open"]:
                self.jaw_since = t if self.jaw_since is None else self.jaw_since
            else:
                if self.jaw_since is not None and t - self.jaw_since >= c["yawn_min_s"]:
                    self.yawns.append(t)
                self.jaw_since = None

            if self.baseline_pitch is None:
                self.baseline_pitch = face.pitch
            dropped = face.pitch - self.baseline_pitch > c["nod_drop_deg"]
            if dropped:
                self.nod_since = t if self.nod_since is None else self.nod_since
            else:
                # A nod is a short drop and recovery; a long one is reading.
                if self.nod_since is not None and 0.3 <= t - self.nod_since <= 3.0:
                    self.nods.append(t)
                self.nod_since = None
                # slow adaptation to the person's normal posture
                self.baseline_pitch += 0.02 * (face.pitch - self.baseline_pitch)

        self.samples.append((t, closed))
        while self.samples and t - self.samples[0][0] > window:
            self.samples.popleft()
        for q in (self.yawns, self.nods):
            while q and t - q[0] > 60:
                q.popleft()

        # Trust PERCLOS only with enough time observed and the eyes measurable for enough of it.
        perclos = 0.0
        measured = [x for _, x in self.samples if x is not None]
        if t - self.samples[0][0] >= c["min_data_s"] and len(measured) >= c["min_visible"] * len(self.samples):
            perclos = sum(measured) / len(measured)
        yawning = self.jaw_since is not None and t - self.jaw_since >= c["yawn_min_s"]
        w = c["weights"]
        eyes = w["eyes"] * min(perclos / c["perclos_full"], 1.0)
        yawn = w["yawn"] * min((len(self.yawns) + yawning) / 2, 1.0)
        nod = w["nod"] * min(len(self.nods) / 3, 1.0)
        self.score = min(100.0, eyes + yawn + nod)
        return self.score
