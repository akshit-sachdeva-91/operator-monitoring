"""Behaviour rules: per-frame observations -> one event per incident.

Pure Python (no vision libraries) and driven by video time, so it is unit
testable and gives the same result on a file whatever the processing speed.
"""
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Optional

MAX_FRAME_GAP_S = 1.0           # a longer gap between frames means the stream dropped


@dataclass
class Person:
    track_id: int
    confidence: float
    in_workstation: bool = False
    in_door: bool = False
    phone_use: bool = False
    phone_conf: float = 0.0
    phone_checks: Optional[tuple] = None    # (phone seen, all checks) lately; None = every frame is a check
    fatigue: float = 0.0
    down: bool = False          # horizontal or slumped posture
    still: bool = False         # no significant movement


@dataclass
class Event:
    type: str
    level: str
    track_id: Optional[int]
    confidence: float
    start_s: float              # when the condition began
    alert_s: float              # when the alert was raised
    end_s: Optional[float] = None
    uid: Optional[str] = None   # filled in by the event sink


@dataclass
class _Incident:
    since: float
    last_true: float
    conf_sum: float = 0.0
    n: int = 0                  # frames where the condition was true
    frames: int = 0             # all frames since it began
    event: Optional[Event] = None

    @property
    def confidence(self) -> float:
        return round(self.conf_sum / max(self.n, 1), 3)


@dataclass
class Update:
    opened: list = field(default_factory=list)
    changed: list = field(default_factory=list)   # level escalations
    closed: list = field(default_factory=list)


def in_time_window(now: time, start: str, end: str) -> bool:
    a, b = time.fromisoformat(start), time.fromisoformat(end)
    return a <= now < b if a <= b else (now >= a or now < b)


class RuleEngine:
    def __init__(self, cfg: dict):
        self.rules = cfg["rules"]
        self.levels = cfg["levels"]
        self._incidents: dict[tuple, _Incident] = {}

    def update(self, t: float, people: list[Person], wall: Optional[datetime] = None,
               door_open: Optional[bool] = None) -> Update:
        out = Update()
        active: dict[tuple, float] = {}    # (type, track_id) -> confidence

        # One person at the workstation is enough; the alert is only for nobody at all.
        if self.rules["no_operator"].get("enabled", True) and not any(p.in_workstation for p in people):
            active[("no_operator", None)] = 1.0
        fatigue_thr = self.rules["fatigue"]["threshold"]
        restricted, by_person = self.door_restricted(wall), not self.door_must_open()
        if restricted and not by_person and door_open:
            active[("door_entry", None)] = 1.0
        for p in people:
            if p.phone_use:
                active[("phone_use", p.track_id)] = p.phone_conf
            if p.fatigue >= fatigue_thr:
                active[("fatigue", p.track_id)] = min(1.0, p.fatigue / 100)
            if p.down and p.still:
                active[("fall", p.track_id)] = p.confidence
            if p.in_door and restricted and by_person:
                active[("door_entry", p.track_id)] = p.confidence

        # Close incidents that are over. Doing this first also covers a camera dropout:
        # time without frames must not count as time the condition was true.
        for key, inc in list(self._incidents.items()):
            grace = self.rules[key[0]].get("grace_s", 0)
            if t - inc.last_true > (max(grace, MAX_FRAME_GAP_S) if key in active else grace):
                if inc.event:
                    inc.event.end_s = inc.last_true
                    out.closed.append(inc.event)
                del self._incidents[key]

        visible = {p.track_id for p in people}
        for key, conf in active.items():
            etype, tid = key
            inc = self._incidents.get(key)
            if inc is None:
                inc = self._take_over(etype, visible) or _Incident(since=t, last_true=t)
                self._incidents[key] = inc
            inc.last_true = t
            inc.conf_sum += conf
            inc.n += 1
            rule = self.rules[etype]
            # min_ratio stops a few scattered false detections from adding up to an alert.
            if inc.event is None and t - inc.since >= rule["duration_s"] \
                    and inc.n / (inc.frames + 1) >= rule.get("min_ratio", 0) \
                    and (etype != "phone_use" or self._phone_confirmed(tid, people)):
                inc.event = Event(etype, self.levels[etype], tid, inc.confidence, inc.since, t)
                out.opened.append(inc.event)

        for key, inc in self._incidents.items():
            inc.frames += 1
            rule, ev = self.rules[key[0]], inc.event
            after = rule.get("escalate_after_s")
            if ev and after and key in active and ev.level != rule["escalate_to"] \
                    and t - ev.start_s > after:
                ev.level = rule["escalate_to"]
                out.changed.append(ev)
        return out

    def _phone_confirmed(self, tid, people: list[Person]) -> bool:
        """The phone was seen in enough separate checks. In between, frames only repeat the last answer."""
        checks = next(p.phone_checks for p in people if p.track_id == tid)
        rule = self.rules["phone_use"]
        return checks is None or (checks[0] >= rule.get("min_seen", 1)
                                  and checks[0] >= rule.get("min_ratio", 0) * checks[1])

    def door_must_open(self) -> bool:
        """True: the opening door is the alert. False: anyone standing in the door area is."""
        return self.rules.get("door_entry", {}).get("trigger", "open") == "open"

    def door_restricted(self, wall: Optional[datetime] = None) -> bool:
        """True during the hours when nobody may use the door."""
        door = self.rules.get("door_entry", {})
        return bool(door.get("enabled")) and in_time_window(
            (wall or datetime.now()).time(), door["forbidden_from"], door["forbidden_to"])

    def progress(self, t: float) -> dict:
        """How far each condition is towards its alert, for the countdown on the dashboard."""
        out = {}
        for (etype, _), inc in self._incidents.items():
            limit = self.rules[etype]["duration_s"]
            now = {"seconds": round(min(t - inc.since, limit), 1), "limit": limit, "alert": inc.event is not None}
            if etype not in out or (now["alert"], now["seconds"]) > (out[etype]["alert"], out[etype]["seconds"]):
                out[etype] = now
        return out

    def _take_over(self, etype: str, visible: set) -> Optional[_Incident]:
        """Continue the incident of a track that just vanished: the tracker gave the person a new id."""
        for key in self._incidents:
            if key[0] == etype and key[1] is not None and key[1] not in visible:
                return self._incidents.pop(key)
        return None

    def finish(self) -> list[Event]:
        """Close everything at end of stream."""
        closed = []
        for inc in self._incidents.values():
            if inc.event:
                inc.event.end_s = inc.last_true
                closed.append(inc.event)
        self._incidents.clear()
        return closed
