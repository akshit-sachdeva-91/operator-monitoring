"""Is the restricted door open? Compares the marked area with how it looks when the door is closed."""
import cv2
import numpy as np

SIZE = (96, 144)            # the area is compared at this width and height
CELLS = (8, 6)              # rows and columns
CELL_CHANGE = 5.0           # mean brightness difference (0..255) that makes a cell count as changed
OPEN_SHARE, CLOSED_SHARE = 0.3, 0.15    # share of the visible cells that changed: open above, closed again below
MIN_VISIBLE = 0.25          # with less of the area visible than this, the last answer stays
PEOPLE_S = 1.5              # keep ignoring where people were: they are sometimes missed for a few frames
LEARN_S = 1.0               # the area must be free and still this long before it is taken as the closed door
ADAPT_S = 30.0              # follows slow changes of light
NEW_NORMAL_S = 600.0        # a change that stays exactly the same this long is how the closed door looks now


class DoorWatcher:
    """The door is taken to be closed when the watcher starts. People in front of it are left out of the comparison."""

    def __init__(self):
        self.polygon = None
        self._reset()

    def _reset(self):
        self.closed = None          # how the area looks with the door closed
        self.still, self.still_since = None, 0.0
        self.people: list = []      # (time, box)
        self.last_t = None
        self.open = None            # True, False, or None while learning

    @staticmethod
    def _cells(img) -> np.ndarray:
        rows, cols = CELLS
        return img.reshape(rows, SIZE[1] // rows, cols, SIZE[0] // cols).mean((1, 3))

    def _changed(self, a, b, visible) -> float:
        """Share of the visible cells that differ. The overall brightness does not count."""
        diff = a - b
        diff = np.abs(diff - np.median(diff))
        return float((self._cells(diff)[visible] > CELL_CHANGE).mean())

    def update(self, t: float, frame, polygon: list, boxes) -> bool | None:
        """polygon in pixels, boxes of all people in the frame."""
        if polygon != self.polygon:
            self.polygon = polygon
            self._reset()
        pts = np.array(polygon, float)
        h, w = frame.shape[:2]
        x1, y1 = np.clip(pts.min(0), 0, (w, h)).astype(int)
        x2, y2 = np.clip(pts.max(0), 0, (w, h)).astype(int)
        if x2 - x1 < 16 or y2 - y1 < 16:
            return None
        small = cv2.resize(frame[y1:y2, x1:x2], SIZE, interpolation=cv2.INTER_AREA)
        now = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)

        scale = np.array([SIZE[0] / (x2 - x1), SIZE[1] / (y2 - y1)])
        inside = np.zeros(SIZE[::-1], np.float32)
        cv2.fillPoly(inside, [((pts - (x1, y1)) * scale).astype(np.int32)], 1.0)
        area = self._cells(inside) > 0.5
        self.people = [(s, b) for s, b in self.people if 0 <= t - s < PEOPLE_S] + [(t, b) for b in boxes]
        hidden = np.zeros(SIZE[::-1], np.float32)
        for _, b in self.people:
            mx, my = 0.12 * (b[2] - b[0]), 0.05 * (b[3] - b[1])
            ax, ay = np.clip((np.array([b[0] - mx, b[1] - my]) - (x1, y1)) * scale, 0, SIZE).astype(int)
            bx, by = np.clip((np.array([b[2] + mx, b[3] + my]) - (x1, y1)) * scale, 0, SIZE).astype(int)
            hidden[ay:by, ax:bx] = 1.0
        visible = area & (self._cells(hidden) < 0.25)
        dt, self.last_t = t - (self.last_t if self.last_t is not None else t), t
        if not area.any() or visible.sum() < MIN_VISIBLE * area.sum():
            return self.open

        free = visible.sum() == area.sum()
        if self.still is None or self._changed(now, self.still, visible) > 0.05:
            self.still, self.still_since = now, t
        still_for = t - self.still_since
        if self.closed is None:
            if free and still_for >= LEARN_S:
                self.closed, self.open = now, False
            return self.open

        share = self._changed(now, self.closed, visible)
        self.open = share >= (CLOSED_SHARE if self.open else OPEN_SHARE)
        if free and self.open and still_for >= NEW_NORMAL_S:
            self.closed, self.open = now, False
        elif free and share < CLOSED_SHARE:
            self.closed = self.closed + (now - self.closed) * min(max(dt, 0) / ADAPT_S, 1.0)
        return self.open
