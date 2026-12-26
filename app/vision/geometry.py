"""Small geometric helpers on boxes, keypoints and polygons."""
import math

import numpy as np

# COCO keypoint indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHO, R_SHO = 0, 1, 2, 3, 4, 5, 6
L_WRI, R_WRI, L_HIP, R_HIP, L_ANK, R_ANK = 9, 10, 11, 12, 15, 16
KP_CONF = 0.4
L_ELB, R_ELB = 7, 8
MAX_PHONE_SHARE = 0.2       # largest phone held away from the body, as a share of the person's box


def point_in_polygon(pt, poly) -> bool:
    x, y = pt
    inside = False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[i - 1]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def keypoint(kpts: np.ndarray, *idx):
    """Mean of the visible keypoints among idx, or None."""
    pts = [kpts[i, :2] for i in idx if kpts[i, 2] >= KP_CONF]
    return np.mean(pts, axis=0) if pts else None


def anchor(box, kpts) -> np.ndarray:
    """Point used for zone tests: feet if visible, else torso (a desk usually hides the feet)."""
    for group in ((L_ANK, R_ANK), (L_SHO, R_SHO, L_HIP, R_HIP)):
        point = keypoint(kpts, *group)
        if point is not None:
            return point
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def is_down(box, kpts, angle_deg: float) -> bool:
    """Lying or slumped: tilted torso, head at/below shoulders, or a wide flat box.

    Box shape is only used when the joints say nothing, and not when the picture cuts the
    person off at the top: any close-up of an upright person is a wide box.
    """
    sho = keypoint(kpts, L_SHO, R_SHO)
    hip = keypoint(kpts, L_HIP, R_HIP)
    head = keypoint(kpts, NOSE, L_EYE, R_EYE, L_EAR, R_EAR)
    w, h = box[2] - box[0], box[3] - box[1]
    if sho is not None and hip is not None:
        dx, dy = sho - hip
        if math.degrees(math.atan2(abs(dx), -dy)) > angle_deg:
            return True
    if sho is not None and head is not None:
        ls, rs = keypoint(kpts, L_SHO), keypoint(kpts, R_SHO)
        width = np.linalg.norm(ls - rs) if ls is not None and rs is not None else w / 2
        # Head dropped to shoulder height (slumped on the desk or sideways in a chair).
        return bool(head[1] > sho[1] - 0.05 * width)
    if sho is not None and hip is not None:
        return False
    return bool(box[1] > 5 and w > 1.3 * h)


def area(b) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def phone_in_use(phone_box, box, kpts) -> bool:
    """A phone counts only when held or looked at: near a wrist or the face, not on the desk.

    Outside the person's box (outstretched arm, selfie stick) it must be near a wrist and much smaller than
    the person: a monitor or a cupboard behind them is not a phone.

    Distances go to the nearest edge of the phone: close to the camera its centre can be far from the wrist.
    """
    px, py = (phone_box[0] + phone_box[2]) / 2, (phone_box[1] + phone_box[3]) / 2
    outside = not (box[0] <= px <= box[2] and box[1] <= py <= box[3])
    if outside and area(phone_box) > MAX_PHONE_SHARE * area(box):
        return False
    ls, rs = keypoint(kpts, L_SHO), keypoint(kpts, R_SHO)
    scale = np.linalg.norm(ls - rs) if ls is not None and rs is not None else (box[2] - box[0]) / 2
    wrists, face = ((L_WRI, 0.6), (R_WRI, 0.6)), ((NOSE, 0.7), (L_EAR, 0.5), (R_EAR, 0.5))
    for idx, reach in wrists if outside else wrists + face:
        x, y, seen = kpts[idx]
        nearest = min(max(x, phone_box[0]), phone_box[2]), min(max(y, phone_box[1]), phone_box[3])
        if seen >= KP_CONF and math.dist((x, y), nearest) < reach * scale:
            return True
    return False


def raised_hands(box, kpts) -> list:
    """Hands held above the hips, as (wrist index, centre of the hand). An arm hanging down holds no phone in use."""
    height = box[3] - box[1]
    hip = keypoint(kpts, L_HIP, R_HIP)
    limit = (hip[1] if hip is not None else box[1] + 0.55 * height) - 0.03 * height
    out = []
    for wrist, elbow in ((L_WRI, L_ELB), (R_WRI, R_ELB)):
        w, e = keypoint(kpts, wrist), keypoint(kpts, elbow)
        if w is not None and w[1] < limit:
            out.append((wrist, w if e is None else w + 0.35 * (w - e)))     # the hand is a little past the wrist
    return out


def square(centre, side) -> np.ndarray:
    x, y = centre
    return np.array([x - side / 2, y - side / 2, x + side / 2, y + side / 2])


def head_box(box, kpts, frame_w: int, frame_h: int):
    """Square-ish region around the head, for face landmarks and face blur."""
    pts = [kpts[i, :2] for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if kpts[i, 2] >= KP_CONF]
    if pts:
        cx, cy = np.mean(pts, axis=0)
        ls, rs = keypoint(kpts, L_SHO), keypoint(kpts, R_SHO)
        ref = np.linalg.norm(ls - rs) if ls is not None and rs is not None else (box[2] - box[0])
        half = max(0.45 * ref, 1.6 * np.ptp(np.array(pts)[:, 0]), 24)
    else:
        half = max((box[2] - box[0]) * 0.3, 24)
        cx, cy = (box[0] + box[2]) / 2, box[1] + half
    x1, y1 = max(int(cx - half), 0), max(int(cy - half), 0)
    x2, y2 = min(int(cx + half), frame_w), min(int(cy + half), frame_h)
    return (x1, y1, x2, y2) if x2 - x1 > 10 and y2 - y1 > 10 else None
