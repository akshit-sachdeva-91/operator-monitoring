"""Per-camera YAML configuration and environment settings."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(os.getenv("CONFIG_DIR", ROOT / "config"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
EVIDENCE_DIR = DATA_DIR / "evidence"
LIVE_DIR = DATA_DIR / "live"
UPLOAD_DIR = DATA_DIR / "uploads"


def atomic_write(path: Path, data: bytes) -> None:
    """Replace a file in one step, so another process never reads half of it."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    try:
        os.replace(tmp, path)
    except PermissionError:          # Windows: a reader has the file open; skip this frame
        pass


def webcam_file(source_id: int) -> Path:
    """The newest webcam picture: written by the API, read by the worker."""
    return LIVE_DIR / f"webcam_{source_id}.jpg"


def database_url() -> str:
    return os.getenv("DATABASE_URL", f"sqlite:///{(DATA_DIR / 'app.db').as_posix()}")


def ensure_dirs() -> None:
    for d in (EVIDENCE_DIR, LIVE_DIR, UPLOAD_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(name: str = "default") -> dict:
    """Load default.yaml, then override it with config/<name>.yaml.

    `name` is a bare file stem, never a path.
    """
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"invalid config name: {name!r}")
    cfg = yaml.safe_load((CONFIG_DIR / "default.yaml").read_text(encoding="utf-8"))
    if name != "default":
        own = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8")) or {}
        cfg = _merge(cfg, {"camera": name, **own})
    return cfg


def apply_settings(cfg: dict, base: dict, s: dict) -> None:
    """Put areas drawn on the dashboard into a running configuration; `base` is the unchanged one."""
    for zone in ("workstation", "door"):
        cfg["zones"][zone] = s.get(zone) or base["zones"].get(zone) or []
    door = dict(base["rules"]["door_entry"])
    if s.get("door"):                               # drawn by hand: restricted from now on, all day
        door.update(enabled=True, forbidden_from="00:00", forbidden_to="23:59:59.999999")
    cfg["rules"]["door_entry"] = door
    empty = s.get("empty_alert")                    # None = as in the settings file
    cfg["rules"]["no_operator"]["enabled"] = base["rules"]["no_operator"].get("enabled", True) if empty is None else empty


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
