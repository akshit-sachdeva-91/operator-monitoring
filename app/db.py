"""Database models (PostgreSQL in Docker, SQLite for local development)."""
import time
import uuid

from sqlalchemy import Float, Integer, String, create_engine, inspect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .config import database_url, ensure_dirs


class Base(DeclarativeBase):
    pass


class Source(Base):
    __tablename__ = "sources"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    config: Mapped[str] = mapped_column(String(100), default="default")
    url: Mapped[str] = mapped_column(String(1000))       # rtsp URL or uploaded file path; empty for a webcam
    kind: Mapped[str] = mapped_column(String(10))        # "rtsp" | "file" | "image" | "webcam"
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending/running/done/error/stopped
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class SourceSettings(Base):
    """Areas drawn on the picture of a camera or webcam and whether an empty workstation raises an alert, as JSON."""
    __tablename__ = "source_settings"
    source_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    data: Mapped[str] = mapped_column(String(4000))


class EventRow(Base):
    __tablename__ = "events"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: uuid.uuid4().hex)
    type: Mapped[str] = mapped_column(String(30), index=True)
    level: Mapped[str] = mapped_column(String(4), index=True)
    camera: Mapped[str] = mapped_column(String(100), index=True)
    source_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    confidence: Mapped[float] = mapped_column(Float)
    start_time: Mapped[float] = mapped_column(Float)     # unix seconds
    end_time: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="open", index=True)
    acknowledged_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    snapshot: Mapped[str | None] = mapped_column(String(200), nullable=True)
    clip: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[float] = mapped_column(Float, default=time.time, index=True)

    def as_dict(self) -> dict:
        return {c.key: getattr(self, c.key) for c in inspect(self).mapper.column_attrs}


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(200), unique=True)
    password_hash: Mapped[str] = mapped_column(String(300))


_engine = None
_Session = None


def init_db(retries: int = 30):
    global _engine, _Session
    if _engine is None:
        ensure_dirs()
        url = database_url()
        args = {"check_same_thread": False, "timeout": 15} if url.startswith("sqlite") else {}
        _engine = create_engine(url, connect_args=args, pool_pre_ping=True)
        _Session = sessionmaker(_engine, expire_on_commit=False)
        for attempt in range(retries):
            try:
                Base.metadata.create_all(_engine)
                break
            except Exception:
                # Database still starting, or api and worker created tables at the same moment.
                if attempt == retries - 1:
                    raise
                time.sleep(2)
    return _Session


def session():
    return init_db()()
