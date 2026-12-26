"""All authentication code: password hashing, signed session cookie, sign-in routes."""
import base64
import hashlib
import hmac
import os
import secrets
import time

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from .db import User, session

COOKIE = "om_session"
TTL = 12 * 3600
_SECRET = (os.getenv("SECRET_KEY") or secrets.token_hex(32)).encode()

router = APIRouter(prefix="/api/auth", tags=["auth"])


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt = bytes.fromhex(stored.split("$")[0])
    return hmac.compare_digest(hash_password(password, salt), stored)


def _sign(data: str) -> str:
    return hmac.new(_SECRET, data.encode(), hashlib.sha256).hexdigest()


def make_token(email: str) -> str:
    data = base64.urlsafe_b64encode(f"{email}|{int(time.time()) + TTL}".encode()).decode()
    return f"{data}.{_sign(data)}"


def read_token(token: str) -> str | None:
    try:
        data, sig = token.split(".")
        if not hmac.compare_digest(sig, _sign(data)):
            return None
        email, expires = base64.urlsafe_b64decode(data).decode().rsplit("|", 1)
        return email if int(expires) > time.time() else None
    except (ValueError, UnicodeDecodeError):
        return None


def require_user(request: Request) -> str:
    """Dependency for protected routes. Accepts the cookie or a Bearer token."""
    header = request.headers.get("authorization", "")
    token = header[7:] if header.startswith("Bearer ") else request.cookies.get(COOKIE, "")
    email = read_token(token)
    if not email:
        raise HTTPException(401, "sign in required")
    return email


def seed_admin() -> None:
    email, password = os.getenv("ADMIN_EMAIL"), os.getenv("ADMIN_PASSWORD")
    if not (email and password):
        print("ADMIN_EMAIL / ADMIN_PASSWORD not set: no user was created", flush=True)
        return
    with session() as s:
        if not s.query(User).filter_by(email=email.lower()).first():
            s.add(User(email=email.lower(), password_hash=hash_password(password)))
            s.commit()


class Credentials(BaseModel):
    email: str
    password: str


@router.post("/login")
def login(body: Credentials, response: Response):
    with session() as s:
        user = s.query(User).filter_by(email=body.email.strip().lower()).first()
    if not user or not verify_password(body.password, user.password_hash):
        time.sleep(0.5)
        raise HTTPException(401, "wrong email or password")
    token = make_token(user.email)
    response.set_cookie(COOKIE, token, max_age=TTL, httponly=True, samesite="strict")
    return {"token": token, "email": user.email}


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie(COOKIE)
    return {"ok": True}
