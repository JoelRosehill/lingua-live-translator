from __future__ import annotations

import time
import uuid

import jwt

from .config import settings

ALGORITHM = "HS256"


def create_mic_token(ttl_minutes: int | None = None) -> str:
    now = int(time.time())
    payload = {
        "role": "mic",
        "iat": now,
        "nbf": now,
        "exp": now + (ttl_minutes or settings.token_ttl_minutes) * 60,
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(payload, settings.app_secret, algorithm=ALGORITHM)


def decode_app_token(token: str) -> dict:
    return jwt.decode(token, settings.app_secret, algorithms=[ALGORITHM])
