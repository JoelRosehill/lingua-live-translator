"""Publish a WAV (or a test tone) as the microphone over a WebSocket.

Usage:
    python scripts/fake_mic.py --api http://127.0.0.1:8000 \
        --admin-key change-me --wav samples/latvian.wav --loop

It prints the listener URL. No session code, no browser needed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import numpy as np
import soxr
import websockets

SR = 16000
FRAME_SAMPLES = 320  # 20 ms


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())

    if width != 2:
        raise SystemExit(f"{path} must be 16-bit PCM (got {width * 8}-bit)")

    data = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1).astype(np.int16)
    if rate != SR:
        floats = data.astype(np.float32) / 32768.0
        data = (np.clip(soxr.resample(floats, rate, SR), -1, 1) * 32767).astype(
            np.int16
        )
    return data


def make_tone(seconds: float = 10.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    freq = np.where((t % 1.0) < 0.5, 440.0, 660.0)
    wave_data = 0.2 * np.sin(2 * np.pi * np.cumsum(freq) / SR)
    return (wave_data * 32767).astype(np.int16)


def request(api: str, path: str, method: str = "POST", headers: dict | None = None):
    req = urllib.request.Request(
        f"{api}{path}", method=method, headers=headers or {}
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.load(response)


def ws_url(api: str, token: str) -> str:
    base = api.replace("https://", "wss://").replace("http://", "ws://")
    return f"{base}/ws/mic?token={urllib.parse.quote(token)}"


async def publish(audio: np.ndarray, api: str, token: str, loop: bool) -> None:
    async with websockets.connect(
        ws_url(api, token), max_size=None, ping_interval=20
    ) as ws:
        ready = await ws.recv()
        print("server:", ready)

        index = 0
        while True:
            chunk = audio[index : index + FRAME_SAMPLES]
            if chunk.size < FRAME_SAMPLES:
                if not loop:
                    break
                chunk = np.concatenate(
                    [chunk, audio[: FRAME_SAMPLES - chunk.size]]
                )
                index = 0
            await ws.send(chunk.tobytes())
            index += FRAME_SAMPLES
            await asyncio.sleep(0.02)

        await asyncio.sleep(3)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--admin-key", required=True)
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()

    audio = read_wav(args.wav) if args.wav else make_tone()
    if audio.size == 0:
        raise SystemExit("empty audio")

    try:
        data = request(
            args.api,
            "/api/mic/token",
            headers={"X-Admin-Key": args.admin_key},
        )
    except urllib.error.HTTPError as error:
        raise SystemExit(f"could not get mic token: HTTP {error.code}") from error

    token = data["token"]
    print()
    print(f"  listener : {args.api}/")
    print("  Ctrl+C to stop")
    print()

    try:
        await publish(audio, args.api, token, args.loop)
    finally:
        try:
            request(
                args.api,
                "/api/mic",
                method="DELETE",
                headers={"Authorization": f"Bearer {token}"},
            )
        except Exception:
            pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
