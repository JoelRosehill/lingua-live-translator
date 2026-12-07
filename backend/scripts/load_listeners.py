"""Open N listener WebSockets and report audio frame continuity.

Usage:
    python scripts/load_listeners.py --api http://127.0.0.1:8000 \
        --count 20 --seconds 60
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import urllib.parse

import websockets


def ws_url(api: str, codec: str) -> str:
    base = api.replace("https://", "wss://").replace("http://", "ws://")
    return f"{base}/ws/listen?codec={urllib.parse.quote(codec)}"


async def run_listener(
    api: str, seconds: int, index: int, codec: str
) -> tuple:
    frames = 0
    audio_bytes = 0
    captions = 0
    last: float | None = None

    async with websockets.connect(
        ws_url(api, codec), max_size=None, ping_interval=20
    ) as ws:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                message = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            if isinstance(message, bytes):
                now = time.monotonic()
                audio_bytes += len(message)
                frames += 1
                last = now
            else:
                try:
                    payload = json.loads(message)
                    if payload.get("type") == "caption":
                        captions += 1
                except json.JSONDecodeError:
                    pass

    return index, frames, audio_bytes, captions


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--codec", choices=("pcm", "opus"), default="pcm")
    args = parser.parse_args()

    results = await asyncio.gather(
        *[
            run_listener(args.api, args.seconds, i, args.codec)
            for i in range(args.count)
        ]
    )

    total_frames = sum(r[1] for r in results)
    total_bytes = sum(r[2] for r in results)
    total_captions = sum(r[3] for r in results)
    print(f"listeners: {len(results)}")
    print(f"frames:    {total_frames}")
    print(f"bytes:     {total_bytes}")
    print(f"captions:  {total_captions}")
    for index, frames, audio_bytes, captions in results:
        print(
            f"  #{index:02d} frames={frames:<6} bytes={audio_bytes:<8} captions={captions}"
        )


if __name__ == "__main__":
    asyncio.run(main())
