"""End-to-end WebSocket smoke test (mock AI, no browser).

    python scripts/smoke_ws.py --admin-key change-me --listeners 3

Starts a broadcast, connects N listeners, sends a 2 s tone as the mic, and
checks that audio frames, captions and a recording arrive.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import numpy as np
import soxr
import websockets

SR = 16000
FRAME = 320  # 20 ms


def request(
    api: str,
    path: str,
    method: str = "GET",
    headers: dict | None = None,
) -> dict:
    req = urllib.request.Request(
        f"{api}{path}", method=method, headers=headers or {}
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.load(response)


def ws_base(api: str) -> str:
    return api.replace("https://", "wss://").replace("http://", "ws://")


def tone(seconds: float) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (0.2 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    if width != 2:
        raise SystemExit(f"{path} must be 16-bit PCM")
    data = np.frombuffer(raw, dtype=np.int16)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1).astype(np.int16)
    if rate != SR:
        floats = data.astype(np.float32) / 32768.0
        data = (np.clip(soxr.resample(floats, rate, SR), -1, 1) * 32767).astype(
            np.int16
        )
    return data


def frames(data: np.ndarray):
    for i in range(0, len(data), FRAME):
        yield data[i : i + FRAME].tobytes()


async def listener(url: str, stop: asyncio.Event) -> tuple:
    audio_bytes = 0
    packets = 0
    captions: list[str] = []
    partials: list[tuple[float, str]] = []
    speaking: list[tuple[float, str]] = []
    states: list[dict] = []
    first_audio = None
    t0 = time.monotonic()
    async with websockets.connect(url, max_size=None) as ws:
        while not stop.is_set():
            try:
                message = await asyncio.wait_for(ws.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            if isinstance(message, bytes):
                if first_audio is None:
                    first_audio = round(time.monotonic() - t0, 2)
                audio_bytes += len(message)
                packets += 1
            else:
                payload = json.loads(message)
                if payload.get("type") == "caption":
                    captions.append(payload)
                elif payload.get("type") == "partial" and payload.get("en"):
                    partials.append(
                        (round(time.monotonic() - t0, 2), payload["en"])
                    )
                elif payload.get("type") == "speaking":
                    speaking.append(
                        (round(time.monotonic() - t0, 2), payload["en"])
                    )
                elif payload.get("type") == "state":
                    states.append(payload)
    return audio_bytes, packets, captions, partials, states, first_audio, speaking


async def mic(url: str, data: np.ndarray) -> None:
    async with websockets.connect(url, max_size=None) as ws:
        ready = await ws.recv()
        print("mic ready:", ready)
        for frame in frames(data):
            await ws.send(frame)
            await asyncio.sleep(0.02)
        await asyncio.sleep(1.0)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--admin-key", required=True)
    parser.add_argument("--listeners", type=int, default=1)
    parser.add_argument("--codec", choices=("pcm", "opus"), default="pcm")
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--wait", type=float, default=2.0)
    args = parser.parse_args()

    token_data = request(
        args.api,
        "/api/mic/token",
        method="POST",
        headers={"X-Admin-Key": args.admin_key},
    )
    mic_token = token_data["token"]

    stop = asyncio.Event()
    listener_tasks = []
    for _ in range(args.listeners):
        listen_url = (
            f"{ws_base(args.api)}/ws/listen?codec={args.codec}"
        )
        listener_tasks.append(asyncio.create_task(listener(listen_url, stop)))

    mic_url = (
        f"{ws_base(args.api)}/ws/mic?token="
        f"{urllib.parse.quote(mic_token)}"
    )

    if args.wav:
        audio = np.concatenate(
            [
                np.zeros(SR // 2, dtype=np.int16),
                read_wav(args.wav),
                np.zeros(SR, dtype=np.int16),
            ]
        )
    else:
        audio = np.concatenate(
            [np.zeros(SR // 2, dtype=np.int16), tone(2.0), np.zeros(SR, dtype=np.int16)]
        )
    await mic(mic_url, audio)
    await asyncio.sleep(args.wait)
    stop.set()
    results = await asyncio.gather(*listener_tasks)

    for index, (
        audio_bytes,
        packets,
        captions,
        partials,
        states,
        first_audio,
        speaking,
    ) in enumerate(results):
        print(
            f"listener {index}: bytes={audio_bytes} packets={packets} "
            f"audio_s={round(audio_bytes / 32000, 2)} "
            f"first_audio_at={first_audio}s "
            f"speaking={speaking} "
            f"partials={partials} captions={[c['en'] for c in captions]} "
            f"states={states}"
        )
        if captions:
            sample = dict(captions[-1])
            print("last caption payload:", json.dumps(sample))
        assert states, "no state message"
        assert audio_bytes > 0, "no audio frames"
        assert captions, "no captions"

    recordings = request(
        args.api,
        "/api/admin/recordings",
        headers={"X-Admin-Key": args.admin_key},
    )
    print("recordings:", recordings)
    assert recordings["sessions"], "no recording folder"
    files = recordings["sessions"][0]["files"]
    assert "transcript.jsonl" in files, files

    request(
        args.api,
        "/api/mic",
        method="DELETE",
        headers={"Authorization": f"Bearer {mic_token}"},
    )
    print("OK")


if __name__ == "__main__":
    asyncio.run(main())
