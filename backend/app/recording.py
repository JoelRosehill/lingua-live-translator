from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from .audio import to_int16
from .config import settings

log = logging.getLogger(__name__)


def safe_name(value: str, limit: int = 48) -> str:
    cleaned = "".join(c for c in value if c.isalnum() or c in "-_")
    return (cleaned or "room")[:limit]


class SessionRecorder:
    """Records the Latvian mic and the English TTS to disk, plus transcript.jsonl."""

    def __init__(self, session_id: str | None = None) -> None:
        self.started_at = datetime.now()
        self.session_id = session_id or self.started_at.strftime(
            "%Y-%m-%d_%H-%M-%S_%f"
        )[:-3]
        self.dir = settings.recordings_dir / safe_name(self.session_id)
        self.dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._closed = False
        self._segments = 0
        self._mic_bytes = 0
        self._tts_samples = 0

        self._mic = wave.open(str(self.dir / "mic_lv.wav"), "wb")
        self._mic.setnchannels(1)
        self._mic.setsampwidth(2)
        self._mic.setframerate(16000)

        self._tts = wave.open(str(self.dir / "tts_en.wav"), "wb")
        self._tts.setnchannels(1)
        self._tts.setsampwidth(2)
        self._tts.setframerate(24000)

        self._transcript = open(self.dir / "transcript.jsonl", "a", encoding="utf-8")
        log.info("recording to %s", self.dir)

    def write_mic(self, pcm: bytes) -> None:
        if self._closed:
            return
        with self._lock:
            self._mic.writeframes(pcm)
            self._mic_bytes += len(pcm)

    def pad_tts_to(self, seconds: float) -> None:
        """Insert silence so tts_en.wav lines up with mic_lv.wav."""
        if self._closed:
            return
        target = int(max(0.0, seconds) * 24000)
        if target <= self._tts_samples:
            return
        silence = np.zeros(target - self._tts_samples, dtype=np.int16)
        with self._lock:
            self._tts.writeframes(silence.tobytes())
            self._tts_samples += int(silence.size)

    def write_tts(self, samples, sr: int = 24000) -> None:
        if self._closed:
            return
        arr = to_int16(samples)
        if sr != 24000 and arr.size:
            import soxr

            floats = arr.astype(np.float32) / 32768.0
            arr = (np.clip(soxr.resample(floats, sr, 24000), -1, 1) * 32767).astype(
                np.int16
            )
        with self._lock:
            self._tts.writeframes(arr.tobytes())
            self._tts_samples += int(arr.size)

    def write_transcript(self, entry: dict) -> None:
        if self._closed:
            return
        with self._lock:
            self._transcript.write(
                json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            self._transcript.flush()
            self._segments += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._mic.close()
            self._tts.close()
            self._transcript.close()
        except Exception:
            log.exception("closing recording files")

        ended_at = datetime.now()
        meta = {
            "session": self.session_id,
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "ended_at": ended_at.isoformat(timespec="seconds"),
            "duration_s": round((ended_at - self.started_at).total_seconds(), 2),
            "mic_seconds": round(self._mic_bytes / 2 / 16000, 2),
            "tts_seconds": round(self._tts_samples / 24000, 2),
            "segments": self._segments,
            "models": {
                "stt": settings.whisper_model,
                "mt": (
                    settings.partial_mt_model
                    if settings.mt_backend.strip().lower() == "opus"
                    else settings.mt_model
                ),
                "tts": (
                    settings.tts_model
                    if settings.tts_backend.strip().lower() == "qwen"
                    else f"kokoro:{settings.tts_voice}"
                ),
            },
        }
        (self.dir / "meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        # ffmpeg can take a while on long sessions; do not block the worker loop.
        threading.Thread(
            target=self._compress, daemon=True, name="rec-compress"
        ).start()

    def _compress(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            log.info("ffmpeg not found; keeping WAV files")
            return

        for stem in ("mic_lv", "tts_en"):
            wav = self.dir / f"{stem}.wav"
            opus = self.dir / f"{stem}.opus"
            if not wav.exists():
                continue
            result = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(wav),
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "32k",
                    str(opus),
                ],
                capture_output=True,
            )
            if result.returncode == 0:
                if not settings.keep_wav:
                    wav.unlink(missing_ok=True)
            else:
                log.warning(
                    "ffmpeg failed for %s: %s",
                    wav.name,
                    result.stderr.decode(errors="ignore")[:300],
                )
