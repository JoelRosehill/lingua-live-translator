"""Quick checks that do not need a GPU or a running server.

    python scripts/selftest.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ai import Pipeline
from app.audio import resample_int16
from app.recording import SessionRecorder
from app.vad import VADSegmenter

SR = 16000


def tone(seconds: float, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SR * seconds), dtype=np.int16)


def frames(data: np.ndarray, ms: int = 20):
    step = int(SR * ms / 1000)
    for i in range(0, len(data), step):
        yield data[i : i + step].tobytes()


def main() -> None:
    # 1. VAD finds one speech segment and ignores silence.
    # Force the RMS path: Silero correctly rejects a pure tone as non-speech,
    # which would make this synthetic test fail on a machine with torch.
    vad = VADSegmenter()
    vad._use_silero = False
    segment = None
    audio = np.concatenate([silence(0.5), tone(2.0), silence(1.0)])
    for frame in frames(audio):
        found = vad.push(frame)
        if found:
            segment = found
    assert segment is not None, "VAD did not emit a segment"
    assert segment.duration > 0.5, segment.duration
    print(f"VAD ok — segment {segment.duration:.2f}s, t0={segment.t0:.2f}")

    # 2. Recorder writes mic, tts, transcript and meta.
    recorder = SessionRecorder("SELFTEST")
    try:
        recorder.write_mic(segment.pcm)
        recorder.write_tts(np.zeros(24000, dtype=np.int16), 24000)
        recorder.write_transcript(
            {"seg": 1, "lv": "test", "en": "test", "stt_ms": 1, "mt_ms": 1, "tts_ms": 1}
        )
        recorder.close()

        names = {p.name for p in recorder.dir.iterdir()}
        assert "transcript.jsonl" in names
        assert "meta.json" in names
        assert any(n.startswith("mic_lv.") for n in names)
        assert any(n.startswith("tts_en.") for n in names)

        lines = (recorder.dir / "transcript.jsonl").read_text(encoding="utf-8").splitlines()
        assert json.loads(lines[0])["en"] == "test"
        print(f"recorder ok — {sorted(names)}")
    finally:
        shutil.rmtree(recorder.dir, ignore_errors=True)

    # 3. Resampling.
    up = resample_int16(np.zeros(16000, dtype=np.int16), 16000, 48000)
    assert len(up) == 48000, len(up)
    print("resample ok")

    # 4. Mock pipeline streams audio.
    pipeline = Pipeline()
    pipeline.load()
    chunks = list(pipeline.tts.stream("hello world"))
    assert chunks and chunks[0][0].size > 0
    print(f"mock pipeline ok — {len(chunks)} chunks at {chunks[0][1]} Hz")


if __name__ == "__main__":
    main()
