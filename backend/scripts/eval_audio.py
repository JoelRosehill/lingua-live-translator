"""Run a recorded Latvian file through VAD → Whisper → MT, offline.

    python scripts/eval_audio.py data/recordings/<session>/mic_lv.opus
    python scripts/eval_audio.py samples/latvian.wav --no-context

Uses the settings in .env, so changing VAD_*, WHISPER_* or MT_* there and
re-running shows the effect on real speech. No server, no TTS.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import av  # noqa: E402

from app import ai  # noqa: E402
from app.config import settings  # noqa: E402
from app.vad import VADSegmenter  # noqa: E402

SR = 16000


def decode(path: str) -> np.ndarray:
    chunks = []
    with av.open(path) as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.int16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--no-context", action="store_true")
    args = parser.parse_args()

    audio = decode(args.audio)
    print(f"{args.audio}: {audio.size / SR:.1f}s")

    ai._prepare_cuda_dlls()
    stt = ai.WhisperSTT()
    stt.load()
    backend = settings.mt_backend.strip().lower()
    mt = {"ollama": ai.OllamaTranslator, "opus": ai.OpusTranslator, "nllb": ai.NLLBTranslator}.get(
        backend, ai.QwenTranslator
    )()
    mt.load()

    vad = VADSegmenter()
    history: deque[tuple[str, str]] = deque(maxlen=8)
    segments = []
    step = SR // 50  # 20 ms frames, like the mic
    for i in range(0, audio.size, step):
        seg = vad.push(audio[i : i + step].tobytes())
        if seg is not None:
            segments.append(seg)
    tail = vad.flush()
    if tail is not None:
        segments.append(tail)

    stt_ms, mt_ms = [], []
    for n, seg in enumerate(segments, 1):
        ctx_lv = "" if args.no_context else " ".join(lv for lv, _ in history)
        t = time.perf_counter()
        lv = stt.transcribe(seg.pcm, ctx_lv)
        t_stt = time.perf_counter()
        if not lv:
            print(f"[{n:02}] {seg.t0:6.1f}-{seg.t1:6.1f}s  (dropped)")
            continue
        en = mt.translate(lv, None if args.no_context else list(history))
        t_mt = time.perf_counter()
        history.append((lv, en))
        stt_ms.append((t_stt - t) * 1000)
        mt_ms.append((t_mt - t_stt) * 1000)
        print(
            f"[{n:02}] {seg.t0:6.1f}-{seg.t1:6.1f}s ({seg.duration:4.1f}s) "
            f"stt {stt_ms[-1]:4.0f} ms  mt {mt_ms[-1]:4.0f} ms\n     LV {lv}\n     EN {en}"
        )

    if stt_ms:
        print(
            f"\n{len(segments)} segments, median STT {np.median(stt_ms):.0f} ms, "
            f"median MT {np.median(mt_ms):.0f} ms"
        )


if __name__ == "__main__":
    main()
