"""Prepare a voice reference for TTS_BACKEND=clone.

    python scripts/make_voice.py my_recording.m4a --name narrator \\
        --text "Exactly the words spoken in the clip." [--start 3.5] [--seconds 12]

Reads any audio/video file, cuts one clean clip, converts it to 24 kHz mono,
levels it, and writes voices/<name>.wav (+ voices/<name>.txt with the text).
Then it prints the .env lines to use it.

Good reference: one speaker, 6-12 s, a quiet room, natural speech in
full sentences, no music, no reverb. The transcript must match the words
exactly, including numbers written out as they are said.

Only clone a voice you own or have clear permission to use.
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np
import soxr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import av  # noqa: E402

RATE = 24000
FRAME = 480  # 20 ms


def decode(path: str) -> np.ndarray:
    chunks = []
    with av.open(path) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32)


def frame_rms(audio: np.ndarray) -> np.ndarray:
    n = audio.size // FRAME
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    frames = audio[: n * FRAME].reshape(n, FRAME)
    return np.sqrt(np.mean(frames**2, axis=1))


def trim_silence(audio: np.ndarray, keep_s: float = 0.15) -> np.ndarray:
    rms = frame_rms(audio)
    if rms.size == 0:
        return audio
    threshold = max(0.008, float(np.percentile(rms, 90)) * 0.08)
    voiced = np.flatnonzero(rms > threshold)
    if voiced.size == 0:
        return audio
    keep = int(keep_s * RATE / FRAME)
    first = max(0, int(voiced[0]) - keep)
    last = min(rms.size, int(voiced[-1]) + 1 + keep)
    return audio[first * FRAME : last * FRAME]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="audio or video file with the voice")
    parser.add_argument("--name", default="narrator", help="voice name (default narrator)")
    parser.add_argument("--text", default="", help="exact words spoken in the clip")
    parser.add_argument("--start", type=float, default=0.0, help="start second in the source")
    parser.add_argument("--seconds", type=float, default=12.0, help="clip length, 3-15 (default 12)")
    parser.add_argument("--out-dir", default=str(ROOT / "voices"))
    args = parser.parse_args()

    seconds = max(3.0, min(15.0, args.seconds))
    audio = decode(args.source)
    start = int(max(0.0, args.start) * RATE)
    clip = audio[start : start + int(seconds * RATE)]
    clip = trim_silence(clip)
    if clip.size < 3 * RATE:
        raise SystemExit(
            f"only {clip.size / RATE:.1f}s of speech found; need at least 3 s. "
            "Try another --start or a longer clip."
        )

    # Remove DC and rumble, then level to -3 dBFS peak. No compression or
    # noise reduction: the model copies what it hears, artefacts included.
    clip = clip - float(np.mean(clip))
    clip = clip - 0.97 * np.concatenate([[0.0], clip[:-1]])  # gentle high-pass
    peak = float(np.max(np.abs(clip)))
    if peak < 1e-4:
        raise SystemExit("the clip is silent")
    clip = clip * (0.707 / peak)

    rms = frame_rms(clip)
    noise = float(np.percentile(rms, 10)) + 1e-6
    speech = float(np.percentile(rms, 90)) + 1e-6
    snr = 20 * np.log10(speech / noise)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / f"{args.name}.wav"
    pcm = (np.clip(clip, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(pcm.tobytes())

    text = args.text.strip()
    if text:
        (out_dir / f"{args.name}.txt").write_text(text + "\n", encoding="utf-8")

    print(f"wrote {wav_path}  ({clip.size / RATE:.1f}s, 24 kHz mono)")
    if snr < 20:
        print(f"warning: noisy clip (about {snr:.0f} dB). Use a quieter recording if you can.")
    if clip.size / RATE > 13:
        print("note: clips of 6-12 s usually clone best.")
    if not text:
        print(
            "warning: no --text given. Without the transcript the clone copies only "
            "the voice colour and sounds less like the speaker."
        )
    print("\nAdd to .env:")
    print("TTS_BACKEND=clone")
    print(f"TTS_VOICE_REF=voices/{args.name}.wav")
    print("\nOnly clone a voice you own or have permission to use.")


if __name__ == "__main__":
    main()
