from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .config import settings

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
WINDOW = 512  # Silero expects 512 samples at 16 kHz
WINDOW_MS = 32


@dataclass
class Segment:
    pcm: bytes
    t0: float
    t1: float

    @property
    def duration(self) -> float:
        return len(self.pcm) / 2 / SAMPLE_RATE


class VADSegmenter:
    """Silero VAD with a pre-roll, endpointing and a hard max length.

    Falls back to adaptive RMS if silero-vad/torch are not installed, so the
    rest of the pipeline can be developed on a machine without AI deps.
    """

    def __init__(self) -> None:
        self.silence_ms_needed = settings.vad_silence_ms
        self.max_bytes = int(settings.vad_max_segment_s * SAMPLE_RATE) * 2
        # After this length a short breath pause is enough to end a segment,
        # so long speech splits between phrases instead of mid-word.
        self.soft_bytes = int(settings.vad_soft_segment_s * SAMPLE_RATE) * 2
        self.soft_silence_ms = min(settings.vad_soft_silence_ms, self.silence_ms_needed)
        self.min_duration = settings.vad_min_segment_s
        self.preroll_len = max(1, settings.vad_preroll_ms // WINDOW_MS)

        self._leftover = np.zeros(0, dtype=np.int16)
        self._preroll: list[bytes] = []
        self._speech = False
        self._silence_ms = 0
        self._seg = bytearray()
        self._total_samples = 0
        self._noise_floor = 0.004

        self._torch = None
        self._model = None
        if settings.vad_engine.strip().lower() == "rms":
            log.info("VAD engine: RMS (forced)")
            self._use_silero = False
        else:
            self._use_silero = self._load_silero()

    def _load_silero(self) -> bool:
        try:
            import torch
            from silero_vad import load_silero_vad

            self._torch = torch
            self._model = load_silero_vad()
            self._model.reset_states()
            log.info("Silero VAD loaded")
            return True
        except Exception as exc:  # pragma: no cover - depends on env
            log.warning("Silero VAD unavailable (%s); using RMS fallback", exc)
            return False

    def _energy_prob(self, window: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean((window.astype(np.float32) / 32768.0) ** 2)))
        # slow noise floor tracking
        self._noise_floor = 0.995 * self._noise_floor + 0.005 * rms
        return 1.0 if rms > max(0.012, self._noise_floor * 2.2) else 0.0

    def _prob(self, window: np.ndarray) -> float:
        if not self._use_silero:
            return self._energy_prob(window)

        try:
            with self._torch.no_grad():
                tensor = self._torch.from_numpy(window.astype(np.float32) / 32768.0)
                return float(self._model(tensor, SAMPLE_RATE).item())
        except Exception:
            log.exception("Silero VAD inference failed; switching to RMS fallback")
            self._use_silero = False
            return self._energy_prob(window)

    @property
    def in_speech(self) -> bool:
        return self._speech

    @property
    def current_time(self) -> float:
        """Seconds of microphone audio seen so far."""
        return self._total_samples / SAMPLE_RATE

    def current_pcm(self) -> bytes:
        """Audio captured so far for the in-progress utterance."""
        return bytes(self._seg) if self._speech else b""

    def push(self, pcm: bytes) -> Segment | None:
        data = np.frombuffer(pcm, dtype=np.int16)
        if data.size == 0:
            return None
        self._total_samples += data.size
        self._leftover = np.concatenate([self._leftover, data])

        emitted: Segment | None = None
        while self._leftover.size >= WINDOW:
            window = self._leftover[:WINDOW]
            self._leftover = self._leftover[WINDOW:]
            seg = self._step(window)
            if seg is not None:
                emitted = seg
        return emitted

    def _step(self, window: np.ndarray) -> Segment | None:
        prob = self._prob(window)
        raw = window.tobytes()

        if not self._speech:
            self._preroll.append(raw)
            if len(self._preroll) > self.preroll_len:
                self._preroll.pop(0)
            if prob >= 0.5:
                self._speech = True
                self._silence_ms = 0
                self._seg = bytearray()
                for chunk in self._preroll:
                    self._seg.extend(chunk)
                self._preroll.clear()
            return None

        self._seg.extend(raw)
        if prob < 0.35:
            self._silence_ms += WINDOW_MS
        else:
            self._silence_ms = 0

        needed = (
            self.soft_silence_ms
            if len(self._seg) >= self.soft_bytes
            else self.silence_ms_needed
        )
        if self._silence_ms >= needed:
            return self._emit()
        if len(self._seg) >= self.max_bytes:
            return self._cut_long()
        return None

    def _cut_long(self) -> Segment | None:
        """Split an over-long utterance at the quietest recent point."""
        data = np.frombuffer(bytes(self._seg), dtype=np.int16)
        total = int(data.size)
        if total == 0:
            return None

        window = WINDOW
        step = window // 2
        tail_start = max(0, total - int(1.2 * SAMPLE_RATE))
        limit = total - window
        cut = total

        if limit > tail_start:
            best = None
            for pos in range(tail_start, limit + 1, step):
                chunk = data[pos : pos + window].astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(chunk**2)))
                if best is None or rms < best:
                    best = rms
                    cut = min(total, pos + window)

        pcm = data[:cut].tobytes()
        self._seg = bytearray(data[cut:].tobytes())
        self._preroll.clear()
        self._speech = True
        self._silence_ms = 0

        duration = cut / SAMPLE_RATE
        if duration < 0.25:
            return None
        t1 = self._total_samples / SAMPLE_RATE - len(self._seg) / 2 / SAMPLE_RATE
        t0 = max(0.0, t1 - duration)
        return Segment(pcm=pcm, t0=t0, t1=t1)

    def _emit(self) -> Segment | None:
        data = np.frombuffer(bytes(self._seg), dtype=np.int16)
        silence_ms = self._silence_ms
        self._speech = False
        self._silence_ms = 0
        self._seg = bytearray()
        self._preroll.clear()

        # Drop trailing silence; Whisper hallucinates text on long quiet tails.
        trimmed = 0
        if silence_ms > 150 and data.size:
            trim_ms = silence_ms - 120
            trimmed = min(int(trim_ms * SAMPLE_RATE / 1000), data.size)
            data = data[: data.size - trimmed]

        duration = data.size / SAMPLE_RATE
        if duration < self.min_duration:
            return None

        t1 = (self._total_samples - trimmed) / SAMPLE_RATE
        t0 = max(0.0, t1 - duration)
        return Segment(pcm=data.tobytes(), t0=t0, t1=t1)

    def flush(self) -> Segment | None:
        if self._speech and self._seg:
            return self._emit()
        self._preroll.clear()
        self._seg = bytearray()
        self._speech = False
        self._silence_ms = 0
        return None
