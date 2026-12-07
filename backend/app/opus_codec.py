from __future__ import annotations

import logging

from .config import settings

log = logging.getLogger(__name__)

SAMPLE_RATE = settings.audio_out_rate
CHANNELS = 1
BITRATE = settings.opus_bitrate
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 480 at 24 kHz


class OpusEncoder:
    """Encode mono s16 frames (settings.audio_out_rate) to Opus, once per room."""

    def __init__(self) -> None:
        self.available = False
        self.error: str | None = None
        self._av = None
        self._codec = None
        try:
            import av

            codec = av.CodecContext.create("libopus", "w")
            codec.sample_rate = SAMPLE_RATE
            codec.layout = "mono"
            codec.format = "s16"
            codec.bit_rate = BITRATE
            codec.options = {"application": settings.opus_application}
            codec.open()

            self._av = av
            self._codec = codec
            self.available = True
        except Exception as exc:  # pragma: no cover - depends on wheel
            self.error = f"{type(exc).__name__}: {exc}"
            log.warning("Opus encoder unavailable (%s); using PCM %d Hz", exc, SAMPLE_RATE)

    def encode(self, pcm: bytes) -> bytes | None:
        if not self.available or not pcm:
            return None
        samples = len(pcm) // 2
        if samples != FRAME_SAMPLES:
            raise ValueError(f"expected {FRAME_SAMPLES} samples, got {samples}")

        frame = self._av.AudioFrame(
            format="s16", layout="mono", samples=FRAME_SAMPLES
        )
        frame.sample_rate = SAMPLE_RATE
        frame.planes[0].update(pcm)
        packets = self._codec.encode(frame)
        if not packets:
            return None
        return b"".join(bytes(packet) for packet in packets)


def probe() -> tuple[bool, str | None]:
    encoder = OpusEncoder()
    return encoder.available, encoder.error


OPUS_AVAILABLE, OPUS_ERROR = probe()
