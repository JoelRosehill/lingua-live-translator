from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .ai import Pipeline
from .audio import resample_int16
from .config import settings
from .recording import SessionRecorder
from .vad import Segment, VADSegmenter

log = logging.getLogger(__name__)

AUDIO_RATE = 16000  # microphone input
OUT_RATE = settings.audio_out_rate  # audio sent to listeners
OUT_FRAME = OUT_RATE // 50  # 20 ms


def _norm_word(word: str) -> str:
    return word.strip(".,!?;:—–\"'()[]").lower()


def _same_words(left: list[str], right: list[str]) -> bool:
    return len(left) == len(right) and all(
        _norm_word(a) == _norm_word(b) for a, b in zip(left, right)
    )


@dataclass
class UtteranceState:
    """What has already been spoken for the utterance in progress."""

    started_at: float
    spoken_lv: list[str] = field(default_factory=list)
    audio_s: float = 0.0
    final_speak: bool = True
    enqueued_at: float = 0.0


class PcmChunker:
    """Resample TTS output to the listener rate and emit fixed 20 ms frames."""

    def __init__(self, on_chunk: Callable[[bytes], None]) -> None:
        self.on_chunk = on_chunk
        self.buf = np.zeros(0, dtype=np.int16)

    async def push(self, samples, sr: int) -> None:
        pcm = resample_int16(np.asarray(samples), sr, OUT_RATE)
        if pcm.size:
            self.buf = (
                np.concatenate([self.buf, pcm]) if self.buf.size else pcm
            )
        while self.buf.size >= OUT_FRAME:
            chunk = self.buf[:OUT_FRAME]
            self.buf = self.buf[OUT_FRAME:]
            self.on_chunk(chunk.tobytes())
            # Let the per-listener sender tasks drain between frames. Without
            # this, a 3 s TTS burst overflows the queue and the listener loses
            # the beginning of the sentence.
            await asyncio.sleep(0)

    async def flush(self) -> None:
        if self.buf.size:
            pad = np.zeros(OUT_FRAME - self.buf.size, dtype=np.int16)
            self.on_chunk(np.concatenate([self.buf, pad]).tobytes())
            self.buf = np.zeros(0, dtype=np.int16)
            await asyncio.sleep(0)


class MicPipeline:
    """One microphone stream → VAD → STT → MT → TTS → listener fan-out."""

    def __init__(
        self,
        pipeline: Pipeline,
        on_audio: Callable[[bytes], None],
        on_caption: Callable[[dict], None],
        on_partial: Callable[[dict], None],
    ) -> None:
        self.pipeline = pipeline
        self.on_audio = on_audio
        self.on_caption = on_caption
        self.on_partial = on_partial

        self.recorder = SessionRecorder()
        self.session_id = self.recorder.session_id
        self.vad = VADSegmenter()
        self.queue: asyncio.Queue[tuple[Segment, UtteranceState] | None] = (
            asyncio.Queue(maxsize=settings.max_pending_segments)
        )
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
        # Provisional captions get their own worker so they never queue ahead
        # of the final transcription on the main GPU thread.
        self.partial_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="partial"
        )
        self.chunker = PcmChunker(on_audio)
        self.seg_no = 0
        self.dropped = 0
        self.started_at = time.time()
        self.last_segment_at: float | None = None
        self._task: asyncio.Task | None = None
        self._partial_task: asyncio.Task | None = None
        self._last_partial = ""
        self._closed = False

        # Live interpretation: speak the stable part of the provisional
        # transcript while the speaker keeps talking.
        self._tts_lock = asyncio.Lock()
        self._live_state: UtteranceState | None = None
        self._tail_tasks: set[asyncio.Task] = set()
        self._final_busy = False
        self._utterance_id = 0

        # Committed (lv, en) pairs: Whisper and the translator both see the
        # recent past, so split sentences and names stay coherent.
        self._history: deque[tuple[str, str]] = deque(maxlen=8)
        # True while the final STT/MT of a segment runs. Provisional captions
        # wait, so they never hold the GPU lock ahead of the real caption.
        self._final_stage = False

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run())
        if settings.partial_enabled:
            self._partial_task = asyncio.create_task(self._partial_loop())

    def feed(self, pcm: bytes) -> None:
        if self._closed or not pcm:
            return
        self.recorder.write_mic(pcm)
        segment = self.vad.push(pcm)
        if segment is not None:
            self._enqueue(segment)

    def _stt_context(self) -> str:
        return " ".join(lv for lv, _en in self._history)

    def _mt_context(self) -> list[tuple[str, str]]:
        return list(self._history)

    def _enqueue(self, segment: Segment) -> None:
        self._utterance_id += 1
        state = self._live_state
        last_lv = self._last_partial
        self._live_state = None

        if state is not None and state.spoken_lv:
            # The live path already spoke part of this utterance. Speak the
            # leftover from the last provisional transcript right away so the
            # tail is not lost, and let the final caption only fix the text.
            state.final_speak = False
            tail = self._tail_lv(last_lv, state)
            if tail:
                task = asyncio.create_task(
                    self._speak_tail(tail, state, segment.t1)
                )
                self._tail_tasks.add(task)
                task.add_done_callback(self._tail_tasks.discard)
        else:
            if state is None:
                state = UtteranceState(started_at=time.monotonic())
            state.final_speak = True

        if self.queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self.queue.get_nowait()
                self.dropped += 1
                log.warning(
                    "segment queue full; dropped oldest (session=%s)",
                    self.session_id,
                )
        state.enqueued_at = time.monotonic()
        self.queue.put_nowait((segment, state))

    async def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._partial_task is not None:
            self._partial_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._partial_task
        self.on_partial({"type": "partial", "lv": "", "en": ""})
        tail = self.vad.flush()
        if tail is not None:
            self._enqueue(tail)
        try:
            self.queue.put_nowait(None)
        except asyncio.QueueFull:
            if self._task:
                self._task.cancel()

        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

        for task in list(self._tail_tasks):
            with contextlib.suppress(Exception):
                await task

        await self.chunker.flush()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.partial_pool.shutdown(wait=False, cancel_futures=True)
        self.recorder.close()

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            item = await self.queue.get()
            if item is None:
                break
            segment, live = item
            # While a final sentence is being spoken, hold back live audio for
            # the next utterance so the listener hears them in order.
            self._final_busy = live.final_speak
            try:
                await self._process(segment, live, loop)
            finally:
                self._final_busy = False

    async def _process(
        self, segment: Segment, live: UtteranceState, loop: asyncio.AbstractEventLoop
    ) -> None:
        self.seg_no += 1
        seg_no = self.seg_no
        self.last_segment_at = time.time()
        dequeued = time.monotonic()

        started = time.perf_counter()
        self._final_stage = True
        try:
            try:
                lv = await loop.run_in_executor(
                    self.pool,
                    self.pipeline.stt.transcribe,
                    segment.pcm,
                    self._stt_context(),
                )
            except Exception:
                log.exception(
                    "STT failed (session=%s seg=%s)", self.session_id, seg_no
                )
                return
            if not lv:
                return
            stt_done = time.perf_counter()

            try:
                en = await loop.run_in_executor(
                    self.pool,
                    self.pipeline.mt.translate,
                    lv,
                    self._mt_context(),
                )
            except Exception:
                log.exception(
                    "MT failed (session=%s seg=%s)", self.session_id, seg_no
                )
                return
            if not en:
                en = lv
            mt_done = time.perf_counter()
        finally:
            self._final_stage = False
        self._history.append((lv, en))

        self._last_partial = ""
        self.on_caption(
            {
                "type": "caption",
                "seg": seg_no,
                "t0": round(segment.t0, 2),
                "t1": round(segment.t1, 2),
                "lv": lv,
                "en": en,
                "stt_ms": round((stt_done - started) * 1000, 1),
                "mt_ms": round((mt_done - stt_done) * 1000, 1),
            }
        )

        audio_s = 0.0
        first_audio_at: float | None = None
        # Behind schedule (queued segments, long wait)? Speak a little faster.
        waited = dequeued - live.enqueued_at
        backlog = waited + 1.5 * self.queue.qsize()
        speed = max(1.0, min(settings.tts_catchup_max_speed, 1.0 + 0.08 * backlog))
        if live.final_speak:
            try:
                self.recorder.pad_tts_to(segment.t0)
                async with self._tts_lock:
                    async for chunk, sr in self._stream_tts(en, speed):
                        if first_audio_at is None:
                            first_audio_at = time.monotonic()
                        audio_s += len(chunk) / sr
                        self.recorder.write_tts(chunk, sr)
                        await self.chunker.push(chunk, sr)
            except Exception:
                log.exception(
                    "TTS failed (session=%s seg=%s)", self.session_id, seg_no
                )
        tts_done = time.perf_counter()

        self.recorder.write_transcript(
            {
                "seg": seg_no,
                "t0": round(segment.t0, 2),
                "t1": round(segment.t1, 2),
                "lv": lv,
                "en": en,
                "stt_ms": round((stt_done - started) * 1000, 1),
                "mt_ms": round((mt_done - stt_done) * 1000, 1),
                "tts_ms": round((tts_done - mt_done) * 1000, 1),
                "tts_speed": round(speed, 2),
                "queue_ms": round((dequeued - live.enqueued_at) * 1000, 1),
                "first_audio_ms": (
                    round((first_audio_at - live.enqueued_at) * 1000, 1)
                    if first_audio_at is not None
                    else None
                ),
                "audio_s": round(audio_s + live.audio_s, 2),
                "live_audio_s": round(live.audio_s, 2),
            }
        )

    async def _partial_loop(self) -> None:
        """Emit provisional captions while the speaker is still talking."""
        loop = asyncio.get_running_loop()
        min_bytes = int(settings.partial_min_s * 16000) * 2
        delay = settings.partial_first_ms / 1000.0  # first caption arrives quickly

        while not self._closed:
            await asyncio.sleep(delay)
            delay = settings.partial_interval_ms / 1000.0
            if self._closed or not self.vad.in_speech or self._final_stage:
                continue
            pcm = self.vad.current_pcm()
            if len(pcm) < min_bytes:
                continue
            utterance_id = self._utterance_id

            try:
                lv = await loop.run_in_executor(
                    self.partial_pool,
                    self.pipeline.stt.transcribe_partial,
                    pcm,
                    self._stt_context(),
                )
            except Exception:
                log.exception("partial STT failed")
                continue

            # The utterance may have ended while Whisper was running.
            if not lv or not self.vad.in_speech or lv == self._last_partial:
                continue

            try:
                translator = self.pipeline.partial_mt or self.pipeline.mt
                en = await loop.run_in_executor(
                    self.partial_pool, translator.translate, lv
                )
            except Exception:
                log.exception("partial MT failed")
                continue

            if utterance_id != self._utterance_id:
                # The utterance ended while this partial was in flight.
                continue

            if en:
                self._last_partial = lv
                self.on_partial({"type": "partial", "lv": lv, "en": en})
                if settings.live_tts_enabled:
                    await self._speak_live(lv)

    async def _speak_live(self, lv: str) -> None:
        """Translate and speak the Latvian words that are new since last time."""
        if not lv or not self.vad.in_speech or self._final_busy:
            return
        state = self._live_state
        if state is None:
            # Align the pace measurement with when this utterance began.
            elapsed = len(self.vad.current_pcm()) / 2 / AUDIO_RATE
            state = UtteranceState(started_at=time.monotonic() - elapsed)
            self._live_state = state

        words = lv.split()
        spoken = state.spoken_lv
        agreed = 0
        while (
            agreed < len(spoken)
            and agreed < len(words)
            and _norm_word(spoken[agreed]) == _norm_word(words[agreed])
        ):
            agreed += 1

        if agreed < len(spoken):
            # Whisper rewrote the transcript. Rewind only a little; a large
            # rewrite would repeat audio the listener already heard.
            if len(spoken) - agreed > 3:
                return
            state.spoken_lv = spoken[:agreed]

        end = len(words) - 1  # the final word can still change
        new_words = words[agreed:end]
        if len(new_words) < settings.live_tts_min_words:
            return

        text = " ".join(new_words)
        try:
            translator = self.pipeline.partial_mt or self.pipeline.mt
            en = await asyncio.get_running_loop().run_in_executor(
                self.partial_pool, translator.translate, text
            )
        except Exception:
            log.exception("live MT failed")
            return
        if not en:
            return

        state.spoken_lv = words[:end]
        await self._speak_text(
            en, state, speed=self._live_speed(state), live=True
        )

    def _live_speed(self, state: UtteranceState) -> float:
        """Speak faster when the generated audio is falling behind the voice."""
        elapsed = max(0.5, time.monotonic() - state.started_at)
        backlog = state.audio_s - elapsed
        return max(1.0, min(settings.live_tts_max_speed, 1.0 + backlog * 0.15))

    @staticmethod
    def _tail_lv(last_lv: str, state: UtteranceState) -> str:
        if not last_lv:
            return ""
        words = last_lv.split()
        spoken = state.spoken_lv
        if len(words) <= len(spoken):
            return ""
        if not _same_words(words[: len(spoken)], spoken):
            return ""
        return " ".join(words[len(spoken):])

    async def _speak_tail(
        self, lv_tail: str, state: UtteranceState, pad_to: float
    ) -> None:
        try:
            translator = self.pipeline.partial_mt or self.pipeline.mt
            en = await asyncio.get_running_loop().run_in_executor(
                self.partial_pool, translator.translate, lv_tail
            )
        except Exception:
            log.exception("tail MT failed")
            return
        if en:
            await self._speak_text(en, state, pad_to=pad_to, live=True)

    async def _speak_text(
        self,
        text: str,
        state: UtteranceState,
        speed: float = 1.0,
        pad_to: float | None = None,
        live: bool = False,
    ) -> None:
        if not text.strip():
            return
        try:
            async with self._tts_lock:
                self.recorder.pad_tts_to(
                    self.vad.current_time if pad_to is None else pad_to
                )
                if live:
                    self.on_partial({"type": "speaking", "en": text})
                async for chunk, sr in self._stream_tts(text, speed):
                    state.audio_s += len(chunk) / sr
                    self.recorder.write_tts(chunk, sr)
                    await self.chunker.push(chunk, sr)
        except Exception:
            log.exception("live TTS failed (session=%s)", self.session_id)

    async def _stream_tts(self, text: str, speed: float = 1.0):
        # Keep all model calls on the same executor thread. Qwen3-TTS uses
        # CUDA graphs, and replaying them from a different Python thread is
        # significantly slower.
        # Chunks are handed to the event loop as they are generated, so the
        # first sentence is audible before the rest has been synthesised.
        loop = asyncio.get_running_loop()
        out: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        done = object()

        def put(item) -> None:
            with contextlib.suppress(RuntimeError):  # loop already closed
                loop.call_soon_threadsafe(out.put_nowait, item)

        def produce() -> None:
            gen = None
            try:
                gen = self.pipeline.tts.stream(text, speed)
                for item in gen:
                    if stop.is_set():
                        break
                    put(item)
            except Exception as exc:
                put(exc)
            finally:
                if gen is not None and hasattr(gen, "close"):
                    with contextlib.suppress(Exception):
                        gen.close()
                put(done)

        self.pool.submit(produce)
        try:
            while True:
                item = await out.get()
                if item is done:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()
