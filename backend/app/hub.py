from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from dataclasses import dataclass, field

from fastapi import WebSocket

from .ai import Pipeline
from .config import settings
from .opus_codec import OPUS_AVAILABLE, OpusEncoder
from .pipeline_runner import MicPipeline

log = logging.getLogger(__name__)


@dataclass(eq=False)
class Listener:
    ws: WebSocket
    queue: asyncio.Queue = field(
        default_factory=lambda: asyncio.Queue(maxsize=600)
    )
    task: asyncio.Task | None = None
    dropped: int = 0
    closed: bool = False
    codec: str = "pcm"

    def start(self) -> None:
        if self.task is None:
            self.task = asyncio.create_task(self.run())

    async def run(self) -> None:
        try:
            while not self.closed:
                kind, payload = await self.queue.get()
                if self.closed:
                    break
                if kind == "audio":
                    await self.ws.send_bytes(payload)
                else:
                    await self.ws.send_text(payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.closed = True

    def offer_audio(self, chunk: bytes) -> None:
        if self.closed:
            return
        if self.queue.full():
            while not self.queue.empty():
                with contextlib.suppress(asyncio.QueueEmpty):
                    self.queue.get_nowait()
            self.dropped += 1
            with contextlib.suppress(asyncio.QueueFull):
                self.queue.put_nowait(
                    ("text", json.dumps({"type": "gap", "reason": "slow-client"}))
                )
        with contextlib.suppress(asyncio.QueueFull):
            self.queue.put_nowait(("audio", chunk))

    def offer_text(self, payload: str) -> None:
        if self.closed or self.queue.full():
            return
        with contextlib.suppress(asyncio.QueueFull):
            self.queue.put_nowait(("text", payload))


class BroadcastHub:
    """One microphone, one open listener stream. No rooms, no codes."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self.mic_ws: WebSocket | None = None
        self.mic: MicPipeline | None = None
        self.listeners: set[Listener] = set()
        self.opus: OpusEncoder | None = OpusEncoder() if OPUS_AVAILABLE else None
        self.started_at: float | None = None
        self._lock = asyncio.Lock()

    def _audio_cb(self):
        def callback(chunk: bytes) -> None:
            opus_listeners = [l for l in self.listeners if l.codec == "opus"]
            packet: bytes | None = None
            if opus_listeners and self.opus is not None:
                try:
                    packet = self.opus.encode(chunk)
                except Exception:
                    log.exception("Opus encode failed; falling back to PCM")
                    self.opus = None
                    for listener in opus_listeners:
                        listener.codec = "pcm"
                        listener.offer_text('{"type":"codec","value":"pcm"}')

            for listener in self.listeners:
                if listener.codec == "opus" and packet is not None:
                    listener.offer_audio(packet)
                else:
                    listener.offer_audio(chunk)

        return callback

    def _caption_cb(self):
        def callback(payload: dict) -> None:
            message = json.dumps(payload, ensure_ascii=False)
            for listener in self.listeners:
                listener.offer_text(message)

        return callback

    def _partial_cb(self):
        def callback(payload: dict) -> None:
            message = json.dumps(payload, ensure_ascii=False)
            for listener in self.listeners:
                listener.offer_text(message)

        return callback

    async def _broadcast_state(self, status: str) -> None:
        for listener in list(self.listeners):
            message = json.dumps(
                {
                    "type": "state",
                    "status": status,
                    "sample_rate": settings.audio_out_rate,
                    "codec": listener.codec,
                }
            )
            listener.offer_text(message)

    async def attach_mic(self, ws: WebSocket) -> MicPipeline:
        if not self.pipeline.loaded:
            raise RuntimeError(self.pipeline.load_error or "AI pipeline is not loaded")

        async with self._lock:
            if self.mic_ws is not None:
                raise RuntimeError("the microphone is already live")
            self.mic_ws = ws
            mic = MicPipeline(
                pipeline=self.pipeline,
                on_audio=self._audio_cb(),
                on_caption=self._caption_cb(),
                on_partial=self._partial_cb(),
            )
            self.mic = mic
            self.started_at = time.time()
            await mic.start()

        await self._broadcast_state("live")
        log.info("microphone live (session=%s)", mic.session_id)
        return mic

    async def detach_mic(self, ws: WebSocket) -> None:
        async with self._lock:
            if self.mic_ws is not ws:
                return
            self.mic_ws = None
            mic = self.mic
            self.mic = None
            self.started_at = None
        if mic is not None:
            await mic.stop()
            log.info("microphone stopped (session=%s)", mic.session_id)
        await self._broadcast_state("waiting")

    async def attach_listener(self, ws: WebSocket, codec: str = "pcm") -> Listener:
        async with self._lock:
            if len(self.listeners) >= settings.max_listeners:
                raise RuntimeError("the stream is full")
            use_opus = codec == "opus" and OPUS_AVAILABLE and self.opus is not None
            listener = Listener(ws=ws, codec="opus" if use_opus else "pcm")
            self.listeners.add(listener)
        log.info("listener attached (count=%s)", len(self.listeners))
        return listener

    async def detach_listener(self, listener: Listener) -> None:
        async with self._lock:
            self.listeners.discard(listener)
        listener.closed = True
        if listener.task is not None:
            listener.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await listener.task
        log.info("listener detached (count=%s)", len(self.listeners))

    async def close_all(self) -> None:
        async with self._lock:
            mic = self.mic
            mic_ws = self.mic_ws
            self.mic = None
            self.mic_ws = None
            self.started_at = None
            listeners = list(self.listeners)
            self.listeners.clear()

        if mic is not None:
            with contextlib.suppress(Exception):
                await mic.stop()

        if mic_ws is not None:
            with contextlib.suppress(Exception):
                await mic_ws.close(code=4000, reason="broadcast ended")

        for listener in listeners:
            listener.closed = True
            if listener.task is not None:
                listener.task.cancel()
        for listener in listeners:
            if listener.task is not None:
                with contextlib.suppress(asyncio.CancelledError):
                    await listener.task
            with contextlib.suppress(Exception):
                await listener.ws.close(code=4000, reason="broadcast ended")

        log.info("broadcast closed")

    def snapshot(self) -> dict:
        mic = self.mic
        codec = "pcm"
        if any(listener.codec == "opus" for listener in self.listeners):
            codec = "opus"
        elif OPUS_AVAILABLE:
            codec = "opus"

        return {
            "live": self.mic_ws is not None,
            "listeners": len(self.listeners),
            "segments": mic.seg_no if mic else 0,
            "dropped": mic.dropped if mic else 0,
            "started_at": self.started_at,
            "session": mic.session_id if mic else None,
            "codec": codec,
        }
