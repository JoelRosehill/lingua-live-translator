"""One lock for all GPU models.

A single 11 GB card cannot run Whisper, NLLB and Qwen3-TTS concurrently without
contention. Every model call takes this lock; the worker stays predictable.
"""

from __future__ import annotations

import threading

GPU_LOCK = threading.Lock()
