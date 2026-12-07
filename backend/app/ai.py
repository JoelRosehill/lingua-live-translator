from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from typing import Iterator

# Reduce fragmentation when the 11 GB card is shared with desktop apps.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np

from .audio import to_int16
from .config import BASE_DIR, settings
from .gpu import GPU_LOCK

log = logging.getLogger(__name__)


def _prepare_cuda_dlls() -> None:
    """CTranslate2 loads cuBLAS/cuDNN from PATH, not from torch's package dir."""
    if os.name != "nt":
        return
    try:
        import torch

        lib = pathlib.Path(torch.__file__).parent / "lib"
        if lib.is_dir():
            current = os.environ.get("PATH", "")
            if str(lib).lower() not in current.lower():
                os.environ["PATH"] = str(lib) + os.pathsep + current
                log.info("added torch CUDA libs to PATH: %s", lib)
            if hasattr(os, "add_dll_directory"):
                with contextlib.suppress(OSError):
                    os.add_dll_directory(str(lib))
    except Exception:
        log.exception("could not add torch CUDA libs to PATH")


# ─────────────────────────────────────────────────────────────────────
# Speech to text
# ─────────────────────────────────────────────────────────────────────
class WhisperSTT:
    def __init__(self) -> None:
        self.model = None

    def load(self) -> None:
        from faster_whisper import WhisperModel

        log.info("loading Whisper: %s (%s)", settings.whisper_model, settings.whisper_compute)
        self.model = WhisperModel(
            settings.whisper_model,
            device="cuda",
            compute_type=settings.whisper_compute,
        )
        # Warm up so the first real segment does not pay CUDA init.
        silence = np.zeros(16000, dtype=np.float32)
        with GPU_LOCK:
            list(self.model.transcribe(silence, language="lv")[0])

    @staticmethod
    def _prompt(context: str) -> str | None:
        """Orthography hint plus the tail of what was just said.

        The previous words give Whisper the topic, names and sentence state,
        which fixes most errors on short segments ("Smežas", "Mestis").
        """
        context = context.strip()[-settings.whisper_context_chars :]
        if context and " " in context:
            # Start on a word boundary.
            context = context[context.index(" ") + 1 :]
        prompt = " ".join(p for p in (settings.whisper_prompt, context) if p)
        return prompt or None

    def _run(self, pcm: bytes, beam: int, context: str, final: bool = False) -> str:
        if self.model is None:
            raise RuntimeError("Whisper model not loaded")
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        duration = audio.size / 16000
        with GPU_LOCK:
            segments, _info = self.model.transcribe(
                audio,
                language="lv",
                beam_size=beam,
                # Final transcripts retry at a higher temperature if the first
                # decode loops or is low-confidence; partials stay greedy.
                temperature=(0.0, 0.2, 0.4) if final and settings.whisper_fallback else 0.0,
                best_of=3,
                compression_ratio_threshold=2.4,
                vad_filter=False,
                condition_on_previous_text=False,
                without_timestamps=True,
                # A runaway decode once took 6.9 s on a 0.35 s clip and
                # stalled the queue. Real Latvian speech is < 10 tokens/s.
                max_new_tokens=min(200, int(12 * duration) + 12),
                no_speech_threshold=settings.whisper_no_speech_threshold,
                log_prob_threshold=settings.whisper_log_prob_threshold,
                initial_prompt=self._prompt(context),
                hotwords=settings.whisper_hotwords or None,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
        return clean_transcript(text, duration)

    def transcribe(self, pcm: bytes, context: str = "") -> str:
        return self._run(pcm, settings.whisper_beam, context, final=True)

    def transcribe_partial(self, pcm: bytes, context: str = "") -> str:
        """Fast, greedy transcription for the in-progress utterance."""
        return self._run(pcm, 1, context)


# Whisper's well-known filler for silence or noise, in Latvian and English.
_HALLUCINATIONS = (
    "subtitr",
    "titrus",
    "paldies, ka skatījāties",
    "paldies, ka noskatījāties",
    "paldies par skatīšanos",
    "abonē",
    "thanks for watching",
    "thank you for watching",
)


def clean_transcript(text: str, duration: float) -> str:
    """Drop Whisper hallucinations: repeat loops, junk symbols, stock phrases."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    # ‘’’’’’’… or "la la la la la"
    if re.search(r"(.)\1{5,}", text) or re.search(r"\b(\w+)(?:\W+\1\b){3,}", text, re.I):
        log.warning("dropped looping transcript: %.60r", text)
        return ""
    letters = sum(ch.isalpha() for ch in text)
    if letters < max(1, len(text) // 3):
        log.warning("dropped non-text transcript: %.60r", text)
        return ""
    raw = text.encode("utf-8")
    if len(raw) > 40 and len(raw) / len(zlib.compress(raw)) > 2.4:
        log.warning("dropped repetitive transcript: %.60r", text)
        return ""
    words = len(text.split())
    if duration > 0 and words / max(duration, 0.5) > 6.5:
        log.warning("dropped too-fast transcript (%d words in %.1fs)", words, duration)
        return ""
    lowered = text.lower()
    if any(h in lowered for h in _HALLUCINATIONS):
        log.warning("dropped stock hallucination: %.60r", text)
        return ""
    return text


# ─────────────────────────────────────────────────────────────────────
# Translation
# ─────────────────────────────────────────────────────────────────────
class NLLBTranslator:
    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.torch = None
        self.bos_id = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        log.info("loading MT: %s", settings.mt_model)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            settings.mt_model, src_lang="lav_Latn"
        )
        self.model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                settings.mt_model, torch_dtype=torch.float16
            )
            .to("cuda")
            .eval()
        )
        self.bos_id = self.tokenizer.convert_tokens_to_ids("eng_Latn")

    def translate(self, text: str, context: list[tuple[str, str]] | None = None) -> str:
        if not text.strip():
            return ""
        if self.model is None:
            raise RuntimeError("MT model not loaded")

        with GPU_LOCK:
            batch = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=512
            ).to("cuda")
            with self.torch.inference_mode():
                output = self.model.generate(
                    **batch,
                    forced_bos_token_id=self.bos_id,
                    max_new_tokens=256,
                    num_beams=1,
                )
            return self.tokenizer.batch_decode(output, skip_special_tokens=True)[
                0
            ].strip()


class OpusTranslator:
    """Small CPU translation model for provisional captions."""

    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.torch = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        log.info("loading partial MT: %s (cpu)", settings.partial_mt_model)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(settings.partial_mt_model)
        self.model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                settings.partial_mt_model, dtype=torch.float32
            )
            .to("cpu")
            .eval()
        )

    def translate(self, text: str, context: list[tuple[str, str]] | None = None) -> str:
        if not text.strip() or self.model is None:
            return ""
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=256
        )
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=128, num_beams=1
            )
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)[
            0
        ].strip()


class QwenTranslator:
    """Latvian → English with Qwen3-1.7B. Much better than NLLB on Latvian."""

    SYSTEM = (
        "You are a professional Latvian-to-English interpreter. "
        "Translate the user's Latvian text faithfully into natural English. "
        "Latvian 'kad' means 'when'; 'vai' means 'if/whether'. "
        "Output only the English translation, with no explanation."
    )

    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.torch = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        log.info("loading MT: %s", settings.mt_model)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(settings.mt_model)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                settings.mt_model, dtype=torch.float16, device_map="cuda"
            )
            .eval()
        )

    def translate(self, text: str, context: list[tuple[str, str]] | None = None) -> str:
        if not text.strip():
            return ""
        if self.model is None:
            raise RuntimeError("MT model not loaded")

        messages = [
            {"role": "system", "content": self.SYSTEM},
            {"role": "user", "content": text},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")

        with GPU_LOCK:
            with self.torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=96,
                    do_sample=False,
                )
        new_tokens = output[0][inputs.input_ids.shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class OllamaTranslator:
    """Latvian → English with a local Ollama model (TranslateGemma by default).

    The previous segments go in as context, so a sentence the VAD split in
    two still translates as one thought, and names stay consistent.
    """

    TRANSLATEGEMMA = (
        "You are a professional Latvian (lv) to English (en) translator. "
        "Your goal is to accurately convey the meaning and nuances of the "
        "original Latvian text while adhering to English grammar, vocabulary, "
        "and cultural sensitivities.\n"
        "Produce only the English translation, without any additional "
        "explanations or commentary. Please translate the following Latvian "
        "text into English:\n\n\n{text}"
    )

    GENERIC = (
        "You are a professional live interpreter from Latvian into English. "
        "Translate the Latvian text faithfully and completely into natural "
        "English. Keep every clause; do not summarise or add anything. "
        "If the text is an unfinished sentence, translate it as unfinished. "
        "Output only the English translation."
    )

    def __init__(self) -> None:
        self.url = settings.ollama_url.rstrip("/")
        self.model = settings.mt_ollama_model
        self.fallback: OpusTranslator | None = None
        self.ready = False

    # -- server ---------------------------------------------------------
    def _request(self, path: str, body: dict | None = None, timeout: float = 30.0) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            self.url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _alive(self) -> bool:
        try:
            self._request("/api/version", timeout=2)
            return True
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def _start_server(self) -> None:
        exe = settings.ollama_exe or shutil.which("ollama")
        if not exe:
            default = pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Ollama/ollama.exe"
            exe = str(default) if default.is_file() else None
        if not exe:
            raise RuntimeError("Ollama is not running and ollama.exe was not found")
        log.info("starting Ollama: %s serve", exe)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen(
            [exe, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        for _ in range(60):
            if self._alive():
                return
            time.sleep(0.5)
        raise RuntimeError("Ollama did not start")

    def load(self) -> None:
        # CPU safety net: used if Ollama is missing or dies mid-broadcast.
        self.fallback = OpusTranslator()
        self.fallback.load()

        log.info("loading MT (ollama): %s", self.model)
        try:
            if not self._alive():
                self._start_server()
            names = {m.get("name") for m in self._request("/api/tags").get("models", [])}
            if self.model not in names and f"{self.model}:latest" not in names:
                log.info("pulling %s (first start only)", self.model)
                self._request("/api/pull", {"model": self.model, "stream": False}, timeout=3600)
            # Load into VRAM and keep it there. The first load reads ~3 GB.
            self._generate("Labdien.", [], timeout=300)
            self.ready = True
        except Exception:
            log.exception("Ollama MT unavailable; translating with %s", settings.partial_mt_model)

    def unload(self) -> None:
        """Free the model's VRAM; the Ollama server itself keeps running."""
        if not self.ready:
            return
        try:
            self._request("/api/generate", {"model": self.model, "keep_alive": 0}, timeout=5)
            log.info("unloaded %s from VRAM", self.model)
        except Exception:
            log.warning("could not unload %s", self.model)

    # -- prompt ---------------------------------------------------------
    def _context_block(self, context: list[tuple[str, str]]) -> str:
        lines = []
        if settings.mt_domain:
            lines.append(f"Setting: {settings.mt_domain}.")
        if settings.mt_glossary:
            terms = [t.strip() for t in settings.mt_glossary.split(";") if "=" in t]
            if terms:
                lines.append("Always use these translations: " + "; ".join(terms) + ".")
        if context:
            lines.append("What the speaker said just before (already translated):")
            for lv, en in context:
                lines.append(f"LV: {lv}\nEN: {en}")
        return "\n".join(lines)

    def _messages(self, text: str, context: list[tuple[str, str]]) -> list[dict]:
        block = self._context_block(context)
        if "translategemma" in self.model:
            # TranslateGemma is tuned on one fixed prompt; context goes in a
            # separate earlier turn so the instruction itself stays intact.
            messages = []
            if block:
                messages += [
                    {"role": "user", "content": block + "\n\nUse this only as context."},
                    {"role": "assistant", "content": "Understood."},
                ]
            messages.append({"role": "user", "content": self.TRANSLATEGEMMA.format(text=text)})
            return messages
        system = self.GENERIC + ("\n\n" + block if block else "")
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Translate into English:\n{text}"},
        ]

    def _generate(
        self, text: str, context: list[tuple[str, str]], timeout: float | None = None
    ) -> str:
        body = {
            "model": self.model,
            "messages": self._messages(text, context),
            "stream": False,
            "think": False,
            "keep_alive": -1,
            "options": {
                "temperature": 0,
                "seed": 0,
                "num_ctx": 2048,
                "num_predict": min(256, 3 * len(text.split()) + 24),
            },
        }
        out = self._request("/api/chat", body, timeout=timeout or settings.mt_timeout_s)
        return _clean_translation(out.get("message", {}).get("content", ""))

    def translate(self, text: str, context: list[tuple[str, str]] | None = None) -> str:
        if not text.strip():
            return ""
        if not self.ready:
            return self.fallback.translate(text) if self.fallback else ""
        context = list(context or [])[-settings.mt_context_segments :] if settings.mt_context_segments > 0 else []
        try:
            en = self._generate(text, context)
            if en and len(en) < 4 * len(text) + 40:
                return en
            log.warning("MT output rejected: %.80r", en)
        except Exception:
            log.exception("Ollama MT failed; using fallback")
        return self.fallback.translate(text) if self.fallback else ""


def _clean_translation(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^(english|en|translation)\s*:\s*", "", text, flags=re.I)
    # Models sometimes echo the context format; keep the first EN line only.
    if "\nLV:" in text or "\nEN:" in text:
        text = text.split("\n")[0]
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'“”":
        text = text[1:-1].strip()
    # "Jesus ' name" → "Jesus' name"
    text = re.sub(r"\s+'\s", "' ", text)
    return text


# ─────────────────────────────────────────────────────────────────────
# Text to speech
# ─────────────────────────────────────────────────────────────────────
class KokoroTTS:
    """82M English TTS. After a warm-up it runs ~20–30× real time."""

    def __init__(self) -> None:
        self.pipe = None
        self.voice = settings.tts_voice

    def load(self) -> None:
        from kokoro import KPipeline

        log.info("loading TTS (Kokoro): %s", self.voice)
        self.pipe = KPipeline(lang_code="a", device="cuda")
        # Warm up phonemizer, model and CUDA kernels.
        list(self.pipe("Hello.", voice=self.voice))

    def stream(
        self, text: str, speed: float = 1.0
    ) -> Iterator[tuple[np.ndarray, int]]:
        if self.pipe is None:
            raise RuntimeError("Kokoro model not loaded")
        speed = max(0.8, min(1.4, float(speed)))
        with GPU_LOCK:
            for _gs, _ps, audio in self.pipe(
                text, voice=self.voice, speed=speed
            ):
                arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else audio
                yield to_int16(arr), 24000


class QwenTTS:
    def __init__(self) -> None:
        self.model = None
        self.backend = ""
        self.model_id = settings.tts_model
        self.speaker = settings.tts_speaker
        self.dtype_name = settings.tts_dtype

    def load(self) -> None:
        import torch

        dtype = getattr(torch, self.dtype_name, torch.bfloat16)
        try:
            from faster_qwen3_tts import FasterQwen3TTS

            log.info("loading TTS (faster): %s (%s)", self.model_id, dtype)
            last_error: TypeError | None = None
            for kwargs in ({"dtype": dtype}, {"torch_dtype": dtype}, {}):
                try:
                    self.model = FasterQwen3TTS.from_pretrained(
                        self.model_id, **kwargs
                    )
                    break
                except TypeError as exc:
                    last_error = exc
            if self.model is None:
                raise last_error or RuntimeError("could not load faster-qwen3-tts")
            self.backend = "faster"
        except ImportError:
            from qwen_tts import Qwen3TTSModel

            log.info("loading TTS (upstream): %s (%s)", self.model_id, dtype)
            self.model = Qwen3TTSModel.from_pretrained(
                self.model_id,
                device_map="cuda:0",
                dtype=dtype,
            )
            self.backend = "upstream"

        self._normalise_speaker()

    def _normalise_speaker(self) -> None:
        getter = getattr(self.model, "get_supported_speakers", None)
        if not getter:
            return
        try:
            speakers = list(getter())
        except Exception:
            return
        if not speakers:
            return
        if self.speaker in speakers:
            return
        lowered = {s.lower(): s for s in speakers}
        if self.speaker.lower() in lowered:
            self.speaker = lowered[self.speaker.lower()]
            return
        self.speaker = speakers[0]
        log.warning("TTS speaker not found; using %s", self.speaker)

    def stream(
        self, text: str, speed: float = 1.0
    ) -> Iterator[tuple[np.ndarray, int]]:
        if self.model is None:
            raise RuntimeError("TTS model not loaded")

        if self.backend == "upstream":
            with GPU_LOCK:
                wavs, sr = self.model.generate_custom_voice(
                    text=text,
                    language="English",
                    speaker=self.speaker,
                    instruct=settings.tts_instruct,
                )
            yield to_int16(wavs[0]), int(sr)
            return

        stream_fn = getattr(self.model, "generate_custom_voice_streaming", None)
        if stream_fn is not None:
            with GPU_LOCK:
                try:
                    result = stream_fn(
                        text=text,
                        language="English",
                        speaker=self.speaker,
                        instruct=settings.tts_instruct,
                        chunk_size=settings.tts_chunk_size,
                    )
                except TypeError:
                    result = stream_fn(
                        text=text,
                        language="English",
                        speaker=self.speaker,
                        instruct=settings.tts_instruct,
                    )
                for item in result:
                    yield self._unpack(item)
            return

        fn = getattr(self.model, "generate_custom_voice", None)
        if fn is None:
            raise RuntimeError("faster-qwen3-tts exposes no custom-voice method")

        with GPU_LOCK:
            try:
                result = fn(
                    text=text,
                    language="English",
                    speaker=self.speaker,
                    instruct=settings.tts_instruct,
                )
            except TypeError:
                result = fn(
                    text=text,
                    language="English",
                    speaker=self.speaker,
                )

        if isinstance(result, tuple) and len(result) == 2:
            wavs, sr = result
        else:
            wavs, sr = result, 24000
        wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        yield to_int16(wav), int(sr)

    @staticmethod
    def _unpack(item) -> tuple[np.ndarray, int]:
        # faster-qwen3-tts yields (chunk, sr, timing) or (chunk, sr)
        if isinstance(item, tuple) and len(item) >= 2:
            return to_int16(item[0]), int(item[1])
        return to_int16(item), 24000


class QwenCloneTTS(QwenTTS):
    """Qwen3-TTS Base: speaks English in the voice of a short reference clip.

    Needs a clean recording of the voice (5-15 s) and its exact transcript.
    Only clone voices you own or have permission to use.
    """

    def __init__(self) -> None:
        super().__init__()
        self.model_id = settings.tts_clone_model
        self.dtype_name = settings.tts_clone_dtype
        self.ref_audio = ""
        self.ref_text = ""
        self.xvec_only = False

    def _normalise_speaker(self) -> None:
        return  # the Base model has no preset speakers

    def _resolve_voice(self) -> None:
        ref = settings.tts_voice_ref.strip()
        if not ref:
            raise RuntimeError(
                "TTS_BACKEND=clone needs TTS_VOICE_REF (see scripts/make_voice.py)"
            )
        path = pathlib.Path(ref)
        if not path.is_absolute():
            path = BASE_DIR / path
        if not path.is_file():
            raise RuntimeError(f"voice reference not found: {path}")

        text = settings.tts_voice_ref_text.strip()
        sidecar = path.with_suffix(".txt")
        if not text and sidecar.is_file():
            text = sidecar.read_text(encoding="utf-8").strip()

        self.ref_audio = str(path)
        self.ref_text = text
        self.xvec_only = settings.tts_clone_xvec_only or not text
        if not text:
            log.warning(
                "no transcript for %s; cloning voice colour only (lower similarity)",
                path.name,
            )

    def load(self) -> None:
        self._resolve_voice()
        log.info("voice clone: %s (%s)", pathlib.Path(self.ref_audio).name, self.model_id)
        super().load()
        # Encode the reference once and build the CUDA graphs now, so the
        # first real sentence is not slow.
        for _chunk in self.stream("Hello, this is a short test of the voice."):
            pass

    @staticmethod
    def _token_budget(text: str) -> int:
        # The codec runs at 12 Hz and speech is ~14 characters a second, so
        # about 0.8 tokens per character. Allow ~1.4x that. Without a limit a
        # missed end-of-speech token runs for 2048 steps (~3 minutes) while
        # holding the GPU lock.
        return min(600, 12 + int(len(text) * settings.tts_clone_tokens_per_char))

    def stream(
        self, text: str, speed: float = 1.0
    ) -> Iterator[tuple[np.ndarray, int]]:
        # `speed` is ignored: the codec model has no tempo control.
        if self.model is None:
            raise RuntimeError("TTS model not loaded")

        if self.backend == "upstream":
            with GPU_LOCK:
                wavs, sr = self.model.generate_voice_clone(
                    text=text,
                    language="English",
                    ref_audio=self.ref_audio,
                    ref_text=self.ref_text,
                    x_vector_only_mode=self.xvec_only,
                )
            yield to_int16(wavs[0]), int(sr)
            return

        with GPU_LOCK:
            for item in self.model.generate_voice_clone_streaming(
                text=text,
                language="English",
                ref_audio=self.ref_audio,
                ref_text=self.ref_text,
                xvec_only=self.xvec_only,
                max_new_tokens=self._token_budget(text),
                chunk_size=settings.tts_clone_chunk_size,
                temperature=settings.tts_temperature,
                top_k=settings.tts_top_k,
                repetition_penalty=settings.tts_repetition_penalty,
            ):
                pcm, rate = self._unpack(item)
                # The codec decoder peaks at full scale; leave headroom so the
                # Opus encoder does not overshoot into clipping.
                yield (pcm.astype(np.float32) * 0.85).astype(np.int16), rate


# ─────────────────────────────────────────────────────────────────────
# Mock models
# ─────────────────────────────────────────────────────────────────────
class MockSTT:
    def load(self) -> None:
        log.info("mock STT enabled")

    def transcribe(self, pcm: bytes, context: str = "") -> str:
        return "Labdien, kā jums klājas?"


class MockMT:
    def load(self) -> None:
        pass

    def translate(self, text: str, context: list[tuple[str, str]] | None = None) -> str:
        return "Good afternoon, how are you?"


class MockTTS:
    def load(self) -> None:
        pass

    def stream(
        self, text: str, speed: float = 1.0
    ) -> Iterator[tuple[np.ndarray, int]]:
        sr = 24000
        duration = max(0.8, min(6.0, 0.08 * len(text))) / max(0.5, speed)
        t = np.arange(int(sr * duration)) / sr
        wave = (0.15 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
        step = sr // 4
        for i in range(0, len(wave), step):
            yield wave[i : i + step], sr


# ─────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────
class Pipeline:
    def __init__(self) -> None:
        if settings.mock_ai:
            self.stt = MockSTT()
            self.mt = MockMT()
            self.tts = MockTTS()
        else:
            self.stt = WhisperSTT()
            backend = settings.mt_backend.strip().lower()
            if backend == "ollama":
                self.mt = OllamaTranslator()
            elif backend == "nllb":
                self.mt = NLLBTranslator()
            elif backend == "opus":
                self.mt = OpusTranslator()
            else:
                self.mt = QwenTranslator()
            tts_backend = settings.tts_backend.strip().lower()
            if tts_backend == "clone":
                self.tts = QwenCloneTTS()
            elif tts_backend == "qwen":
                self.tts = QwenTTS()
            else:
                self.tts = KokoroTTS()
        self.loaded = False
        self.load_error: str | None = None
        self.tts_error: str | None = None
        self.partial_mt = None

    @staticmethod
    def _free_cuda() -> None:
        try:
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _log_vram() -> None:
        try:
            import torch

            free, total = torch.cuda.mem_get_info()
            log.info("VRAM free after load: %.1f of %.1f GB", free / 1e9, total / 1e9)
            if free < 0.8e9:
                log.warning(
                    "less than 0.8 GB VRAM free: Ollama may spill the translation "
                    "model to the CPU and slow down. Use TTS_CLONE_MODEL 0.6B or "
                    "MT_BACKEND=opus."
                )
        except Exception:
            pass

    def tts_status(self) -> dict:
        return {
            "backend": type(self.tts).__name__,
            "voice_ref": getattr(self.tts, "ref_audio", None) or None,
            "error": self.tts_error,
        }

    def close(self) -> None:
        unload = getattr(self.mt, "unload", None)
        if unload is not None:
            unload()

    def mt_status(self) -> dict:
        return {
            "backend": type(self.mt).__name__,
            "model": getattr(self.mt, "model", None) if isinstance(self.mt, OllamaTranslator) else settings.mt_model,
            "ready": getattr(self.mt, "ready", self.loaded),
        }

    def load(self) -> None:
        started = time.perf_counter()
        _prepare_cuda_dlls()
        try:
            # Load the largest model first while VRAM is unfragmented.
            try:
                self.tts.load()
            except Exception as exc:
                if not isinstance(self.tts, QwenCloneTTS):
                    raise
                # No reference, missing weights or out of VRAM: keep the
                # broadcast working with the stock voice and say why.
                self.tts_error = f"{type(exc).__name__}: {exc}"
                log.exception("voice-clone TTS failed to load; falling back to Kokoro")
                self.tts = KokoroTTS()
                self._free_cuda()
                self.tts.load()
            self.stt.load()
            self.mt.load()
            if not settings.mock_ai and settings.partial_enabled:
                try:
                    if isinstance(self.mt, OpusTranslator):
                        self.partial_mt = self.mt
                    elif getattr(self.mt, "fallback", None) is not None:
                        self.partial_mt = self.mt.fallback
                    else:
                        self.partial_mt = OpusTranslator()
                        self.partial_mt.load()
                except Exception:
                    log.exception("partial MT failed; falling back to the main MT")
            self._log_vram()
            self.loaded = True
            log.info("pipeline loaded in %.1fs", time.perf_counter() - started)
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.exception("pipeline load failed")
            raise
