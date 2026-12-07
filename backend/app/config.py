from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = "latvian-live-translator"
    app_secret: str = "change-me"
    admin_key: str = "change-me"
    public_base_url: str = "http://localhost:8000"

    max_listeners: int = 50

    # Audio sent to listeners. 24 kHz keeps the TTS detail that 16 kHz threw
    # away. Must be an Opus rate: 8000, 12000, 16000, 24000 or 48000.
    audio_out_rate: int = 24000
    opus_bitrate: int = 40000
    opus_application: str = "audio"  # audio | voip
    token_ttl_minutes: int = 120

    # AI
    mock_ai: bool = False
    vad_engine: str = "silero"  # silero | rms (rms is useful for tone tests)
    whisper_model: str = "./models/whisper-lv/ct2-int8"
    whisper_compute: str = "int8_float16"
    whisper_beam: int = 5
    whisper_prompt: str = (
        "Latviešu valoda. Rakstiet ar diakritiskajām zīmēm: "
        "ā, č, ē, ģ, ī, ķ, ļ, ņ, š, ū, ž."
    )
    whisper_hotwords: str = ""
    # Tail of the previous transcript passed to Whisper as a prompt.
    whisper_context_chars: int = 160
    # Retry a segment at higher temperature when the first decode looks bad
    # (repetition loop, low confidence). Costs time only on those segments.
    whisper_fallback: bool = True
    # Skip segments Whisper itself judges to be non-speech.
    whisper_no_speech_threshold: float = 0.6
    whisper_log_prob_threshold: float = -1.0

    mt_backend: str = "ollama"  # ollama (best) | opus (fast) | qwen | nllb
    mt_model: str = "Qwen/Qwen3-1.7B"
    mt_ollama_model: str = "translategemma:4b"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_exe: str = ""  # empty = PATH or %LOCALAPPDATA%\Programs\Ollama
    mt_timeout_s: float = 8.0
    # Previous segments sent to the translator as context.
    mt_context_segments: int = 3
    # Optional: "a church service", "a business meeting" …
    mt_domain: str = ""
    # Optional fixed terms: "Svētais Gars=Holy Spirit; draudze=congregation"
    mt_glossary: str = ""
    partial_mt_model: str = "Helsinki-NLP/opus-mt-lv-en"
    partial_enabled: bool = True
    partial_first_ms: int = 300  # first provisional caption after speech starts
    partial_interval_ms: int = 600  # then refresh at this rate
    partial_min_s: float = 0.55  # ignore shorter fragments

    # Speak while the speaker is still talking. Experimental: the stable-word
    # path can repeat audio, so the default is the chunked mode below.
    live_tts_enabled: bool = False
    live_tts_min_words: int = 2
    live_tts_max_speed: float = 1.3

    tts_backend: str = "kokoro"  # kokoro | qwen | clone (voice cloning)
    # clone: Qwen3-TTS Base copies the voice in a short reference recording.
    # 0.6B fits next to Whisper + TranslateGemma in 11 GB; 1.7B sounds better
    # but needs MT_BACKEND=opus (translator on the CPU).
    tts_clone_model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    tts_voice_ref: str = ""  # path to a clean 5-15 s wav (see scripts/make_voice.py)
    tts_voice_ref_text: str = ""  # exact words spoken in that wav (or <name>.txt)
    tts_clone_xvec_only: bool = False  # True = voice colour only, no transcript needed
    tts_clone_chunk_size: int = 8  # codec steps per streamed chunk (~0.67 s)
    tts_temperature: float = 0.7  # lower = steadier voice, higher = livelier
    tts_top_k: int = 40
    # 1.2 cuts the "runs on past the end of the sentence" failures; 1.05 had
    # ~15% of sentences ramble to the token cap on the 2080 Ti.
    tts_repetition_penalty: float = 1.2
    # Token cap per character of text (codec is 12 Hz; normal speech needs ~0.8).
    tts_clone_tokens_per_char: float = 1.1
    tts_voice: str = "am_michael"  # Kokoro voice
    tts_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    # float16 overflows on the 2080 Ti (CUDA assert in Qwen3-TTS); bfloat16 works there.
    tts_dtype: str = "bfloat16"
    tts_clone_dtype: str = "bfloat16"  # float32 is ~25% faster but needs 4.9 GB
    tts_speaker: str = "aiden"
    tts_instruct: str = (
        "Speak naturally and clearly, like a professional live interpreter."
    )
    tts_chunk_size: int = 4
    # Speak up to this fast when the queue backs up, so the English catches up.
    tts_catchup_max_speed: float = 1.25

    # VAD
    vad_silence_ms: int = 400
    # Past this length a short pause (vad_soft_silence_ms) ends the segment,
    # so long speech splits between phrases and keeps pace with the speaker.
    vad_soft_segment_s: float = 4.0
    vad_soft_silence_ms: int = 160
    # Hard cap for speech with no pause at all (cut at the quietest point).
    vad_max_segment_s: float = 10.0
    vad_min_segment_s: float = 0.35
    vad_preroll_ms: int = 300
    max_pending_segments: int = 4

    # Recording
    recordings_dir: Path = BASE_DIR / "data" / "recordings"
    keep_wav: bool = False

    # Paths
    web_dir: Path = BASE_DIR / "web"

    def prepare(self) -> None:
        self.recordings_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
