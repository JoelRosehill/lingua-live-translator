<h1 align="center">Lingua Live Translator</h1>

<p align="center">
  <em>Live Latvian to English speech translation: Whisper transcription, NLLB translation and Qwen3-TTS voice, in one local pipeline.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-3776ab?style=flat-square&labelColor=0a0a0a&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/api-fastapi-009688?style=flat-square&labelColor=0a0a0a&logo=fastapi&logoColor=white">
  <img src="https://img.shields.io/badge/speech-whisper-8a8a8a?style=flat-square&labelColor=0a0a0a">
  <img src="https://img.shields.io/badge/translate-nllb-c89b6a?style=flat-square&labelColor=0a0a0a">
  <img src="https://img.shields.io/badge/voice-qwen3%20tts-6b46c1?style=flat-square&labelColor=0a0a0a">
</p>

---

## Overview

A speaker talks into a microphone client. The server transcribes the Latvian speech with Whisper, translates it into English with NLLB and speaks the result through Qwen3-TTS. Listeners open a web page, hear the English voice and follow live captions.

Everything runs locally in one FastAPI process over WebSocket audio. There is no LiveKit, no third-party media service and no cloud speech API.

## How it works

```text
microphone client  ->  WebSocket  ->  FastAPI
                                      |  Whisper LV transcription
                                      |  NLLB translation
                                      |  Qwen3-TTS speech
                                      v
listener page  <-  WebSocket  <-  English audio + captions
```

## Quick start

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-ai.txt
copy .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Pages

| URL | Purpose |
|---|---|
| `http://localhost:8000/` | Listener page with English audio and captions |
| `http://localhost:8000/mic` | Speaker microphone client |
| `http://localhost:8000/home` | Landing page |
| `http://localhost:8000/test` | Test loop |
| `http://localhost:8000/server` | Server status |
| `http://localhost:8000/healthz` | Health check |

## Windows launcher

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File launcher\install-shortcuts.ps1
```

## Running without a GPU

Set `MOCK_AI=1` and feed the pipeline a synthetic tone:

```powershell
python scripts/fake_mic.py --admin-key change-me --tone --loop
```

This exercises the audio path and the web clients without loading the models.

## Project layout

```text
.
├── backend/        # FastAPI app, audio pipeline, AI adapters, web pages
├── docs/           # architecture plan
├── launcher/       # Windows shortcut installer
├── outputs/        # model research and shared artefacts
└── scripts/        # fake microphone and test helpers
```

## Documentation

- Backend setup and run: [`backend/README.md`](backend/README.md)
- Architecture plan: [`docs/backend-plan.md`](docs/backend-plan.md)
- Model research: [`outputs/latvian-live-translator-stack.html`](outputs/latvian-live-translator-stack.html)

## Notes

- The models are large. A CUDA GPU is strongly recommended for live use; CPU inference will add noticeable latency.
- `.env` holds the admin key and model paths and is not committed.
