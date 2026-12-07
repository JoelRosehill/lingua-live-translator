# Audio Translator RBRD

Live Latvian → English translator. One speaker talks into a mic client, the
server transcribes (Whisper LV), translates (NLLB) and speaks English
(Qwen3-TTS). Listeners open a web page, hear the English voice and read live
captions.

Everything is local: one FastAPI process, WebSocket audio, no LiveKit or
third-party media service.

## Start here

- **Backend setup and run:** [`backend/README.md`](backend/README.md)
- **Architecture plan:** [`docs/backend-plan.md`](docs/backend-plan.md)
- **Model research:** [`outputs/latvian-live-translator-stack.html`](outputs/latvian-live-translator-stack.html)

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

- Home: <http://localhost:8000/home>
- Speaker: <http://localhost:8000/mic>
- Listener: <http://localhost:8000/>
- Test loop: <http://localhost:8000/test>
- Server: <http://localhost:8000/server>
- Health: <http://localhost:8000/healthz>

Windows launcher with icon:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File launcher\install-shortcuts.ps1
```

No GPU yet? Set `MOCK_AI=1` and run:

```powershell
python scripts/fake_mic.py --admin-key change-me --tone --loop
```

This project is managed through PocketDesk. Files in `outputs/` are shared with
the phone.
