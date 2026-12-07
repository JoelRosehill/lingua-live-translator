# Latvian → English Live Translator — Backend

One speaker talks Latvian. The server transcribes, translates and speaks English.
Listeners open the page and hear the interpretation. **No session code** — the
listening stream is open.

```
mic (Mac/Win) ──WebSocket PCM16──▶ FastAPI + GPU pipeline ──WebSocket Opus/PCM──▶ listeners
                                        │
                                        ├── Whisper LV
                                        ├── TranslateGemma lv→en (Ollama)
                                        ├── Kokoro / Qwen3-TTS
                                        ├── captions
                                        └── recordings/
```

Everything runs on one host. No LiveKit, no SFU, no third-party media service.

> **Tradeoff:** WebSocket runs over TCP. On mobile data a tower handoff can
> cause a short stall. The listener keeps a ~200 ms jitter buffer and resyncs on
> `gap` events.

---

## What is in here

```
backend/
  app/
    main.py            FastAPI: mic control, WebSockets, admin, pages
    hub.py             one broadcast, listener fan-out
    pipeline_runner.py VAD → STT → MT → TTS → broadcast + record
    ai.py              Whisper / Qwen3 / Kokoro adapters (+ mocks)
    opus_codec.py      24 kHz Opus 40 kbps encoder
    vad.py             Silero VAD, endpointing, pre-roll
    recording.py       mic_lv + tts_en + transcript.jsonl + meta.json
    tokens.py          mic JWT
    config.py          pydantic settings
  web/
    listener.html      listener page (open stream)
    mic.html           speaker page
    server.html        server dashboard (broadcast + recordings)
  scripts/
    fake_mic.py        stream a WAV/tone as the mic
    load_listeners.py
    smoke_ws.py
    selftest.py
  requirements.txt
  requirements-ai.txt
  .env.example
```

---

## Prerequisites

- **Python 3.12** (torch / ctranslate2 / PyAV wheels do not exist for 3.14 yet)
- NVIDIA driver + GPU (RTX 2080 Ti, 11 GB)
- **ffmpeg** in PATH (optional, compresses recordings to Opus)
- **HTTPS** for the public deployment: browsers only allow microphone capture
  on `https://` or `localhost`. Use `deploy/Caddyfile`.

---

## 1. Install

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# CUDA build of PyTorch (the plain PyPI wheel can be CPU-only on Windows)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-ai.txt

copy .env.example .env
```

Download the Latvian Whisper model:

```powershell
pip install huggingface_hub
hf download AiLab-IMCS-UL/whisper-large-v3-lv-late-cv19 `
  --include "ct2-int8/*" --local-dir models/whisper-lv
```

Set in `.env`:

```ini
WHISPER_MODEL=./models/whisper-lv/ct2-int8
```

Install [Ollama](https://ollama.com). The server starts it if it is not
running and pulls `translategemma:4b` (3.3 GB) on the first start:

```powershell
ollama pull translategemma:4b
```

If Ollama is missing, translation falls back to `opus-mt-lv-en` on the CPU.

Kokoro and opus-mt download automatically on first start. Qwen3-TTS is
only downloaded if `TTS_BACKEND=qwen`; the voice-clone model
if `TTS_BACKEND=clone` (see *Voice cloning*).

---

## 2. Run

One process serves the pages, the WebSockets and the AI pipeline:

```powershell
cd backend
.\.venv\Scripts\activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Models load during startup. Wait for `pipeline loaded`, then:

- Speaker: <http://localhost:8000/mic>
- Listener: <http://localhost:8000/>
- Test loop: <http://localhost:8000/test>
- Server: <http://localhost:8000/server>
- Health: <http://localhost:8000/healthz>

For the public deployment, put Caddy in front:

```powershell
caddy run --config deploy\Caddyfile
```

Set `PUBLIC_BASE_URL=https://your.domain` and keep the firewall to **443/tcp**
only.

### Windows launcher

The `launcher/` folder contains a one-click starter:

- `start.ps1` — starts uvicorn if it is not running, waits for the pipeline, opens `/home`
- `Lingua.vbs` — runs it hidden
- `Lingua.ico` — the app icon
- `install-shortcuts.ps1` — writes Desktop + Start Menu shortcuts
- `stop.ps1` — stops the server on port 8000

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File launcher\install-shortcuts.ps1
```

Logs go to `logs/server.out.log` and `logs/server.err.log`.

### Microphone over the LAN

Browsers only allow microphone capture on `https://` or `localhost`.

- On the server itself: use `http://localhost:8000/mic`.
- From a MacBook on the LAN: launch Chrome with
  `--unsafely-treat-insecure-origin-as-secure=http://192.168.1.96:8000`
  and open `http://192.168.1.96:8000/mic`, or put HTTPS in front.

---

## 3. Test without models

Set `MOCK_AI=1` in `.env`, restart, then:

```powershell
python scripts/fake_mic.py --admin-key change-me --tone --loop
```

Open the listener page. You should hear a beep and see the canned caption
“Good afternoon, how are you?”. This validates the transport, fan-out, captions
and recording without touching the GPU.

With `MOCK_AI=0`, use a real Latvian WAV:

```powershell
python scripts/fake_mic.py --admin-key change-me --wav samples/latvian.wav --loop
```

Quick self-test (no GPU, no server):

```powershell
python scripts/selftest.py
```

Full WebSocket smoke test (server running, `MOCK_AI=1`):

```powershell
python scripts/smoke_ws.py --admin-key change-me --listeners 5
```

It starts a broadcast, connects 5 listeners, sends a 2 s tone as the mic, and
asserts that every listener received audio + a caption and that a recording
was written.

---

## 4. Protocol

### Mic → server

```
ws://host/ws/mic?token=<mic JWT>
binary: PCM16LE 16 kHz mono, 20 ms (640 bytes)
text:   "ping" → {"type":"pong"}
```

### Server → listener

```
ws://host/ws/listen?codec=opus
binary: Opus 24 kHz mono, 40 kbps, 20 ms (default; AUDIO_OUT_RATE / OPUS_BITRATE)
        fallback: PCM16LE 24 kHz mono, 20 ms (960 bytes)
text:   {"type":"state","status":"live"|"waiting","sample_rate":16000,"codec":"opus"}
        {"type":"partial","lv":"...","en":"provisional..."}
        {"type":"caption","seg":42,"t0":812.4,"t1":815.9,"lv":"...","en":"..."}
        {"type":"gap","reason":"slow-client"}
        {"type":"codec","value":"pcm"}
```

`partial` messages arrive roughly every `PARTIAL_INTERVAL_MS` while the speaker
is still talking. They are provisional: the next `caption` replaces them, and an
empty `partial` means the utterance ended.

The listening stream is **open** — no token, no code. The mic stream requires a
short-lived token issued with the admin key.

---

## 5. Recording

Every broadcast writes one session folder:

```
data/recordings/{YYYY-MM-DD_HH-MM-SS-mmm}/
  mic_lv.opus        original Latvian
  tts_en.opus        English TTS as published
  transcript.jsonl   one line per segment (lv, en, timings)
  meta.json          session, duration, models
```

- WAV is kept if `KEEP_WAV=1`; otherwise ffmpeg compresses to 32 kbps Opus.
- `transcript.jsonl` is flushed after every segment.
- TTS is padded with silence so both tracks align on the timeline.
- Downloads are admin-only (`/api/admin/recordings/...`).

---

## 6. API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| POST | `/api/mic/token` | `X-Admin-Key` | issue a mic token |
| DELETE | `/api/mic` | mic bearer or admin | end the broadcast |
| GET | `/api/live` | none | live status + listener count |
| GET | `/api/admin/overview` | `X-Admin-Key` | pipeline, broadcast, recordings |
| GET | `/api/admin/recordings` | `X-Admin-Key` | list sessions |
| GET | `/api/admin/recordings/{session}/{file}` | `X-Admin-Key` | download |
| DELETE | `/api/admin/broadcast` | `X-Admin-Key` | end the broadcast |
| GET | `/healthz` | none | pipeline + broadcast |

---

## 7. Tuning

| Env | Default | Effect |
|---|---|---|
| `VAD_SILENCE_MS` | 400 | pause that ends a segment; lower = faster, may cut sentences |
| `VAD_SOFT_SEGMENT_S` | 4 | after this, a short pause (`VAD_SOFT_SILENCE_MS`, 160) ends the segment |
| `VAD_MAX_SEGMENT_S` | 10 | hard cut for speech with no pause, at the quietest point |
| `VAD_MIN_SEGMENT_S` | 0.35 | shorter blips are ignored (Whisper hallucinates on them) |
| `WHISPER_CONTEXT_CHARS` | 160 | previous transcript given to Whisper as context |
| `WHISPER_BEAM` | 5 | 1 = faster, 5 = more accurate |
| `WHISPER_PROMPT` | Latvian diacritics hint | improves ā/č/ē/ģ/ī/ķ/ļ/ņ/š/ū/ž |
| `WHISPER_HOTWORDS` | empty | names, places, jargon — comma-separated |
| `PARTIAL_ENABLED` | 1 | provisional captions while the speaker talks |
| `PARTIAL_FIRST_MS` | 300 | delay before the first provisional caption |
| `PARTIAL_INTERVAL_MS` | 600 | refresh rate for provisional captions |
| `PARTIAL_MT_MODEL` | opus-mt-lv-en | small CPU model for provisional translation |
| `LIVE_TTS_ENABLED` | 0 | experimental word-level speaking (can repeat audio) |
| `LIVE_TTS_MIN_WORDS` | 2 | words needed before a fragment is spoken |
| `LIVE_TTS_MAX_SPEED` | 1.3 | fastest catch-up rate for Kokoro |
| `TTS_BACKEND` | kokoro | `kokoro` (fast, clear), `qwen` (preset voices) or `clone` (your voice) |
| `TTS_CLONE_MODEL` | Qwen3-TTS-12Hz-0.6B-Base | `…1.7B-Base` sounds better, needs `MT_BACKEND=opus` for VRAM |
| `TTS_VOICE_REF` | empty | reference wav for `clone`, e.g. `voices/narrator.wav` |
| `TTS_VOICE_REF_TEXT` | empty | words spoken in the reference (or `voices/narrator.txt`) |
| `TTS_CLONE_XVEC_ONLY` | 0 | 1 = copy voice colour only, no transcript needed (less similar) |
| `TTS_TEMPERATURE` | 0.7 | clone: lower = steadier voice, higher = livelier |
| `AUDIO_OUT_RATE` | 24000 | sample rate sent to listeners (8000/12000/16000/24000/48000); keep `OUT_RATE` in `web/*.js` equal |
| `OPUS_BITRATE` | 40000 | Opus bitrate per listener |
| `WHISPER_FALLBACK` | 1 | retry a bad decode at higher temperature (final transcripts only) |
| `TTS_VOICE` | am_michael | Kokoro voice (`af_heart`, `am_michael`, …) |
| `TTS_CHUNK_SIZE` | 4 | lower = lower TTFA, more overhead |
| `MAX_PENDING_SEGMENTS` | 3 | queue cap; oldest is dropped |
| `TTS_MODEL` | Qwen 1.7B | used only when `TTS_BACKEND=qwen` |
| `MT_BACKEND` | ollama | `ollama` (TranslateGemma, context-aware), `opus` (fast CPU), `qwen`, `nllb` |
| `MT_OLLAMA_MODEL` | translategemma:4b | `translategemma:12b` is more accurate but needs ~8 GB VRAM next to Whisper |
| `MT_CONTEXT_SEGMENTS` | 3 | previous lv/en pairs sent with each segment |
| `MT_DOMAIN` | empty | setting hint, e.g. `a church service` (fixes vārds = Word, Gars = Spirit) |
| `MT_GLOSSARY` | empty | fixed terms: `Svētais Gars=Holy Spirit; draudze=congregation` |
| `MT_MODEL` | Qwen3-1.7B | used only when `MT_BACKEND=qwen` |
| `MAX_LISTENERS` | 50 | open-stream cap |

### Latvian ASR accuracy

The local STT is the University of Latvia's fine-tuned Whisper large-v3:
**3.2% normalized WER** on Common Voice 19 and 12.8% on LATE-Media. The
server now passes a Latvian orthography prompt and uses beam search 5, which
preserves diacritics (`biļetēm`, not `biletem`) and improves translation.

Add names or domain terms to `WHISPER_HOTWORDS` (comma-separated) if they are
being misheard.

**Tilde** does offer Latvian ASR — an online WebSocket API and an offline API
at `services.tilde.com`. It is enterprise/contact-sales, not open weights, and
no self-hosted model is published. If you get API access, it can be added as a
second ASR backend.

### Voice cloning (immersive English)

`TTS_BACKEND=clone` makes the English sound like a chosen person, using
Qwen3-TTS Base (Apache 2.0, runs locally, streams audio while it generates).
Only clone a voice you own or have clear permission to use.

1. Get a clean 6-12 s recording of the voice: one speaker, quiet room, natural
   full sentences, no music. Write down the exact words.
2. Prepare it (any audio or video file works):

```powershell
python scripts/make_voice.py my_recording.m4a --name narrator --text "Exactly the words spoken in the clip."
```

3. Put the printed lines in `.env`:

```ini
TTS_BACKEND=clone
TTS_VOICE_REF=voices/narrator.wav
```

4. Download the model once, before the first start (about 2.5 GB for 0.6B):

```powershell
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-TTS-12Hz-0.6B-Base')"
```

If the reference is missing or the model fails to load, the server falls back
to the Kokoro voice and `/healthz` shows the reason under `tts.error`.

**VRAM on an 11 GB card** (Whisper 2.3 GB + translator 3.8 GB + voice):

| Voice model | Size | Fits with TranslateGemma 4B? |
|---|---|---|
| Qwen3-TTS 0.6B Base | ~3 GB | yes, about 1.5 GB to spare |
| Qwen3-TTS 1.7B Base | ~5.3 GB | no. Set `MT_BACKEND=opus`; the translator then runs on the CPU |

The log prints `VRAM free after load` at start-up and warns when it is low.

Measured on the 2080 Ti (bfloat16 is required: float16 overflows and crashes
CUDA): about 0.7 s to first audio, near real-time generation, 2.5 GB. Roughly
1 sentence in 14 still runs on past its end; it is cut at a token cap
(`TTS_CLONE_TOKENS_PER_CHAR`, default 1.1, raise it for a slow-speaking voice).
Lower `TTS_TEMPERATURE` makes this worse, not better.

Tips: a livelier voice needs a higher `TTS_TEMPERATURE`; if the clone drifts or
mumbles, use a cleaner or slightly longer reference. The catch-up speed-up
does not apply to the cloned voice (it only affects Kokoro).

### Translation accuracy

What changed in the upgrade, and why:

1. **Segmentation.** The old 3 s hard cut split sentences mid-word, so each
   half was translated alone (`…esam ar…` / `Tevi.`). Segments now end at a
   real pause, or at a short breath pause once they pass 4 s.
2. **Context.** Whisper gets the previous transcript as its prompt, and the
   translator gets the last 3 lv/en pairs. Split sentences, names and topic
   stay consistent.
3. **Translator.** TranslateGemma 4B replaces opus-mt as the final translator.
   opus-mt still drives the fast provisional captions on the CPU.
4. **Hallucination guard.** Whisper output is capped by audio length and loops,
   symbol junk and stock phrases (`Paldies, ka noskatījāties`) are dropped. One
   such loop used to block the queue for 7 s.
5. **Priority.** Provisional captions pause while a final segment is being
   transcribed, so they never hold the GPU ahead of it.

6. **Streaming TTS.** Audio chunks go to listeners as the voice generates them,
   so the first sentence plays before the rest is synthesised.
7. **Catch-up speed.** If segments queue up, the English is spoken up to
   `TTS_CATCHUP_MAX_SPEED` (1.25) times faster instead of falling behind.
   Each transcript line records `tts_speed`.
8. **VRAM hygiene.** Stopping the server (or `launcher\stop.ps1`) unloads the
   translation model from Ollama, so the GPU is free for games.
   `/healthz` shows the active translator under `mt`.

Offline checks (no server, no TTS):

```powershell
python scripts/eval_mt.py --context opus ollama:translategemma:4b
python scripts/eval_audio.py data/recordings/<session>/mic_lv.opus
```

Expected end-to-end: **~1.1–2.0 s** per utterance on a 2080 Ti.

**Bandwidth:** Opus 40 kbps per listener. 50 listeners ≈ 2 Mbps upstream.
PCM fallback is 24 kHz × 16-bit = 384 kbps per listener.

---

## 8. Troubleshooting

**`401` on the speaker page**
`X-Admin-Key` does not match `ADMIN_KEY` in `.env`.

**Speaker says “pipeline is not loaded”**
Check the server log. `/healthz` shows `pipeline.error`. Usually a missing
Whisper folder or a CUDA/torch mismatch.

**No audio on the listener page**
- `/healthz` → `broadcast.live` should be true.
- Browsers may block autoplay: tap “Enable audio”.
- Inspect the browser console for WebSocket close codes.

**`/healthz` shows `opus.available: false`**
PyAV has no wheel for Python 3.14. Use Python 3.12 and
`pip install "av>=19,<20"`. The server still works — it falls back to
24 kHz PCM automatically.

**Listener sounds choppy on mobile**
WebSocket runs over TCP. Increase the client jitter buffer in
`web/listener.js` (`state.nextTime = now + 0.18`).

**TTS crashes on the 2080 Ti**
Turing has no BF16. Keep `TTS_DTYPE=float16`.

**`faster-qwen3-tts` / `qwen-tts` conflict**
They both provide the `qwen_tts` module. Install one, not both.

**Python 3.14**
Use 3.12. `torch`, `ctranslate2` and PyAV wheels lag new Python releases.

---

## 9. Security notes

- Change `APP_SECRET` and `ADMIN_KEY`.
- Run behind HTTPS; the mic will not work over plain HTTP on a public host.
- The listening stream is open by design; `MAX_LISTENERS` caps it.
- Mic tokens are short-lived JWTs.
- Recordings are admin-only. Tell participants they are recorded.
