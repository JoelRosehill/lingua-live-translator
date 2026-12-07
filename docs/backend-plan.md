# Backend Plan v4 — Latvian → English Live Translator

**Status:** v4 · 31 Oct 2026
**Change from v3:** session codes and listener tokens removed. One open
broadcast. Listeners just open the page.
**Hardware:** 1× RTX 2080 Ti (11 GB), Windows host

---

## 1. Architecture

```mermaid
flowchart LR
  M["🎙️ Speaker<br/>Mac / Windows"] -->|"WS · PCM16 16 kHz<br/>mic token"| A["FastAPI<br/>+ broadcast hub"]
  A --> P["GPU pipeline<br/>VAD → Whisper LV → Qwen3 → Kokoro"]
  P --> A
  A -->|"WS · Opus 16 kHz 24 kbps<br/>+ captions · open"| L1["🎧 Listener 1"]
  A --> L2["🎧 Listener 2"]
  A --> LN["🎧 Listener N"]
  P --> D[("recordings/")]
```

One process, one broadcast:

| Job | Where |
|---|---|
| Mic control | `POST /api/mic/token` |
| Mic ingest | `/ws/mic?token=` |
| Pipeline | background task + GPU executor |
| Listener fan-out | `/ws/listen` (open) |
| Admin | `/api/admin/*` |

No rooms. No codes. No TURN. Only **443/tcp**.

---

## 2. Open listening

- The listener WebSocket is public: `wss://host/ws/listen`.
- The server sends `state: waiting` until the mic connects, then `state: live`.
- Audio starts when the speaker goes live; the listener can join before that.
- `MAX_LISTENERS` caps the open stream.

The microphone still needs a short-lived JWT, issued with the admin key:

```
POST /api/mic/token   X-Admin-Key: ...
→ { "token": "..." }
```

---

## 3. Protocol

### Mic → server

```
ws://host/ws/mic?token=<mic JWT>
binary: PCM16LE 16 kHz mono, 20 ms (640 bytes)
text:   "ping" → {"type":"pong"}
```

### Server → listener

```
ws://host/ws/listen?codec=opus
binary: Opus 16 kHz mono 24 kbps, 20 ms (phone profile)
        fallback: PCM16LE 16 kHz mono, 20 ms
text:   {"type":"state","status":"live"|"waiting","sample_rate":16000,"codec":"opus"}
        {"type":"caption","seg":42,"t0":812.4,"t1":815.9,"lv":"...","en":"..."}
        {"type":"gap","reason":"slow-client"}
        {"type":"codec","value":"pcm"}
```

---

## 4. Fan-out and backpressure

Each listener has a 100-frame queue (~2 s) and a sender task. If the queue
fills, it is cleared, a `gap` is sent, and playback resyncs. One slow phone
never blocks the room.

Mic pipeline:

- VAD at 400 ms silence, max 12 s
- max 3 pending segments; drop oldest
- lag never accumulates without bound

---

## 5. GPU pipeline

```
PCM 16k → Silero VAD → Whisper LV (CT2 int8) → Qwen3-1.7B → Kokoro 82M
        → resample 16k → 20 ms frames → Opus 24 kbps → listeners
```

Whisper runs with a Latvian orthography prompt and beam search 5 so diacritics
survive. Tilde offers an enterprise-level Latvian streaming ASR API, but it is
not open weights; the local UL fine-tune remains the default.

While the speaker is still talking, a second loop transcribes the in-progress
buffer with greedy decoding (beam 1) and translates it with CPU OPUS-MT, then
pushes a `partial` caption to listeners. Listeners render it dimmed; the final
`caption` replaces it. This keeps provisional text under a second behind the
voice without touching the accurate final pass.

Continuous speech is cut into chunks of `VAD_MAX_SEGMENT_S` (3 s) at the
quietest recent point, so cuts do not fall in the middle of a word. Each chunk
is transcribed, translated and spoken immediately, which keeps the English
about one chunk behind the speaker instead of waiting for the end of the
utterance. OPUS-MT is the default backend because a 3 s chunk must be processed
in well under 3 s to keep pace; `MT_BACKEND=qwen` gives better wording but adds
about 1–2 s per chunk.

The provisional loop still provides live captions, and `LIVE_TTS_ENABLED=1`
adds experimental word-level speaking from those provisional translations.

One Opus encoder per broadcast; PCM listeners get the same frames without
encoding. `GPU_LOCK` serializes Whisper, Qwen3 and Kokoro.

Expected: **1.1–2.0 s** end-to-end on a 2080 Ti.

---

## 6. Recording

```
data/recordings/{YYYY-MM-DD_HH-MM-SS-mmm}/
  mic_lv.opus
  tts_en.opus
  transcript.jsonl
  meta.json
```

One folder per broadcast. TTS is padded to align with the mic timeline.
32 kbps Opus after the session; WAV kept if `KEEP_WAV=1`.
Downloads are admin-only.

---

## 7. Deployment

```
Caddy :443 → uvicorn :8000
```

- Only 443/tcp open.
- `PUBLIC_BASE_URL=https://your.domain`; mic capture requires HTTPS.
- Run as a Windows service with NSSM or Task Scheduler.

---

## 8. Security & privacy

- Mic token: short-lived JWT, admin-issued.
- Listener stream: open by design; capped by `MAX_LISTENERS`.
- Recordings: admin-only, no public URLs.
- HTTPS everywhere.
- Disclose recording to participants; set a retention policy.

---

## 9. Observability

`/healthz` returns pipeline, Opus and broadcast state (`live`, listeners,
segments, dropped, session). `/server` renders the same data plus recordings.
`/test` records from the server microphone, renders LV/EN captions and plays the
English back on one page, so the whole loop can be checked without a second
device.

---

## 10. Build order

1. Mic token + open listener socket ✅
2. PCM heartbeat + Opus/PCM downlink ✅
3. VAD + Whisper LV + captions ✅
4. Qwen3 MT + Kokoro TTS ✅
5. Recording + transcript ✅
6. Dashboard + design system ✅
7. Load test + retention job
