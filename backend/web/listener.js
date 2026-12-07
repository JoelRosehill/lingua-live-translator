/* Listener web app — one open stream, WebSocket Opus/PCM audio + captions. */
(() => {
  const $ = (sel) => document.querySelector(sel);

  const joinCard = $("#joinCard");
  const live = $("#live");
  const startButton = $("#startButton");
  const startError = $("#joinError");
  const joinLede = $("#joinLede");
  const captionsEl = $("#captions");
  const enableAudioBtn = $("#enableAudio");
  const statusLabel = $("#roomLabel");
  const statusDot = $("#statusDot");

  const state = {
    ws: null,
    captions: [],
    ctx: null,
    nextTime: 0,
    codec: "pcm",
    decoder: null,
    opusTs: 0,
    partial: null,
    retryTimer: null,
    pingTimer: null,
    attempts: 0,
    userLeft: false,
  };

  function setStatus(kind, label) {
    statusDot.className = "dot";
    if (kind === "live") statusDot.classList.add("live");
    if (kind === "warn") statusDot.classList.add("warn");
    if (label) statusLabel.textContent = label;
  }

  function setError(message) {
    startError.textContent = message || "";
  }

  // Must match AUDIO_OUT_RATE on the server (default 24 kHz).
  const OUT_RATE = 24000;

  function ensureAudio() {
    if (!state.ctx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      state.ctx = new Ctx();
      state.nextTime = 0;
    }
    if (state.ctx.state === "suspended") {
      state.ctx.resume().catch(() => {});
    }
    return state.ctx;
  }

  function scheduleBuffer(floats, sampleRate) {
    const ctx = ensureAudio();
    if (!floats.length) return;
    const buffer = ctx.createBuffer(1, floats.length, sampleRate);
    buffer.copyToChannel(floats, 0);

    const now = ctx.currentTime;
    if (state.nextTime < now + 0.05) {
      state.nextTime = now + 0.18;
    }
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    source.start(state.nextTime);
    state.nextTime += buffer.duration;
  }

  function playPcm(arrayBuffer) {
    const pcm = new Int16Array(arrayBuffer);
    if (!pcm.length) return;
    const floats = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i += 1) {
      floats[i] = pcm[i] / 32768;
    }
    scheduleBuffer(floats, OUT_RATE);
  }

  async function opusSupported() {
    if (!("AudioDecoder" in window)) return false;
    try {
      const result = await AudioDecoder.isConfigSupported({
        codec: "opus",
        sampleRate: OUT_RATE,
        numberOfChannels: 1,
      });
      return Boolean(result.supported);
    } catch (_) {
      return false;
    }
  }

  function ensureOpusDecoder() {
    if (state.decoder) return state.decoder;
    if (!("AudioDecoder" in window)) return null;
    try {
      const decoder = new AudioDecoder({
        output: (audioData) => {
          const frames = audioData.numberOfFrames;
          const rate = audioData.sampleRate || OUT_RATE;
          const floats = new Float32Array(frames);
          audioData.copyTo(floats, { planeIndex: 0, format: "f32-planar" });
          audioData.close();
          scheduleBuffer(floats, rate);
        },
        error: (error) => {
          console.error("Opus decode error", error);
          state.codec = "pcm";
          state.decoder = null;
          if (state.ws && state.ws.readyState === WebSocket.OPEN) {
            state.ws.send(JSON.stringify({ type: "codec", value: "pcm" }));
          }
        },
      });
      decoder.configure({
        codec: "opus",
        sampleRate: OUT_RATE,
        numberOfChannels: 1,
      });
      state.decoder = decoder;
      return decoder;
    } catch (error) {
      console.error("Opus decoder unavailable", error);
      return null;
    }
  }

  function playOpus(arrayBuffer) {
    const decoder = ensureOpusDecoder();
    if (!decoder) {
      state.codec = "pcm";
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ type: "codec", value: "pcm" }));
      }
      return;
    }
    const chunk = new EncodedAudioChunk({
      type: "key",
      timestamp: state.opusTs,
      duration: 20000,
      data: arrayBuffer,
    });
    state.opusTs += 20000;
    try {
      decoder.decode(chunk);
    } catch (error) {
      console.error("Opus decode failed", error);
    }
  }

  function resyncAudio() {
    if (state.ctx) state.nextTime = state.ctx.currentTime + 0.2;
  }

  function addCaption(msg) {
    if (!msg || !msg.en) return;
    if (state.captions.some((caption) => caption.seg === msg.seg)) return;
    state.captions.push(msg);
    if (state.captions.length > 3) state.captions.shift();
    renderCaptions();
  }

  function renderCaptions() {
    captionsEl.textContent = "";
    state.captions.forEach((caption, index) => {
      const div = document.createElement("div");
      div.className =
        "caption " + (index === state.captions.length - 1 ? "current" : "old");
      div.textContent = caption.en;
      captionsEl.appendChild(div);
    });

    if (state.partial && state.partial.en) {
      const div = document.createElement("div");
      div.className = "caption partial";
      div.textContent = state.partial.en;
      captionsEl.appendChild(div);
    }
  }

  function handleText(raw) {
    let message;
    try {
      message = JSON.parse(raw);
    } catch (_) {
      return;
    }

    if (message.type === "state") {
      const isLive = message.status === "live";
      setStatus(isLive ? "live" : "warn", isLive ? "Live" : "Waiting");
      state.partial = null;
      renderCaptions();
      if (message.codec) state.codec = message.codec;
      if (state.codec === "opus" && !ensureOpusDecoder()) {
        state.codec = "pcm";
        if (state.ws && state.ws.readyState === WebSocket.OPEN) {
          state.ws.send(JSON.stringify({ type: "codec", value: "pcm" }));
        }
      }
    } else if (message.type === "partial") {
      state.partial = message.en ? message : null;
      renderCaptions();
    } else if (message.type === "caption") {
      state.partial = null;
      addCaption(message);
    } else if (message.type === "codec") {
      state.codec = message.value || "pcm";
    } else if (message.type === "gap") {
      if (state.decoder) {
        try {
          state.decoder.reset();
        } catch (_) {}
        state.opusTs = 0;
      }
      resyncAudio();
    } else if (message.type === "error") {
      setError(message.message || "Server error.");
      setStatus("warn", "Offline");
    }
  }

  function scheduleReconnect() {
    if (state.userLeft) return;
    state.attempts += 1;
    const delay = Math.min(8000, 700 * state.attempts);
    clearTimeout(state.retryTimer);
    state.retryTimer = setTimeout(() => {
      connect().catch(() => scheduleReconnect());
    }, delay);
  }

  function closeSocket() {
    clearInterval(state.pingTimer);
    state.pingTimer = null;
    if (state.decoder) {
      try {
        state.decoder.close();
      } catch (_) {}
      state.decoder = null;
    }
    if (state.ws) {
      state.ws.onclose = null;
      state.ws.onerror = null;
      try {
        state.ws.close();
      } catch (_) {}
      state.ws = null;
    }
  }

  async function connect() {
    setError("");
    ensureAudio();
    closeSocket();

    const wantsOpus = await opusSupported();
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${window.location.host}/ws/listen?codec=${
      wantsOpus ? "opus" : "pcm"
    }`;

    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    state.ws = ws;
    state.codec = "pcm";
    state.opusTs = 0;
    state.captions = [];
    state.partial = null;
    renderCaptions();
    resyncAudio();

    ws.onmessage = (event) => {
      if (typeof event.data === "string") {
        handleText(event.data);
      } else if (state.codec === "opus") {
        playOpus(event.data);
      } else {
        playPcm(event.data);
      }
    };

    ws.onopen = () => {
      joinCard.classList.add("hidden");
      live.classList.remove("hidden");
      setStatus("warn", "Waiting");
      state.attempts = 0;

      clearInterval(state.pingTimer);
      state.pingTimer = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) ws.send("ping");
      }, 20000);

      setTimeout(() => {
        if (state.ctx && state.ctx.state !== "running") {
          enableAudioBtn.classList.remove("hidden");
        }
      }, 600);
    };

    ws.onerror = () => {
      setStatus("warn", "Offline");
    };

    ws.onclose = () => {
      clearInterval(state.pingTimer);
      state.pingTimer = null;
      if (state.ws !== ws) return;
      state.ws = null;
      setStatus("warn", "Offline");
      if (!state.userLeft) scheduleReconnect();
    };
  }

  startButton.addEventListener("click", async () => {
    startButton.disabled = true;
    try {
      await connect();
    } catch (error) {
      setError(error.message || "Could not connect.");
    } finally {
      startButton.disabled = false;
    }
  });

  enableAudioBtn.addEventListener("click", () => {
    ensureAudio();
    enableAudioBtn.classList.add("hidden");
  });

  window.addEventListener("beforeunload", () => {
    state.userLeft = true;
    closeSocket();
  });

  fetch("/api/live")
    .then((response) => response.json())
    .then((data) => {
      if (data && data.live) {
        joinLede.textContent =
          "The speaker is live. Tap once to hear the English interpretation.";
      } else {
        joinLede.textContent =
          "Waiting for the speaker. You can join now; audio starts when they go live.";
      }
    })
    .catch(() => {});
})();
