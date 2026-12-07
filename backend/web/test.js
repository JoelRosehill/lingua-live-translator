/* Test loop — records the mic, shows LV/EN captions, plays the English back. */
(() => {
  const $ = (sel) => document.querySelector(sel);

  const setup = $("#setup");
  const livePanel = $("#livePanel");
  const adminKey = $("#adminKey");
  const deviceSelect = $("#deviceSelect");
  const startButton = $("#startButton");
  const fileInput = $("#fileInput");
  const setupError = $("#setupError");
  const muteButton = $("#muteButton");
  const endButton = $("#endButton");
  const connState = $("#connState");
  const liveTitle = $("#liveTitle");
  const listenerCount = $("#listenerCount");
  const inputTime = $("#inputTime");
  const outputTime = $("#outputTime");
  const codecValue = $("#codecValue");
  const meterBar = $("#meterBar");
  const latencyNote = $("#latencyNote");
  const captionsEl = $("#captions");

  const state = {
    micWs: null,
    listenWs: null,
    micToken: null,
    ready: false,
    startedAt: 0,
    mode: "mic",
    fileStop: false,
    fileProgress: 0,

    captureCtx: null,
    playCtx: null,
    stream: null,
    source: null,
    filter: null,
    worklet: null,
    analyser: null,
    meterRaf: null,

    decoder: null,
    codec: "pcm",
    opusTs: 0,
    nextTime: 0,
    muted: false,

    captions: [],
    partial: null,
    inputSec: 0,
    outputSec: 0,
    pending: null,
    pollTimer: null,
    renderTimer: null,
  };

  const WORKLET = `
    class CaptureProcessor extends AudioWorkletProcessor {
      constructor() {
        super();
        this.ratio = sampleRate / 16000;
        this.phase = 0;
        this.buf = new Float32Array(0);
        this.out = [];
      }
      process(inputs) {
        const input = inputs[0];
        if (!input || !input[0]) return true;
        const ch = input[0];
        const merged = new Float32Array(this.buf.length + ch.length);
        merged.set(this.buf);
        merged.set(ch, this.buf.length);
        this.buf = merged;

        while (this.phase + 1 < this.buf.length) {
          const i = Math.floor(this.phase);
          const f = this.phase - i;
          this.out.push(this.buf[i] * (1 - f) + this.buf[i + 1] * f);
          this.phase += this.ratio;
        }
        const drop = Math.floor(this.phase);
        if (drop > 0) {
          this.buf = this.buf.slice(drop);
          this.phase -= drop;
        }

        while (this.out.length >= 320) {
          const frame = this.out.splice(0, 320);
          const pcm = new Int16Array(320);
          for (let i = 0; i < 320; i += 1) {
            const s = Math.max(-1, Math.min(1, frame[i]));
            pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
          }
          this.port.postMessage(pcm.buffer, [pcm.buffer]);
        }
        return true;
      }
    }
    registerProcessor('capture', CaptureProcessor);
  `;

  adminKey.value = localStorage.getItem("translatorAdminKey") || "";

  function setError(message) {
    setupError.textContent = message || "";
  }

  function setCodec(value) {
    state.codec = value;
    if (codecValue) codecValue.textContent = value;
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  async function listDevices() {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const inputs = devices.filter((d) => d.kind === "audioinput");
      const current = deviceSelect.value;
      deviceSelect.innerHTML = '<option value="">Default microphone</option>';
      inputs.forEach((device, index) => {
        const option = document.createElement("option");
        option.value = device.deviceId;
        option.textContent = device.label || `Microphone ${index + 1}`;
        deviceSelect.appendChild(option);
      });
      if (current) deviceSelect.value = current;
    } catch (_) {
      /* no permission yet */
    }
  }

  // A separate 16 kHz context for capture and a default-rate one for playback.
  function captureContext() {
    if (!state.captureCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      try {
        state.captureCtx = new Ctx({ sampleRate: 16000, latencyHint: "interactive" });
      } catch (_) {
        state.captureCtx = new Ctx();
      }
    }
    if (state.captureCtx.state === "suspended") {
      state.captureCtx.resume().catch(() => {});
    }
    return state.captureCtx;
  }

  function playContext() {
    if (!state.playCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      state.playCtx = new Ctx();
      state.nextTime = 0;
    }
    if (state.playCtx.state === "suspended") {
      state.playCtx.resume().catch(() => {});
    }
    return state.playCtx;
  }

  async function loadWorklet() {
    const ctx = captureContext();
    if (ctx.__captureLoaded) return;
    const blob = new Blob([WORKLET], { type: "application/javascript" });
    const url = URL.createObjectURL(blob);
    try {
      await ctx.audioWorklet.addModule(url);
      ctx.__captureLoaded = true;
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function scheduleBuffer(floats, sampleRate) {
    const ctx = playContext();
    if (!floats.length) return;
    if (state.muted) return;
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

  // Must match AUDIO_OUT_RATE on the server (default 24 kHz).
  const OUT_RATE = 24000;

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
          noteAudio(frames / rate);
          scheduleBuffer(floats, rate);
        },
        error: (error) => {
          console.error("Opus decode error", error);
          setCodec("pcm");
          state.decoder = null;
          if (state.listenWs && state.listenWs.readyState === WebSocket.OPEN) {
            state.listenWs.send(JSON.stringify({ type: "codec", value: "pcm" }));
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

  function playOpus(arrayBuffer) {
    const decoder = ensureOpusDecoder();
    if (!decoder) {
      setCodec("pcm");
      if (state.listenWs && state.listenWs.readyState === WebSocket.OPEN) {
        state.listenWs.send(JSON.stringify({ type: "codec", value: "pcm" }));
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

  function playPcm(arrayBuffer) {
    const pcm = new Int16Array(arrayBuffer);
    if (!pcm.length) return;
    const floats = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i += 1) {
      floats[i] = pcm[i] / 32768;
    }
    noteAudio(pcm.length / OUT_RATE);
    scheduleBuffer(floats, OUT_RATE);
  }

  // First audio after a final caption = time to first byte of the TTS stream.
  function noteAudio(seconds) {
    state.outputSec += seconds;
    if (state.pending) {
      const delta = Math.round(performance.now() - state.pending.at);
      latencyNote.textContent = `First audio ${delta} ms after the caption.`;
      state.pending = null;
    }
  }

  function startRenderLoop() {
    clearInterval(state.renderTimer);
    state.renderTimer = setInterval(() => {
      inputTime.textContent = `${state.inputSec.toFixed(1)}s`;
      outputTime.textContent = `${state.outputSec.toFixed(1)}s`;
    }, 250);
  }

  function renderCaptions() {
    captionsEl.textContent = "";
    state.captions.forEach((caption) => {
      captionsEl.appendChild(line(caption, false));
    });
    if (state.partial && state.partial.en) {
      captionsEl.appendChild(line(state.partial, true));
    }
  }

  function line(caption, provisional) {
    const wrap = document.createElement("div");
    wrap.className = "test-line" + (provisional ? " partial" : "");

    const lv = document.createElement("p");
    lv.className = "test-lv";
    lv.textContent = caption.lv || "";
    wrap.appendChild(lv);

    const en = document.createElement("p");
    en.className = "test-en";
    en.textContent = caption.en || "";
    wrap.appendChild(en);

    const meta = document.createElement("p");
    meta.className = "test-meta";
    if (provisional) {
      meta.textContent = "provisional";
    } else {
      const bits = [`seg ${caption.seg}`];
      if (caption.t0 != null) bits.push(`${caption.t0}s → ${caption.t1}s`);
      if (caption.stt_ms != null) bits.push(`stt ${Math.round(caption.stt_ms)} ms`);
      if (caption.mt_ms != null) bits.push(`mt ${Math.round(caption.mt_ms)} ms`);
      meta.textContent = bits.join(" · ");
    }
    wrap.appendChild(meta);
    return wrap;
  }

  function addCaption(message) {
    if (!message.en) return;
    if (state.captions.some((caption) => caption.seg === message.seg)) return;
    state.captions.push(message);
    if (state.captions.length > 4) state.captions.shift();
    state.pending = { seg: message.seg, at: performance.now() };
    renderCaptions();
  }

  function handleListenerText(raw) {
    let message;
    try {
      message = JSON.parse(raw);
    } catch (_) {
      return;
    }

    if (message.type === "state") {
      const isLive = message.status === "live";
      connState.textContent = isLive ? "Live" : "Waiting";
      if (message.codec) setCodec(message.codec);
      if (state.codec === "opus" && !ensureOpusDecoder()) {
        setCodec("pcm");
        if (state.listenWs && state.listenWs.readyState === WebSocket.OPEN) {
          state.listenWs.send(JSON.stringify({ type: "codec", value: "pcm" }));
        }
      }
    } else if (message.type === "partial") {
      state.partial = message.en ? message : null;
      renderCaptions();
    } else if (message.type === "caption") {
      state.partial = null;
      addCaption(message);
    } else if (message.type === "codec") {
      setCodec(message.value || "pcm");
    } else if (message.type === "gap") {
      if (state.decoder) {
        try {
          state.decoder.reset();
        } catch (_) {}
        state.opusTs = 0;
      }
      if (state.playCtx) state.nextTime = state.playCtx.currentTime + 0.2;
    }
  }

  function startPolling() {
    clearInterval(state.pollTimer);
    const poll = async () => {
      try {
        const response = await fetch("/api/live");
        const live = await response.json();
        listenerCount.textContent = String(live.listeners || 0);
      } catch (_) {
        /* server restarting */
      }
    };
    poll();
    state.pollTimer = setInterval(poll, 3000);
  }

  function stopMeter() {
    if (state.meterRaf) cancelAnimationFrame(state.meterRaf);
    state.meterRaf = null;
    meterBar.style.width = "0%";
  }

  function startMeter() {
    if (!state.analyser) return;
    const data = new Uint8Array(state.analyser.fftSize);
    const tick = () => {
      state.analyser.getByteTimeDomainData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i += 1) {
        const v = (data[i] - 128) / 128;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / data.length);
      meterBar.style.width = `${Math.min(100, rms * 320)}%`;
      state.meterRaf = requestAnimationFrame(tick);
    };
    state.meterRaf = requestAnimationFrame(tick);
  }

  function stopCapture() {
    stopMeter();
    if (state.worklet) {
      state.worklet.port.onmessage = null;
      state.worklet.disconnect();
      state.worklet = null;
    }
    if (state.source) {
      state.source.disconnect();
      state.source = null;
    }
    if (state.filter) {
      state.filter.disconnect();
      state.filter = null;
    }
    if (state.analyser) {
      state.analyser.disconnect();
      state.analyser = null;
    }
    if (state.stream) {
      state.stream.getTracks().forEach((track) => track.stop());
      state.stream = null;
    }
  }

  async function startCapture(deviceId) {
    stopCapture();
    const ctx = captureContext();
    const audio = {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    };
    if (deviceId) audio.deviceId = { exact: deviceId };

    state.stream = await navigator.mediaDevices.getUserMedia({ audio });
    state.source = ctx.createMediaStreamSource(state.stream);
    state.filter = ctx.createBiquadFilter();
    state.filter.type = "lowpass";
    state.filter.frequency.value = 7200;
    state.filter.Q.value = 0.707;
    state.worklet = new AudioWorkletNode(ctx, "capture");
    state.analyser = ctx.createAnalyser();
    state.analyser.fftSize = 512;
    state.analyser.smoothingTimeConstant = 0.75;

    state.worklet.port.onmessage = (event) => {
      if (!state.ready || !state.micWs || state.micWs.readyState !== WebSocket.OPEN) {
        return;
      }
      state.inputSec += 320 / 16000;
      state.micWs.send(event.data);
    };

    state.source.connect(state.filter);
    state.filter.connect(state.worklet);
    state.filter.connect(state.analyser);
    startMeter();
  }

  function closeSockets() {
    state.ready = false;
    if (state.micWs) {
      try {
        state.micWs.close();
      } catch (_) {}
      state.micWs = null;
    }
    if (state.listenWs) {
      try {
        state.listenWs.close();
      } catch (_) {}
      state.listenWs = null;
    }
    if (state.decoder) {
      try {
        state.decoder.close();
      } catch (_) {}
      state.decoder = null;
    }
  }

  async function streamFile(file) {
    latencyNote.textContent = "Decoding the file…";
    const ctx = captureContext();
    let decoded;
    try {
      decoded = await ctx.decodeAudioData(await file.arrayBuffer());
    } catch (error) {
      setError("Could not decode that audio file.");
      latencyNote.textContent = "";
      return;
    }

    // Resample to 16 kHz mono with the browser's own filter.
    const seconds = Math.min(180, Math.max(0.1, decoded.duration));
    const Offline =
      window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const offline = new Offline(
      1,
      Math.ceil(seconds * 16000),
      16000
    );
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    const rendered = await offline.startRendering();
    const samples = rendered.getChannelData(0);

    const frame = new Int16Array(320);
    let sent = 0;
    latencyNote.textContent = "Streaming the file…";

    for (let i = 0; i < samples.length; i += 320) {
      if (state.fileStop || !state.ready) break;
      const end = Math.min(i + 320, samples.length);
      for (let j = 0; j < 320; j += 1) {
        const value = i + j < end ? samples[i + j] : 0;
        const clamped = Math.max(-1, Math.min(1, value));
        frame[j] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
      }
      if (state.micWs && state.micWs.readyState === WebSocket.OPEN) {
        state.micWs.send(frame.buffer.slice(0));
      }
      state.inputSec += 320 / 16000;
      sent += 320;
      if (sent % (16000 * 2) === 0) {
        const pct = Math.min(100, Math.round((sent / samples.length) * 100));
        latencyNote.textContent = `Streaming the file… ${pct}%`;
      }
      await sleep(20);
    }

    // Trailing silence lets the VAD close the last utterance before you stop.
    if (!state.fileStop && state.ready) {
      const silence = new Int16Array(320);
      for (let i = 0; i < 75 && !state.fileStop; i += 1) {
        if (state.micWs && state.micWs.readyState === WebSocket.OPEN) {
          state.micWs.send(silence.buffer.slice(0));
        }
        state.inputSec += 320 / 16000;
        await sleep(20);
      }
    }

    if (!state.fileStop) {
      latencyNote.textContent = "File finished — waiting for the translation.";
    }
  }

  async function startTest(mode = "mic", file = null) {
    setError("");
    const key = adminKey.value.trim();
    if (!key) {
      setError("Enter the admin key from backend/.env.");
      return;
    }
    localStorage.setItem("translatorAdminKey", key);
    startButton.disabled = true;

    if (mode === "mic" && !(navigator.mediaDevices && navigator.mediaDevices.getUserMedia)) {
      setError(
        "This browser blocks the microphone on plain HTTP. Open http://localhost:8000/test on the server, or replay an audio file below."
      );
      startButton.disabled = false;
      return;
    }
    // Create/resume playback inside the gesture, before any await.
    playContext();
    state.mode = mode;
    state.fileStop = false;
    state.fileProgress = 0;

    let token = null;
    try {
      const response = await fetch("/api/mic/token", {
        method: "POST",
        headers: { "X-Admin-Key": key },
      });
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(detail.detail || "Could not start the broadcast.");
      }
      token = (await response.json()).token;
    } catch (error) {
      setError(error.message || "Could not start the broadcast.");
      startButton.disabled = false;
      return;
    }

    try {
      if (mode === "mic") await loadWorklet();

      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wantsOpus = await opusSupported();

      const listener = new WebSocket(
        `${proto}//${window.location.host}/ws/listen?codec=${
          wantsOpus ? "opus" : "pcm"
        }`
      );
      listener.binaryType = "arraybuffer";
      state.listenWs = listener;
      setCodec("pcm");
      state.opusTs = 0;
      state.nextTime = 0;

      listener.onmessage = (event) => {
        if (typeof event.data === "string") {
          handleListenerText(event.data);
        } else if (state.codec === "opus") {
          playOpus(event.data);
        } else {
          playPcm(event.data);
        }
      };

      listener.onopen = () => {
        connState.textContent = "Waiting";
      };

      if (mode === "mic") {
        await startCapture(deviceSelect.value);
      }

      const mic = new WebSocket(
        `${proto}//${window.location.host}/ws/mic?token=${encodeURIComponent(
          token
        )}`
      );
      mic.binaryType = "arraybuffer";
      state.micWs = mic;
      state.micToken = token;

      mic.onmessage = (event) => {
        if (typeof event.data !== "string") return;
        let message;
        try {
          message = JSON.parse(event.data);
        } catch (_) {
          return;
        }
        if (message.type === "ready") {
          state.ready = true;
          state.startedAt = Date.now();
          connState.textContent = "Live";
          if (mode === "file" && file) {
            streamFile(file).catch((error) => {
              setError(error.message || "Could not stream that file.");
            });
          }
        } else if (message.type === "error") {
          setError(message.message || "Server rejected the microphone.");
          connState.textContent = "Error";
        }
      };

      mic.onclose = () => {
        state.ready = false;
        if (state.micToken) connState.textContent = "Disconnected";
      };

      setup.classList.add("hidden");
      livePanel.classList.remove("hidden");
      liveTitle.textContent = mode === "file" ? "Replaying." : "Recording.";
      connState.textContent = "Connecting";

      startPolling();
      startRenderLoop();
    } catch (error) {
      setError(error.message || "Microphone or connection failed.");
      startButton.disabled = false;
      stopCapture();
      closeSockets();
      if (token) {
        fetch("/api/mic", {
          method: "DELETE",
          headers: { Authorization: `Bearer ${token}` },
        }).catch(() => {});
      }
    } finally {
      startButton.disabled = false;
    }
  }

  async function endTest() {
    clearInterval(state.pollTimer);
    clearInterval(state.renderTimer);
    state.ready = false;
    state.fileStop = true;
    if (state.micToken) {
      try {
        await fetch("/api/mic", {
          method: "DELETE",
          headers: { Authorization: `Bearer ${state.micToken}` },
        });
      } catch (_) {}
    }
    state.micToken = null;
    stopCapture();
    closeSockets();
    if (state.captureCtx) {
      state.captureCtx.close().catch(() => {});
      state.captureCtx = null;
    }
    if (state.playCtx) {
      state.playCtx.close().catch(() => {});
      state.playCtx = null;
    }
    window.location.reload();
  }

  startButton.addEventListener("click", () => startTest("mic"));
  endButton.addEventListener("click", endTest);

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    fileInput.value = "";
    if (file) startTest("file", file);
  });

  muteButton.addEventListener("click", () => {
    state.muted = !state.muted;
    muteButton.textContent = state.muted ? "Unmute output" : "Mute output";
    muteButton.classList.toggle("danger", state.muted);
    if (state.muted && state.playCtx) {
      state.nextTime = state.playCtx.currentTime;
    }
  });

  deviceSelect.addEventListener("change", async () => {
    if (state.stream) {
      try {
        await startCapture(deviceSelect.value);
      } catch (error) {
        setError(error.message || "Could not switch microphone.");
      }
    }
  });

  window.addEventListener("beforeunload", (event) => {
    if (state.micWs) {
      event.preventDefault();
      event.returnValue = "";
    }
  });

  fetch("/healthz")
    .then((response) => response.json())
    .then((health) => {
      if (!health.pipeline || !health.pipeline.loaded) {
        setError(
          health.pipeline && health.pipeline.error
            ? `Pipeline not loaded: ${health.pipeline.error}`
            : "Pipeline not loaded yet."
        );
      }
    })
    .catch(() => {});

  listDevices();
})();
