/* Speaker (mic) app — captures 16 kHz PCM and streams it over a WebSocket. */
(() => {
  const $ = (sel) => document.querySelector(sel);

  const setup = $("#setup");
  const livePanel = $("#livePanel");
  const adminKey = $("#adminKey");
  const deviceSelect = $("#deviceSelect");
  const createButton = $("#createButton");
  const setupError = $("#setupError");
  const listenLink = $("#listenLink");
  const copyButton = $("#copyButton");
  const endButton = $("#endButton");
  const meterBar = $("#meterBar");
  const timerEl = $("#timer");
  const connState = $("#connState");
  const workerNote = $("#workerNote");
  const listenerCount = $("#listenerCount");

  const state = {
    ws: null,
    micToken: null,
    ready: false,
    startedAt: 0,
    timer: null,
    healthTimer: null,
    audioCtx: null,
    stream: null,
    source: null,
    filter: null,
    worklet: null,
    analyser: null,
    meterRaf: null,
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

  function setSetupError(message) {
    setupError.textContent = message || "";
  }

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

  function ensureAudio() {
    if (!state.audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      // Ask the browser to resample the microphone to 16 kHz with its own
      // anti-aliasing filter. The worklet still falls back to linear
      // interpolation if a browser ignores the requested rate.
      try {
        state.audioCtx = new Ctx({ sampleRate: 16000, latencyHint: "interactive" });
      } catch (_) {
        state.audioCtx = new Ctx();
      }
    }
    if (state.audioCtx.state === "suspended") {
      state.audioCtx.resume().catch(() => {});
    }
    return state.audioCtx;
  }

  async function loadWorklet() {
    const ctx = ensureAudio();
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
    const ctx = ensureAudio();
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
      if (!state.ready || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
      state.ws.send(event.data);
    };

    state.source.connect(state.filter);
    state.filter.connect(state.worklet);
    state.filter.connect(state.analyser);
    startMeter();
  }

  function startTimer() {
    state.startedAt = Date.now();
    clearInterval(state.timer);
    state.timer = setInterval(() => {
      const seconds = Math.floor((Date.now() - state.startedAt) / 1000);
      const mm = String(Math.floor(seconds / 60)).padStart(2, "0");
      const ss = String(seconds % 60).padStart(2, "0");
      timerEl.textContent = `${mm}:${ss}`;
    }, 500);
  }

  function startHealthPoll() {
    clearInterval(state.healthTimer);
    const poll = async () => {
      try {
        const [liveResponse, healthResponse] = await Promise.all([
          fetch("/api/live"),
          fetch("/healthz"),
        ]);
        const live = await liveResponse.json();
        const health = await healthResponse.json();

        listenerCount.textContent = String(live.listeners || 0);
        if (live.live) {
          connState.textContent = "Live";
        }

        const ok = health.pipeline && health.pipeline.loaded;
        workerNote.classList.toggle("hidden", Boolean(ok));
        if (!ok && health.pipeline) {
          workerNote.textContent =
            health.pipeline.error || "The GPU pipeline is not loaded.";
        }
      } catch (_) {
        workerNote.classList.remove("hidden");
      }
    };
    poll();
    state.healthTimer = setInterval(poll, 5000);
  }

  async function startBroadcast() {
    setSetupError("");
    const key = adminKey.value.trim();
    if (!key) {
      setSetupError("Enter the admin key from backend/.env.");
      return;
    }
    localStorage.setItem("translatorAdminKey", key);
    createButton.disabled = true;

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
      const data = await response.json();
      token = data.token;
    } catch (error) {
      setSetupError(error.message || "Could not start the broadcast.");
      createButton.disabled = false;
      return;
    }

    try {
      await loadWorklet();
      await startCapture(deviceSelect.value);

      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${proto}//${window.location.host}/ws/mic?token=${encodeURIComponent(
        token
      )}`;
      const ws = new WebSocket(url);
      ws.binaryType = "arraybuffer";
      state.ws = ws;
      state.micToken = token;

      ws.onmessage = (event) => {
        if (typeof event.data !== "string") return;
        let message;
        try {
          message = JSON.parse(event.data);
        } catch (_) {
          return;
        }
        if (message.type === "ready") {
          state.ready = true;
          connState.textContent = "Live";
        } else if (message.type === "error") {
          setSetupError(message.message || "Server rejected the microphone.");
          connState.textContent = "Error";
        }
      };

      ws.onclose = () => {
        state.ready = false;
        connState.textContent = "Disconnected";
      };

      ws.onerror = () => {
        connState.textContent = "Error";
      };

      listenerCount.textContent = "0";
      listenLink.textContent = `${window.location.origin}/`;

      setup.classList.add("hidden");
      livePanel.classList.remove("hidden");
      connState.textContent = "Connecting";

      startTimer();
      startHealthPoll();
      listDevices();
    } catch (error) {
      setSetupError(error.message || "Microphone or connection failed.");
      createButton.disabled = false;
      stopCapture();
      if (state.ws) {
        try {
          state.ws.close();
        } catch (_) {}
        state.ws = null;
      }
      if (token) {
        fetch("/api/mic", {
          method: "DELETE",
          headers: { Authorization: `Bearer ${token}` },
        }).catch(() => {});
      }
    } finally {
      createButton.disabled = false;
    }
  }

  async function endBroadcast() {
    if (!state.micToken) return;
    state.ready = false;
    try {
      await fetch("/api/mic", {
        method: "DELETE",
        headers: { Authorization: `Bearer ${state.micToken}` },
      });
    } catch (_) {}
    if (state.ws) {
      try {
        state.ws.close();
      } catch (_) {}
      state.ws = null;
    }
    clearInterval(state.timer);
    clearInterval(state.healthTimer);
    stopCapture();
    if (state.audioCtx) {
      state.audioCtx.close().catch(() => {});
      state.audioCtx = null;
    }
    state.micToken = null;
    window.location.reload();
  }

  createButton.addEventListener("click", startBroadcast);
  endButton.addEventListener("click", endBroadcast);

  copyButton.addEventListener("click", async () => {
    const link = `${window.location.origin}/`;
    try {
      await navigator.clipboard.writeText(link);
      copyButton.textContent = "Copied";
      setTimeout(() => {
        copyButton.textContent = "Copy link";
      }, 1500);
    } catch (_) {
      window.prompt("Copy this link", link);
    }
  });

  deviceSelect.addEventListener("change", async () => {
    if (state.stream) {
      try {
        await startCapture(deviceSelect.value);
      } catch (error) {
        setSetupError(error.message || "Could not switch microphone.");
      }
    }
  });

  window.addEventListener("beforeunload", (event) => {
    if (state.ws) {
      event.preventDefault();
      event.returnValue = "";
    }
  });

  listDevices();
})();
