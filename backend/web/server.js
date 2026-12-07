/* Server dashboard — pipeline, broadcast and recordings. */
(() => {
  const $ = (sel) => document.querySelector(sel);

  const gate = $("#gate");
  const dashboard = $("#dashboard");
  const gateForm = $("#gateForm");
  const adminKey = $("#adminKey");
  const gateError = $("#gateError");
  const statsEl = $("#stats");
  const broadcastEl = $("#broadcast");
  const broadcastMeta = $("#broadcastMeta");
  const recordingsEl = $("#recordings");
  const recCount = $("#recCount");
  const updated = $("#updated");
  const refreshButton = $("#refreshButton");

  const state = {
    key: localStorage.getItem("linguaAdminKey") || "",
    timer: null,
    loading: false,
  };

  adminKey.value = state.key;

  function setGateError(message) {
    gateError.textContent = message || "";
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function showDashboard() {
    gate.classList.add("hidden");
    dashboard.classList.remove("hidden");
    clearInterval(state.timer);
    state.timer = setInterval(load, 5000);
  }

  function showGate(message) {
    clearInterval(state.timer);
    state.timer = null;
    dashboard.classList.add("hidden");
    gate.classList.remove("hidden");
    if (message) setGateError(message);
  }

  function formatDuration(seconds) {
    const total = Math.max(0, Math.round(seconds || 0));
    const mm = String(Math.floor(total / 60)).padStart(2, "0");
    const ss = String(total % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function renderStats(data) {
    statsEl.textContent = "";
    const pipeline = data.pipeline || {};
    const opus = data.opus || {};
    const broadcast = data.broadcast || {};

    const cards = [
      {
        k: "Pipeline",
        v: pipeline.loaded ? "Ready" : "Error",
        small: true,
        title: pipeline.error || "",
      },
      {
        k: "Transport",
        v: opus.available ? "Opus 24k" : "PCM 16k",
        small: true,
        title: opus.error || "",
      },
      {
        k: "Broadcast",
        v: broadcast.live ? "Live" : "Off",
        small: true,
      },
      { k: "Listeners", v: String(broadcast.listeners || 0), small: false },
    ];

    for (const card of cards) {
      const node = el("div", "stat-card");
      node.appendChild(el("span", "k", card.k));
      const value = el("span", "v" + (card.small ? " small" : ""), card.v);
      if (card.title) value.title = card.title;
      node.appendChild(value);
      statsEl.appendChild(node);
    }
  }

  function renderBroadcast(data) {
    const broadcast = data.broadcast || {};
    broadcastEl.textContent = "";

    if (!broadcast.live) {
      broadcastMeta.textContent = "";
      broadcastEl.appendChild(el("p", "empty", "No active broadcast."));
      return;
    }

    broadcastMeta.textContent = broadcast.session || "";
    const row = el("div", "list-row");
    const main = el("div", "main");
    main.appendChild(el("div", "title", "On air"));
    const bits = [
      `${broadcast.listeners} listening`,
      `${broadcast.segments} segments`,
      `${broadcast.codec || "pcm"} audio`,
    ];
    if (broadcast.started_at) {
      const elapsed = Date.now() / 1000 - broadcast.started_at;
      bits.push(formatDuration(elapsed));
    }
    if (broadcast.dropped) bits.push(`${broadcast.dropped} dropped`);
    main.appendChild(el("div", "sub", bits.join(" · ")));
    row.appendChild(main);

    const actions = el("div", "actions");
    const end = el("button", "btn ghost small", "End");
    end.type = "button";
    end.addEventListener("click", endBroadcast);
    actions.appendChild(end);
    row.appendChild(actions);
    broadcastEl.appendChild(row);
  }

  function renderRecordings(sessions) {
    recordingsEl.textContent = "";
    recCount.textContent = sessions.length ? `${sessions.length} saved` : "";

    if (!sessions.length) {
      recordingsEl.appendChild(el("p", "empty", "No recordings yet."));
      return;
    }

    for (const row of sessions) {
      const meta = row.meta || {};
      const node = el("div", "list-row");
      const main = el("div", "main");
      main.appendChild(el("div", "title", row.session));
      const bits = [];
      if (meta.duration_s) bits.push(`${Math.round(meta.duration_s)}s`);
      if (meta.segments !== undefined) bits.push(`${meta.segments} segments`);
      main.appendChild(el("div", "sub", bits.join(" · ") || "session"));
      node.appendChild(main);

      const actions = el("div", "actions");
      const audioFiles = (row.files || []).filter(
        (name) => name.endsWith(".opus") || name.endsWith(".wav")
      );
      for (const file of audioFiles) {
        const link = el(
          "button",
          "link",
          file.replace(".opus", "").replace(".wav", "")
        );
        link.type = "button";
        link.title = `Download ${file}`;
        link.addEventListener("click", () => download(row.session, file));
        actions.appendChild(link);
      }
      const transcript = (row.files || []).find((name) => name.endsWith(".jsonl"));
      if (transcript) {
        const link = el("button", "link", "text");
        link.type = "button";
        link.title = "Download transcript";
        link.addEventListener("click", () => download(row.session, transcript));
        actions.appendChild(link);
      }
      node.appendChild(actions);
      recordingsEl.appendChild(node);
    }
  }

  async function load() {
    if (state.loading || !state.key) return;
    state.loading = true;
    try {
      const headers = { "X-Admin-Key": state.key };
      const [overviewResponse, recordingsResponse] = await Promise.all([
        fetch("/api/admin/overview", { headers }),
        fetch("/api/admin/recordings", { headers }),
      ]);

      if (overviewResponse.status === 401) {
        showGate("Wrong admin key.");
        return;
      }
      if (!overviewResponse.ok || !recordingsResponse.ok) {
        throw new Error("Could not load server state.");
      }

      const overview = await overviewResponse.json();
      const recordings = await recordingsResponse.json();

      renderStats(overview);
      renderBroadcast(overview);
      renderRecordings(recordings.sessions || []);
      updated.textContent = `Updated ${new Date().toLocaleTimeString()}`;
      dashboard.classList.remove("hidden");
    } catch (error) {
      setGateError(error.message || "Could not load server state.");
    } finally {
      state.loading = false;
    }
  }

  async function endBroadcast() {
    if (!state.key) return;
    try {
      await fetch("/api/admin/broadcast", {
        method: "DELETE",
        headers: { "X-Admin-Key": state.key },
      });
    } catch (_) {}
    await load();
  }

  async function download(session, file) {
    if (!state.key) return;
    try {
      const response = await fetch(
        `/api/admin/recordings/${encodeURIComponent(session)}/${encodeURIComponent(
          file
        )}`,
        { headers: { "X-Admin-Key": state.key } }
      );
      if (!response.ok) return;
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = file;
      anchor.click();
      URL.revokeObjectURL(url);
    } catch (_) {}
  }

  gateForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const key = adminKey.value.trim();
    if (!key) {
      setGateError("Enter the admin key.");
      return;
    }
    state.key = key;
    localStorage.setItem("linguaAdminKey", key);
    setGateError("");
    await load();
    if (!dashboard.classList.contains("hidden")) {
      showDashboard();
    }
  });

  refreshButton.addEventListener("click", () => load());

  if (state.key) {
    load().then(() => {
      if (!dashboard.classList.contains("hidden")) showDashboard();
    });
  }
})();
