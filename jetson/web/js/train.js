// Záložka Trénink: trénovací počítač, průběh, grafy, metriky a modely na Jetsonu.
(() => {
  const PHASES = [["sync", "Stažení dat"], ["prepare", "Příprava"], ["train", "Trénink"], ["eval", "Vyhodnocení"],
                  ["export", "Export ONNX"], ["upload", "Nahrání"], ["build", "Převod TensorRT"], ["ready", "Hotovo"]];
  const MIN_SAMPLES = 50;
  let lastHistKey = "";

  // --- graf (jedna osa y, tenké čáry, tooltip s crosshairem) -----------------------------------
  function lineChart(el, title, series, fmt) {
    el.innerHTML = '<div class="small" style="margin-bottom:2px"><b>' + title + "</b></div>" +
      (series.length > 1 ? '<div class="legend">' + series.map((s) => '<span><i style="background:' + s.color + '"></i>' + s.name + "</span>").join("") + "</div>" : "") +
      '<canvas></canvas><div class="tip"></div>';
    const c = el.querySelector("canvas"), tip = el.querySelector(".tip");
    const dpr = window.devicePixelRatio || 1;
    const W = c.clientWidth, H = c.clientHeight;
    c.width = W * dpr; c.height = H * dpr;
    const ctx = c.getContext("2d");
    ctx.scale(dpr, dpr);
    const n = Math.max(...series.map((s) => s.values.length));
    if (!n) { ctx.fillStyle = "#8d8c84"; ctx.font = "12px system-ui"; ctx.fillText("Graf se ukáže po první epoše.", 10, H / 2); return; }
    const all = series.flatMap((s) => s.values.filter((v) => v != null));
    const ymax = Math.max(...all) * 1.08 || 1;
    const L = 44, R = 52, T = 8, B = 22;
    const X = (i) => L + (n === 1 ? (W - L - R) / 2 : i * (W - L - R) / (n - 1));
    const Y = (v) => T + (1 - v / ymax) * (H - T - B);
    ctx.font = "11px system-ui"; ctx.fillStyle = "#8d8c84"; ctx.strokeStyle = "#2f2f2c"; ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {  // jemná mřížka
      const v = ymax * k / 4, y = Y(v);
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(W - R, y); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(fmt(v), L - 6, y + 4);
    }
    ctx.textAlign = "center";
    const step = Math.max(1, Math.ceil(n / 8));
    for (let i = 0; i < n; i += step) ctx.fillText(String(i + 1), X(i), H - 6);
    for (const s of series) {
      ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.beginPath();
      s.values.forEach((v, i) => { if (v == null) return; i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)); });
      ctx.stroke();
      const li = s.values.length - 1;  // přímý popisek na konci čáry
      if (li >= 0 && s.values[li] != null) {
        ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(X(li), Y(s.values[li]), 4, 0, 7); ctx.fill();
        ctx.fillStyle = "#c3c2b7"; ctx.textAlign = "left";
        ctx.fillText(fmt(s.values[li]), X(li) + 8, Y(s.values[li]) + 4);  // jméno řady je v legendě
      }
    }
    const base = ctx.getImageData(0, 0, c.width, c.height);
    c.onmousemove = (e) => {
      const r = c.getBoundingClientRect(), mx = e.clientX - r.left;
      const i = Math.max(0, Math.min(n - 1, Math.round(n === 1 ? 0 : (mx - L) / ((W - L - R) / (n - 1)))));
      ctx.putImageData(base, 0, 0);
      ctx.strokeStyle = "#8d8c84"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(X(i), T); ctx.lineTo(X(i), H - B); ctx.stroke();
      tip.style.display = "block";
      tip.innerHTML = "Epocha " + (i + 1) + "<br>" + series.map((s) => (series.length > 1 ? s.name + ": " : "") + (s.values[i] == null ? "–" : fmt(s.values[i]))).join("<br>");
      tip.style.left = Math.min(X(i) + 10, W - 140) + "px"; tip.style.top = "40px";
    };
    c.onmouseleave = () => { ctx.putImageData(base, 0, 0); tip.style.display = "none"; };
  }

  function drawCharts(hist) {
    const key = JSON.stringify(hist) + App.tab;
    if (key === lastHistKey) return;
    lastHistKey = key;
    lineChart($("chartLoss"), "Loss (chyba, kterou síť minimalizuje)", [
      { name: "trénink", color: "var(--series-1)", values: hist.map((h) => h.train_loss) },
      { name: "validace", color: "var(--series-2)", values: hist.map((h) => h.val_loss) },
    ].map((s) => Object.assign(s, { color: getComputedStyle(document.body).getPropertyValue(s.color.slice(4, -1)).trim() })), (v) => v.toFixed(3));
    lineChart($("chartMae"), "Chyba polohy čáry na validaci (MAE, 0,05 = 2,5 % šířky obrazu)", [
      { name: "MAE", color: getComputedStyle(document.body).getPropertyValue("--series-1").trim(), values: hist.map((h) => h.val_mae) },
    ], (v) => v.toFixed(3));
  }

  // --- metriky ---------------------------------------------------------------------------------
  const pct = (v) => (v == null ? "–" : (v * 100).toFixed(1) + " %");
  const num = (v) => (v == null ? "–" : v.toFixed(3));
  function renderMetrics(m) {
    if (!m) return;
    let h = '<p class="small muted" style="margin:0 0 8px">Chyba polohy = průměrná odchylka bodu čáry od popisku (−1…1 přes šířku obrazu, menší je lepší). ' +
      "Kontrast (CV) je původní algoritmus bez AI – srovnání na stejných zkontrolovaných snímcích.</p>";
    h += "<table><tr><th>Podlaha</th><th>Část</th><th class='num'>Snímků</th><th class='num'>Chyba polohy AI</th><th class='num'>Chyba polohy CV</th>" +
      "<th class='num'>Přítomnost čáry AI</th><th class='num'>Přítomnost čáry CV</th><th class='num'>Překážka F1 (AI)</th></tr>";
    for (const r of m.per_floor || []) {
      h += "<tr><td>" + esc(r.name) + "</td><td>" + (r.split === "test" ? "<b>test (neviděná)</b>" : r.split) + "</td><td class='num'>" + r.n +
        "</td><td class='num'><b>" + num(r.ai_mae) + "</b></td><td class='num'>" + num(r.cv_mae) + "</td><td class='num'>" + pct(r.ai_presence_acc) +
        "</td><td class='num'>" + pct(r.cv_presence_acc) + "</td><td class='num'>" + pct(r.blocked_f1) + "</td></tr>";
    }
    h += "</table>";
    const b = m.blocked || {};
    h += '<p class="small" style="margin:10px 0 0">Překážka (validace + test): přesnost ' + pct(b.accuracy) + ", precision " + pct(b.precision) +
      ", recall " + pct(b.recall) + ", F1 " + pct(b.f1) + " · trénink " + (m.n_train || 0) + " snímků, validace " + (m.n_val || 0) +
      ", test " + (m.n_test || 0) + " · " + esc(m.device || "") + (m.train_time_s ? " · " + fmtDur(m.train_time_s) : "") + "</p>";
    $("metrics").innerHTML = h;
    $("metrics").classList.remove("muted");
  }

  // --- modely ----------------------------------------------------------------------------------
  function renderModels(list) {
    if (!list.length) { $("modelsTable").innerHTML = '<span class="muted">Zatím žádný model.</span>'; return; }
    let h = "<table><tr><th>Model</th><th>Odkud</th><th class='num'>Chyba val</th><th class='num'>Chyba test</th><th class='num'>Latence Nano</th><th>Stav</th><th></th></tr>";
    for (const m of list) {
      const s = m.summary || {};
      const state = m.state === "ready" ? (m.active ? statusBox("good", "Aktivní") : "Připraveno")
        : m.state === "building" ? statusBox("warning", "Převádí se…") : statusBox("critical", esc(m.msg || "Chyba"));
      h += "<tr><td>" + m.id + "<div class='small muted'>" + fmtTime(m.created) + "</div></td><td class='small'>" + esc(m.device || m.source || "–") +
        "</td><td class='num'>" + num(s.val_mae) + "</td><td class='num'>" + num(s.test_mae) + "</td><td class='num'>" +
        (m.latency_ms != null ? m.latency_ms.toFixed(1) + " ms" : "–") + "</td><td>" + state + "</td><td><div class='row'>" +
        (m.state === "ready" && !m.active ? "<button data-act='activate' data-id='" + m.id + "' class='primary small'>Použít</button>" : "") +
        "<button data-act='delete' data-id='" + m.id + "' class='danger small'>Smazat</button></div></td></tr>";
    }
    $("modelsTable").innerHTML = h + "</table>";
  }
  $("modelsTable").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-act]");
    if (!b) return;
    if (b.dataset.act === "delete" && !confirm("Smazat model " + b.dataset.id + "?")) return;
    try { await api("/api/models/" + b.dataset.act, { id: b.dataset.id }); } catch (err) { alert(err.message); }
    pollStatus();
  });
  $("upFile").addEventListener("change", async () => {
    const f = $("upFile").files[0];
    if (!f) return;
    const meta = btoa(unescape(encodeURIComponent(JSON.stringify({ source: "ruční nahrání", device: "soubor " + f.name }))));
    const r = await fetch("/api/models/upload", { method: "POST", body: f, headers: { "X-Model-Meta": meta } });
    const d = await r.json().catch(() => ({}));
    if (!d.ok) alert(d.msg || "Nahrání selhalo");
    $("upFile").value = "";
    pollStatus();
  });

  // --- průběh úlohy ----------------------------------------------------------------------------
  function render(st) {
    const tr = st.train.trainer, job = st.train.job, d = st.data;
    const online = tr && tr.online;
    $("trainerStatus").innerHTML = online
      ? statusBox("good", "Připojeno: <b>" + esc(tr.device) + "</b> (" + esc(tr.host) + ", PyTorch " + esc(tr.torch) + ")")
      : statusBox("warning", tr ? "Trénovací počítač se naposledy ozval před " + fmtDur(tr.ago) + "." : "Trénovací počítač zatím není připojený.");
    $("trainerHelp").classList.toggle("hidden", !!online);

    const unchecked = $("tUnchecked").checked;
    const nTrain = unchecked ? d.floors.filter((f) => f.role === "train").reduce((a, f) => a + f.stats.count, 0) : d.train_checked;
    const running = job && (job.state === "queued" || job.state === "running");
    let ready;
    if (nTrain < MIN_SAMPLES) ready = statusBox("critical", "Málo dat: " + nTrain + " " + (unchecked ? "" : "zkontrolovaných ") + "snímků z trénovacích podlah, potřeba aspoň " + MIN_SAMPLES + ".");
    else if (d.overall_todo.length) ready = statusBox("warning", nTrain + " snímků k tréninku. Pro finální model ještě chybí: " + d.overall_todo.map(esc).join(", ") + ".");
    else ready = statusBox("good", nTrain + " snímků k tréninku, dat je dost.");
    $("dataReady").innerHTML = ready;
    $("tStart").disabled = running || !online || nTrain < MIN_SAMPLES;
    $("tCancel").classList.toggle("hidden", !running);

    if (!job) {
      $("jobMsg").innerHTML = '<span class="muted">Zatím žádný trénink.</span>';
      $("phases").innerHTML = ""; setBar("jobBar", 0); drawCharts([]); renderModels(st.models);
      return;
    }
    const model = job.model_id ? st.models.find((m) => m.id === job.model_id) : null;
    let phase = job.phase, msg = job.msg, kind = "info", prog = job.progress || 0;
    if (job.state === "done" && model) {
      if (model.state === "building") { phase = "build"; msg = model.msg; kind = "warning"; prog = 0.97; }
      else if (model.state === "ready") { phase = "ready"; msg = "Hotovo – model " + model.id + " je na Jetsonu" + (model.active ? " a používá se. Zapni v Jízdě „Detekce: AI“." : ", aktivuj ho dole."); kind = "good"; prog = 1; }
      else { phase = "build"; msg = model.msg; kind = "critical"; }
    } else if (job.state === "error") kind = "critical";
    else if (job.state === "cancelled") kind = "warning";
    const idx = PHASES.findIndex((p) => p[0] === phase);
    $("phases").innerHTML = PHASES.map((p, i) => '<span class="phase ' + (i < idx || phase === "ready" ? "done" : i === idx ? "now" : "") + '">' + p[1] + "</span>").join("");
    setBar("jobBar", prog);
    $("jobMsg").innerHTML = statusBox(kind, esc(msg || ""));
    $("jobEta").textContent = running && job.eta_s ? "zbývá ~" + fmtDur(job.eta_s) : "";
    drawCharts(job.history || []);
    renderMetrics(job.metrics);
    renderModels(st.models);
  }
  App.on("status", (st) => { if (App.tab === "trenink") render(st); });
  App.on("tab", (tab) => { if (tab === "trenink") lastHistKey = ""; });

  $("tStart").onclick = async () => {
    try { await api("/api/train/start", { epochs: parseInt($("tEpochs").value, 10), include_unchecked: $("tUnchecked").checked }); }
    catch (err) { alert(err.message); }
    pollStatus();
  };
  $("tCancel").onclick = async () => { await api("/api/train/cancel", {}); pollStatus(); };
})();
