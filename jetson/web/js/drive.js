// Záložka Jízda: Xbox ovladač (Gamepad API), živý obraz, autopilot, nahrávání dat.
(() => {
  const SPEEDS = [0.25, 0.5, 0.75, 1.0];
  const DEADZONE = 0.1;
  const BTN = { A: 0, B: 1, X: 2, Y: 3, LB: 4, LT: 6, RT: 7, LEFT: 14, RIGHT: 15 };
  let speedIdx = 0, locked = false, auto = false, recording = false, blockedUi = false;
  let trim = parseFloat(localStorage.getItem("trim") || "0");
  let prevButtons = [], inFlight = false, lastOk = 0, active = false;

  // --- nastavení autopilota ----------------------------------------------------------
  const DEFAULTS = { speed: 0.2, min_throttle: 0.22, ai_smooth: 0.5, retrace: true, avoid: false, avoid_side: "auto", avoid_scale: 1.0, kp: 1.0, kd: 0.08, contrast: 40, invert: false, overlay: true, ai: false, stop_obstacle: true };
  const line = Object.assign({}, DEFAULTS, JSON.parse(localStorage.getItem("line3") || "{}"));
  for (const k in DEFAULTS) if (line[k] === undefined) line[k] = DEFAULTS[k];
  const save = () => localStorage.setItem("line3", JSON.stringify(line));
  for (const [id, key, label] of [["lSpeed", "speed", "speedV"], ["lMinThr", "min_throttle", "minThrV"], ["lSmooth", "ai_smooth", "smoothV"], ["lAvoidScale", "avoid_scale", "avoidScaleV"], ["lKp", "kp", "kpV"], ["lKd", "kd", "kdV"], ["lThr", "contrast", "thrV"]]) {
    const el = $(id);
    el.value = line[key];
    $(label).textContent = line[key];
    el.addEventListener("input", () => { line[key] = parseFloat(el.value); $(label).textContent = el.value; save(); });
  }
  for (const [id, key] of [["lInv", "invert"], ["lOverlay", "overlay"], ["lStopObs", "stop_obstacle"], ["lRetrace", "retrace"], ["lAvoid", "avoid"]]) {
    const el = $(id);
    el.checked = line[key];
    el.addEventListener("change", () => { line[key] = el.checked; save(); });
  }
  $("lAvoidSide").value = line.avoid_side;
  $("lAvoidSide").addEventListener("change", () => { line.avoid_side = $("lAvoidSide").value; save(); });
  $("detSel").value = line.ai ? "ai" : "kontrast";
  $("detSel").addEventListener("change", () => { line.ai = $("detSel").value === "ai"; save(); });

  function setAuto(on) {
    auto = on;
    $("autoBtn").textContent = "AUTOPILOT: " + (on ? "ZAP" : "VYP") + " (Y)";
    $("autoBtn").classList.toggle("on", on);
  }
  function setRec(on) {
    recording = on;
    $("recBtn").classList.toggle("on", on);
    if (!on) $("recBtn").textContent = "⏺ Nahrávat (X)";
  }
  $("autoBtn").onclick = () => setAuto(!auto);
  $("recBtn").onclick = () => setRec(!recording);
  const bb = $("blockedBtn");
  bb.addEventListener("pointerdown", () => { blockedUi = true; });
  ["pointerup", "pointerleave", "pointercancel"].forEach((ev) => bb.addEventListener(ev, () => { blockedUi = false; }));

  // --- zobrazení stavu ----------------------------------------------------------------
  function showDrive(st) {
    const ls = $("lineState");
    const lost = { drzi: "Čára ztracená", couva: "Hledám čáru – couvám", hleda: "Hledám čáru", stoji: "Čára nenalezena – stojím",
                   navrat: "Couvám po své stopě", zaseknuto: "Stojím – postav auto na čáru, samo se rozjede",
                   objizdi: "Objíždím překážku" };
    if (st.blocked) { ls.textContent = "Překážka na trase" + (st.blocked_p != null ? " (" + Math.round(st.blocked_p * 100) + " %)" : ""); ls.style.color = "var(--serious)"; }
    else if (st.auto && (st.mode === "navrat" || st.mode === "zaseknuto" || st.mode === "hleda" || st.mode === "objizdi")) {
      ls.textContent = "↩ " + lost[st.mode] + (st.note ? " – " + st.note : ""); ls.style.color = "var(--warning)";
    }
    else if (st.found) { ls.textContent = "✓ Čára: " + (st.error >= 0 ? "+" : "") + st.error.toFixed(2) + (st.detector === "ai" ? " (AI)" : " (kontrast)"); ls.style.color = "var(--text)"; }
    else { ls.textContent = "✕ " + ((st.auto && lost[st.mode]) || "Čára nenalezena"); ls.style.color = "var(--serious)"; }
    const avoiding = st.auto && st.mode === "objizdi";
    $("obstacleBanner").textContent = avoiding ? "↪ OBJÍŽDÍM PŘEKÁŽKU" : "⛔ PŘEKÁŽKA – stojím";
    $("obstacleBanner").classList.toggle("hidden", !(avoiding || (st.blocked && st.auto && line.stop_obstacle)));

    let t = "";
    const ai = st.ai;
    if (line.ai) {
      if (!ai.available) t = "AI model ještě není – jede se podle kontrastu. Natrénuj ho v záložce Trénink.";
      else if (ai.error) t = ai.error;
      else if (!ai.ready) t = "Načítám AI model… (zatím kontrast)";
      else t = "AI model " + ai.model + (ai.ms != null ? " · " + ai.ms + " ms/snímek" : "") +
               (st.blocked_p != null ? " · překážka " + Math.round(st.blocked_p * 100) + " %" : "");
    }
    $("aiState").textContent = t;
    $("fps").textContent = st.fps ? st.fps.toFixed(0) + " /s" : "–";
    $("motion").textContent = st.motion == null ? "–" : st.motion.toFixed(1);
    if (recording) $("recBtn").textContent = "⏹ Nahrávám: " + st.recorded + " snímků";
    $("recNote").textContent = recording ? (st.record_note || (st.blocked_held ? "Ukládám jako PŘEKÁŽKA." : "Ukládám 5 snímků/s.")) : "";
    bb.classList.toggle("on", st.blocked_held);
  }

  App.on("status", (st) => {
    const fl = st.data.floors.find((f) => f.current);
    $("recFloorLink").textContent = "Podlaha: " + (fl ? fl.name : "vyber →");
    if (fl) {
      setBar("recFloorBar", fl.progress);
      $("recFloorText").textContent = fl.done ? "✓ Podlaha hotová" : "Chybí: " + fl.todo.slice(0, 2).join(", ");
    } else {
      setBar("recFloorBar", 0);
      $("recFloorText").textContent = "Nejdřív přidej / vyber podlahu v záložce Data.";
    }
    if (App.tab !== "jizda") showDrive(st.drive);
  });

  // --- kamera --------------------------------------------------------------------------
  const video = $("video");
  let camBroken = false;
  const startStream = () => { video.src = "/stream?t=" + Date.now(); };
  video.addEventListener("load", () => { $("camMsg").style.display = "none"; });
  setInterval(() => {
    if (!active) return;
    fetch("/camera").then((r) => r.json()).then((c) => {
      if (c.error) { camBroken = true; $("camMsg").style.display = "block"; $("camMsg").textContent = c.error; }
      else if (camBroken) { camBroken = false; startStream(); }
    }).catch(() => { camBroken = true; });
  }, 3000);

  App.on("tab", (tab) => {
    const was = active;
    active = tab === "jizda";
    if (active && !was) startStream();
    if (!active && was) {
      video.src = "";  // uvolní kameru
      setAuto(false); setRec(false);
      navigator.sendBeacon("/stop");
    }
  });

  // --- ovladač ---------------------------------------------------------------------------
  const dz = (v) => Math.abs(v) < DEADZONE ? 0 : Math.sign(v) * (Math.abs(v) - DEADZONE) / (1 - DEADZONE);
  function padStatus(text, kind) { const el = $("padStatus"); el.textContent = text; el.className = "ov " + kind; }
  function drawBar(id, v) {
    const bar = $(id), w = Math.abs(v) * 50;
    bar.style.width = w + "%";
    bar.style.left = (v >= 0 ? 50 : 50 - w) + "%";
  }
  const pressed = (gp, i) => gp.buttons[i] && gp.buttons[i].pressed && !prevButtons[i];
  function getPad() {
    for (const gp of navigator.getGamepads ? navigator.getGamepads() : []) if (gp && gp.connected) return gp;
    return null;
  }

  function send(steering, throttle, blocked) {
    if (inFlight) return;
    inFlight = true;
    const t0 = performance.now(), sentAuto = auto;
    fetch("/cmd", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ steering, throttle, offset: trim, auto, overlay: line.overlay, line, record: recording, blocked }),
    }).then((r) => { if (!r.ok) throw new Error(r.status); lastOk = performance.now(); return r.json(); })
      .then((st) => {
        showDrive(st);
        // Jetson autopilota vypnul sám (pojistka) – jen pokud tento povel autopilota zapínal
        if (auto && sentAuto && !st.auto) setAuto(false);
        $("ping").textContent = Math.round(lastOk - t0) + " ms";
      })
      .catch(() => { $("ping").textContent = "nedostupný"; })
      .finally(() => { inFlight = false; });
  }

  function tick() {
    if (!active) return;
    const gp = getPad();
    if (!gp) {
      drawBar("steerBar", 0); drawBar("thrBar", 0);
      if (auto || recording || blockedUi) {
        padStatus(auto ? "Autopilot jede (bez ovladače) – zastavíš tlačítkem AUTOPILOT." : "Bez ovladače – auto stojí.", "good");
        send(0, 0, blockedUi);
      } else {
        padStatus("Připoj ovladač k tomuto počítači a zmáčkni na něm libovolné tlačítko.", "warning");
      }
      return;
    }
    if (pressed(gp, BTN.A)) speedIdx = (speedIdx + 1) % SPEEDS.length;
    if (pressed(gp, BTN.B)) { locked = !locked; if (locked) setAuto(false); }
    if (pressed(gp, BTN.Y) && !locked) setAuto(!auto);
    if (pressed(gp, BTN.X)) setRec(!recording);
    if (pressed(gp, BTN.LEFT)) trim = Math.round((trim - 0.02) * 100) / 100;
    if (pressed(gp, BTN.RIGHT)) trim = Math.round((trim + 0.02) * 100) / 100;
    localStorage.setItem("trim", trim);
    prevButtons = gp.buttons.map((b) => b.pressed);
    const blocked = blockedUi || !!(gp.buttons[BTN.LB] && gp.buttons[BTN.LB].pressed);

    const steering = -dz(gp.axes[0] || 0);
    const lt = gp.buttons[BTN.LT] ? gp.buttons[BTN.LT].value : 0;
    const rt = gp.buttons[BTN.RT] ? gp.buttons[BTN.RT].value : 0;
    let throttle = dz(rt) - dz(lt);
    const stick = -dz(gp.axes[3] || 0);
    if (Math.abs(stick) > Math.abs(throttle)) throttle = stick;
    throttle = locked ? 0 : throttle * SPEEDS[speedIdx];
    // převzetí řízení: výrazný plyn / brzda za jízdy autopilota ho vypne
    if (auto && Math.max(dz(rt), dz(lt), Math.abs(stick)) > 0.4) setAuto(false);

    $("speed").textContent = Math.round(SPEEDS[speedIdx] * 100) + " %";
    $("trim").textContent = (trim >= 0 ? "+" : "") + trim.toFixed(2);
    drawBar("steerBar", steering); drawBar("thrBar", throttle);

    const online = performance.now() - lastOk < 1000;
    if (gp.mapping !== "standard") padStatus("Ovladač „" + gp.id + "“ nemá standardní mapování – zkus Chrome.", "critical");
    else if (!online) padStatus("Ovladač OK, ale Jetson neodpovídá.", "critical");
    else if (locked) padStatus("STOP – zamčeno (B odemkne)", "critical");
    else if (auto) padStatus("AUTOPILOT – sleduje čáru (Y / plyn / B = převzít)", "good");
    else padStatus("Připojeno: " + gp.id, "good");
    send(locked ? 0 : steering, throttle, blocked);
  }

  window.addEventListener("pagehide", () => navigator.sendBeacon("/stop"));
  document.addEventListener("visibilitychange", () => { if (document.hidden) navigator.sendBeacon("/stop"); });
  setInterval(tick, 50);
})();
