// Záložka Labelování: kontrola a oprava popisků (poloha čáry v pásech, překážka).
(() => {
  const PER_PAGE = 48;
  let samples = [], view = [], bands = [], page = 0, current = -1, edit = null, editImg = null;

  function drawLabel(ctx, w, h, xs, cvXs) {
    bands.forEach(([y0, y1], i) => {
      ctx.fillStyle = i % 2 ? "rgba(0,255,255,.06)" : "rgba(0,255,255,.12)";
      ctx.fillRect(0, y0 * h, w, (y1 - y0) * h);
    });
    const pt = (x, i) => [(x + 1) / 2 * w, (bands[i][0] + bands[i][1]) / 2 * h];
    if (cvXs) {  // co našel kontrast – šedě, pro srovnání
      ctx.fillStyle = "rgba(200,200,200,.8)";
      cvXs.forEach((x, i) => { if (x === null) return; const [px, py] = pt(x, i); ctx.beginPath(); ctx.arc(px, py, Math.max(3, w / 140), 0, 7); ctx.fill(); });
    }
    const pts = xs.map((x, i) => (x === null ? null : pt(x, i))).filter(Boolean);
    ctx.strokeStyle = "#ff00ff"; ctx.lineWidth = Math.max(2, w / 220);
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke();
    ctx.fillStyle = "#ff2020";
    pts.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x, y, Math.max(3, w / 90), 0, 7); ctx.fill(); });
  }
  const loadImage = (name) => new Promise((res) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null); im.src = "/api/img/" + name + ".jpg"; });

  function disagree(s) {
    return s.xs.some((x, i) => {
      const c = s.cv_xs ? s.cv_xs[i] : x;
      return (x === null) !== (c === null) || (x !== null && Math.abs(x - c) > 0.15);
    });
  }

  function applyFilter() {
    const floor = $("lFloor").value, f = $("lFilter").value;
    const inFloor = samples.filter((s) => !floor || s.floor === floor);
    view = inFloor.filter((s) => {
      if (f === "unchecked") return !s.checked;
      if (f === "blocked") return s.blocked;
      if (f === "noline") return s.xs.every((x) => x === null);
      if (f === "disagree") return disagree(s);
      return true;
    });
    page = Math.min(page, Math.max(0, Math.ceil(view.length / PER_PAGE) - 1));
    const checked = inFloor.filter((s) => s.checked).length;
    $("lCount").textContent = checked + " / " + inFloor.length + " zkontrolováno";
    setBar("lProg", inFloor.length ? checked / inFloor.length : 0);
    renderGrid();
  }

  function renderGrid() {
    const grid = $("grid");
    grid.innerHTML = "";
    const start = page * PER_PAGE;
    const pageItems = view.slice(start, start + PER_PAGE);
    if (!pageItems.length) {
      grid.innerHTML = '<div class="muted" style="grid-column:1/-1;padding:30px;text-align:center">' +
        ($("lFilter").value === "unchecked" && samples.length ? "✓ Všechno zkontrolováno." : "Žádné snímky.") + "</div>";
    }
    pageItems.forEach((s, k) => {
      const tile = document.createElement("div");
      tile.className = "tile" + (s.checked ? " checked" : "");
      const c = document.createElement("canvas");
      c.width = 320; c.height = 180;
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = s.checked ? "✓" : "auto";
      tile.append(c, tag);
      if (s.blocked) { const t2 = document.createElement("span"); t2.className = "tag tag2"; t2.textContent = "PŘEKÁŽKA"; tile.append(t2); }
      tile.onclick = () => openEditor(start + k);
      grid.append(tile);
      loadImage(s.name).then((im) => {
        if (!im) return;
        const ctx = c.getContext("2d");
        ctx.drawImage(im, 0, 0, c.width, c.height);
        drawLabel(ctx, c.width, c.height, s.xs);
      });
    });
    const pages = Math.max(1, Math.ceil(view.length / PER_PAGE));
    $("pInfo").textContent = "strana " + (page + 1) + " / " + pages + " (" + view.length + " snímků)";
    $("lCheckPage").disabled = !pageItems.some((s) => !s.checked);
  }

  // --- editor ------------------------------------------------------------------------------
  async function openEditor(i) {
    if (i < 0 || i >= view.length) { closeEditor(); return; }
    current = i;
    const s = view[i];
    edit = { xs: s.xs.slice(), blocked: !!s.blocked };
    $("editor").style.display = "flex";
    const fl = (App.status && App.status.data.floors.find((f) => f.id === s.floor)) || {};
    $("eInfo").textContent = (i + 1) + " / " + view.length + " · " + (fl.name || s.floor) + " · " + s.name + (s.checked ? " · ✓ zkontrolováno" : "");
    editImg = await loadImage(s.name);
    redraw();
  }
  function redraw() {
    const c = $("big"), ctx = c.getContext("2d");
    if (editImg) ctx.drawImage(editImg, 0, 0, c.width, c.height);
    drawLabel(ctx, c.width, c.height, edit.xs, view[current].cv_xs);
    $("eBlocked").classList.toggle("on", edit.blocked);
    $("eBlocked").innerHTML = (edit.blocked ? "⛔ Překážka: ANO" : "Překážka: ne") + " <kbd>P</kbd>";
  }
  function closeEditor() { $("editor").style.display = "none"; current = -1; applyFilter(); }
  function bandAt(e) {
    const r = $("big").getBoundingClientRect();
    const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
    let best = -1, dist = 1e9;
    bands.forEach(([y0, y1], i) => { const d = Math.abs((y0 + y1) / 2 - fy); if (d < dist) { dist = d; best = i; } });
    return { band: dist < 0.1 ? best : -1, x: fx * 2 - 1 };
  }
  $("big").addEventListener("click", (e) => { const { band, x } = bandAt(e); if (band >= 0) { edit.xs[band] = Math.max(-1, Math.min(1, x)); redraw(); } });
  $("big").addEventListener("contextmenu", (e) => { e.preventDefault(); const { band } = bandAt(e); if (band >= 0) { edit.xs[band] = null; redraw(); } });

  async function saveEdit() {
    const s = view[current];
    try { await api("/api/samples/label", { name: s.name, xs: edit.xs, blocked: edit.blocked }); }
    catch (err) { alert(err.message); return; }
    s.xs = edit.xs.slice(); s.blocked = edit.blocked; s.checked = true;
    // ve filtru „nezkontrolované“ snímek zmizí → další je na stejném indexu
    if ($("lFilter").value === "unchecked") { view.splice(current, 1); openEditor(current); }
    else openEditor(current + 1);
  }
  async function delEdit() {
    const s = view[current];
    try { await api("/api/samples/delete", { names: [s.name] }); } catch (err) { alert(err.message); return; }
    samples = samples.filter((x) => x !== s);
    view.splice(current, 1);
    openEditor(current);
  }
  $("eSave").onclick = saveEdit;
  $("eDelete").onclick = delEdit;
  $("eNoLine").onclick = () => { edit.xs = edit.xs.map(() => null); redraw(); };
  $("eBlocked").onclick = () => { edit.blocked = !edit.blocked; redraw(); };
  $("eClose").onclick = closeEditor;
  document.addEventListener("keydown", (e) => {
    if (current < 0 || App.tab !== "labelovani") return;
    if (e.key === "Enter") { e.preventDefault(); saveEdit(); }
    else if (e.key === "Delete" || e.key === "Backspace") delEdit();
    else if (e.key === "Escape") closeEditor();
    else if (e.key === "n" || e.key === "N") { edit.xs = edit.xs.map(() => null); redraw(); }
    else if (e.key === "p" || e.key === "P") { edit.blocked = !edit.blocked; redraw(); }
    else if (e.key === "ArrowRight") openEditor(current + 1);
    else if (e.key === "ArrowLeft") openEditor(current - 1);
  });

  // --- seznam ------------------------------------------------------------------------------
  $("lCheckPage").onclick = async () => {
    const items = view.slice(page * PER_PAGE, (page + 1) * PER_PAGE).filter((s) => !s.checked);
    try { await api("/api/samples/check", { names: items.map((s) => s.name) }); } catch (err) { alert(err.message); return; }
    items.forEach((s) => { s.checked = true; });
    applyFilter();
    window.scrollTo(0, 0);
  };
  $("lFloor").onchange = () => { localStorage.setItem("labelFloor", $("lFloor").value); page = 0; applyFilter(); };
  $("lFilter").onchange = () => { page = 0; applyFilter(); };
  $("pPrev").onclick = () => { if (page > 0) { page--; renderGrid(); window.scrollTo(0, 0); } };
  $("pNext").onclick = () => { if ((page + 1) * PER_PAGE < view.length) { page++; renderGrid(); window.scrollTo(0, 0); } };

  async function refresh() {
    const d = await api("/api/samples");
    samples = d.samples.reverse();  // nejnovější nahoře
    bands = d.bands;
    const floors = (App.status && App.status.data.floors) || [];
    const want = localStorage.getItem("labelFloor") || ((floors.find((f) => f.current) || {}).id) || "";
    $("lFloor").innerHTML = '<option value="">Všechny podlahy</option>' +
      floors.map((f) => '<option value="' + f.id + '">' + esc(f.name) + (f.role === "test" ? " (test)" : "") + "</option>").join("");
    $("lFloor").value = floors.some((f) => f.id === want) ? want : "";
    applyFilter();
  }
  // při prvním načtení stránky ještě nemusí být známé podlahy
  App.on("status", (st) => {
    if (App.tab === "labelovani" && $("lFloor").options.length <= 1 && st.data.floors.length) refresh();
  });
  App.on("tab", (tab) => { if (tab === "labelovani") refresh().catch((e) => { $("lCount").textContent = e.message; }); });
})();
