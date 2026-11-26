// Záložka Data: podlahy, kolik čeho je nasbíráno a co ještě chybí.
(() => {
  const METERS = [
    ["count", "Snímky celkem"],
    ["vlevo", "Zatáčka doleva"],
    ["vpravo", "Zatáčka doprava"],
    ["stred", "Čára uprostřed"],
    ["zadna", "Bez čáry"],
    ["blocked", "S překážkou"],
  ];
  let lastKey = "";

  function floorCard(f) {
    const st = f.stats, tg = f.targets;
    let h = '<div class="card floor' + (f.current ? " current" : "") + '">';
    h += "<h3>" + esc(f.name) + ' <span class="badge ' + (f.role === "test" ? "test" : "") + '">' +
         (f.role === "test" ? "TEST" : "trénink") + "</span>" + (f.current ? ' <span class="badge cur">nahrává se sem</span>' : "") + "</h3>";
    h += '<div class="meter"><span><b>Hotovo</b></span><div class="progress big' + (f.done ? " good" : "") +
         '"><div style="width:' + Math.round(f.progress * 100) + '%"></div></div><span class="val"><b>' + Math.round(f.progress * 100) + " %</b></span></div>";
    for (const [k, label] of METERS) {
      const frac = Math.min(1, st[k] / tg[k]);
      h += '<div class="meter"><span>' + label + '</span><div class="progress' + (frac >= 1 ? " good" : "") +
           '"><div style="width:' + Math.round(frac * 100) + '%"></div></div><span class="val">' + st[k] + " / " + tg[k] + "</span></div>";
    }
    const chk = st.count ? st.checked / st.count : 0;
    h += '<div class="meter"><span>Zkontrolováno</span><div class="progress' + (st.count && chk >= 1 ? " good" : "") +
         '"><div style="width:' + Math.round(chk * 100) + '%"></div></div><span class="val">' + st.checked + " / " + st.count + "</span></div>";
    h += f.done ? statusBox("good", "Podlaha je hotová.")
                : '<ul class="todo">' + f.todo.map((t) => "<li>" + esc(t) + "</li>").join("") + "</ul>";
    h += '<div class="row actions">';
    if (!f.current) h += '<button data-act="select" data-id="' + f.id + '" class="primary">Nahrávat sem</button>';
    h += '<a class="small" href="#labelovani" data-act="label" data-id="' + f.id + '">Labelovat →</a><span class="spacer"></span>';
    h += '<button data-act="role" data-id="' + f.id + '" class="small">' + (f.role === "test" ? "Změnit na trénovací" : "Změnit na testovací") + "</button>";
    h += '<button data-act="rename" data-id="' + f.id + '" class="small">Přejmenovat</button>';
    h += '<button data-act="delete" data-id="' + f.id + '" class="small danger">Smazat</button>';
    h += "</div></div>";
    return h;
  }

  function render(d) {
    const key = JSON.stringify(d);
    if (key === lastKey) return;  // nepřekreslovat zbytečně (kliknutí by se ztrácela)
    lastKey = key;
    const nTrain = d.floors.filter((f) => f.role === "train" && f.done).length;
    const nTest = d.floors.filter((f) => f.role === "test" && f.done).length;
    setBar("ovTrain", nTrain / d.min_train_floors);
    $("ovTrainV").textContent = nTrain + " / " + d.min_train_floors;
    setBar("ovTest", nTest / d.min_test_floors);
    $("ovTestV").textContent = nTest + " / " + d.min_test_floors;
    setBar("ovChecked", d.total ? d.checked / d.total : 0);
    $("ovCheckedV").textContent = d.checked + " / " + d.total;
    $("ovMsg").innerHTML = !d.floors.length
      ? statusBox("info", "Zatím žádná podlaha – přidej první dole a pak jdi do záložky Jízda nahrávat.")
      : d.overall_todo.length ? statusBox("warning", "Ještě chybí: " + d.overall_todo.map(esc).join(", ") + ". Natrénovat jde i dřív, výsledky ale budou slabší.")
      : statusBox("good", "Dat je dost na finální trénink.");
    $("floorCards").innerHTML = d.floors.map(floorCard).join("");
  }

  App.on("status", (st) => { if (App.tab === "data") render(st.data); });

  $("floorCards").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-act]");
    if (!b) return;
    const id = b.dataset.id, act = b.dataset.act;
    const f = App.status.data.floors.find((x) => x.id === id);
    try {
      if (act === "select") await api("/api/floors", { action: "select", id });
      else if (act === "label") { localStorage.setItem("labelFloor", id); return; }
      else if (act === "role") await api("/api/floors", { action: "update", id, role: f.role === "test" ? "train" : "test" });
      else if (act === "rename") {
        const name = prompt("Nový název podlahy:", f.name);
        if (!name) return;
        await api("/api/floors", { action: "update", id, name });
      } else if (act === "delete") {
        if (!confirm("Smazat podlahu „" + f.name + "“ i se všemi " + f.stats.count + " snímky? Nejde to vrátit.")) return;
        await api("/api/floors", { action: "delete", id });
      }
    } catch (err) { alert(err.message); }
    pollStatus();
  });

  $("nfBtn").onclick = async () => {
    const name = $("nfName").value.trim();
    if (!name) { $("nfName").focus(); return; }
    try {
      await api("/api/floors", { action: "create", name, role: $("nfRole").value });
      $("nfName").value = "";
    } catch (err) { alert(err.message); }
    pollStatus();
  };
  $("nfName").addEventListener("keydown", (e) => { if (e.key === "Enter") $("nfBtn").click(); });
})();
