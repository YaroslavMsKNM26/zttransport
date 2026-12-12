// Клієнтська частина ZT Transport
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (n, d = 0) => (n === null || n === undefined || Number.isNaN(n) ? "—" : Number(n).toLocaleString("uk-UA", { maximumFractionDigits: d, minimumFractionDigits: d }));
const S = { net: null, sum: null, charts: {}, maps: {}, layers: {}, tab: "overview", playing: null };
const CENTER = [50.2547, 28.6587];
const METHOD_NAMES = { schedule: "За розкладом", historical: "Історичне середнє", ridge: "Лінійна регресія (Ridge)", gboost: "Градієнтний бустинг",
  rule: "Порогове правило", zscore: "Робастна z-оцінка", iforest: "Isolation Forest", combined: "Комбінований (z + швидкість)", free: "Вільний рух", profile: "Історичний профіль", realtime: "Поточні швидкості",
  raw: "Без обробки", speed: "Фільтр швидкості", median: "Швидкість + медіанний", kalman: "Фільтр Калмана (gating)", hybrid: "Гібридний (Калман + медіанний)" };

async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}
function chart(id, cfg) {
  if (S.charts[id]) S.charts[id].destroy();
  cfg.options = { maintainAspectRatio: false, ...(cfg.options || {}) };
  S.charts[id] = new Chart(document.getElementById(id), cfg);
}
const day = () => +$("#day").value;
const tsec = () => +$("#time").value;
const hm = (t) => `${String(Math.floor(t / 3600)).padStart(2, "0")}:${String(Math.floor((t % 3600) / 60)).padStart(2, "0")}`;
const status = (m) => ($("#status").textContent = m);
function ratioColor(r) { return r > 0.7 ? "#2f7d4f" : r > 0.5 ? "#d9b400" : r > 0.3 ? "#e67e22" : "#c0392b"; }
function table(el, header, rows, bestCol) {
  $(el).innerHTML = `<tr>${header.map((h) => `<th>${h}</th>`).join("")}</tr>` + rows.map((r) => `<tr class="${r._best ? "best" : ""}">${r.cells.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("");
}
function mkMap(id) {
  if (S.maps[id]) return S.maps[id];
  const m = L.map(id).setView(CENTER, 13);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 18, opacity: 0.45, attribution: "© учасники OpenStreetMap; мережа — схематична модель" }).addTo(m);
  S.maps[id] = m;
  return m;
}

// ---------------- ініціалізація ----------------
async function init() {
  S.net = await api("/api/network");
  const stopOpts = S.net.stops.map((s) => `<option value="${s.id}">${esc(s.name)}</option>`).join("");
  $("#etaStop").innerHTML = stopOpts; $("#etaStop").value = "C0";
  $("#rFrom").innerHTML = stopOpts; $("#rTo").innerHTML = stopOpts; $("#rFrom").value = "W4"; $("#rTo").value = "NE3";
  $("#routeSel").innerHTML = S.net.route_dirs.map((r) => `<option value="${r.route_id}">${esc(r.name)}</option>`).join("");
  $("#edgeSel").innerHTML = S.net.edges.map((e) => `<option value="${e.edge}">${esc(e.name)} (${e.vff} км/год)</option>`).join("");
  $("#edgeSel").value = "5";
  await loadSummary();
}
async function loadSummary() {
  S.sum = await api("/api/summary");
  const has = S.sum.has_data;
  $("#empty").style.display = has ? "none" : "block";
  $("#ov").style.display = has ? "block" : "none";
  if (!has) { status("дані не згенеровано"); return; }
  $("#day").innerHTML = S.sum.days_list.map((d) => `<option value="${d.day}">${d.date} ${["нд","пн","вт","ср","чт","пт","сб"][new Date(d.date).getDay()]}${d.day === S.sum.test_day ? " (сьогодні, тестовий)" : ""}</option>`).join("");
  $("#day").value = S.sum.test_day;
  $("#gtfsLink").href = `/api/export/gtfs?day=${S.sum.test_day}`;
  renderOverview();
  showTab(S.tab);
}

// ---------------- огляд ----------------
async function renderOverview() {
  const s = S.sum;
  const k = [["GPS-точок зібрано", fmt(s.gps_points)], ["Рейсів", fmt(s.trips)], ["Записів детекторів", fmt(s.sensor_records)],
    ["Поїздок таксі", fmt(s.taxi_trips)], ["Сер. затримка, хв", fmt(s.avg_delay.a / 60, 1)], ["Виявлено заторів (тест. день)", fmt(s.jams_detected)]];
  $("#kpis").innerHTML = k.map(([a, b]) => `<div class="kpi"><b>${b}</b><span>${a}</span></div>`).join("");
  $("#ovTimings").innerHTML = `<table>${Object.entries(s.timings).map(([a, b]) => `<tr><td>${a.replace("_s", "")}</td><td style="text-align:right">${b.toFixed(2)}</td></tr>`).join("")}</table>`;
  $("#ovIngest").innerHTML = `<table><tr><th>Джерело</th><th>Тип</th><th>Прийнято</th><th>Відхилено</th></tr>${s.ingest.map((r) => `<tr><td>${esc(r.source)}</td><td>${r.kind}</td><td>${fmt(r.accepted)}</td><td>${fmt(r.rejected)}</td></tr>`).join("")}</table>`;
  const d = await api(`/api/transit/delays?day=${s.test_day}&route_id=T1%3E`);
  const all = await Promise.all(S.net.route_dirs.map((r) => api(`/api/transit/delays?day=${s.test_day}&route_id=${encodeURIComponent(r.route_id)}`)));
  const hours = d.by_hour.hours;
  const avg = hours.map((h, i) => all.reduce((a, x) => a + (x.by_hour.delay[x.by_hour.hours.indexOf(h)] || 0), 0) / all.length);
  chart("chDelayHour", { type: "bar", data: { labels: hours.map((h) => `${h}:00`), datasets: [{ data: avg, backgroundColor: avg.map((v) => (v > 60 ? "#c0392b" : v > 0 ? "#d98a00" : "#2f7d4f")) }] }, options: { plugins: { legend: { display: false } } } });
  const tx = s.taxi;
  chart("chTaxiHour", { type: "line", data: { labels: [...Array(24).keys()].map((h) => `${h}:00`), datasets: [{ data: tx.by_hour, borderColor: "#d98a00", backgroundColor: "rgba(217,138,0,.15)", fill: true, tension: 0.3, pointRadius: 0 }] }, options: { plugins: { legend: { display: false } } } });
}

// ---------------- карта ----------------
async function renderMap() {
  const m = mkMap("map");
  if (!S.layers.base) {
    S.layers.base = L.layerGroup().addTo(m);
    S.net.routes.forEach((r) => L.polyline(r.coords, { color: r.color, weight: 3, opacity: 0.35, dashArray: "6 6" }).bindTooltip(r.name).addTo(S.layers.base));
    S.net.stops.forEach((s) => L.circleMarker([s.lat, s.lon], { radius: 4, color: "#333", weight: 1, fillColor: "#fff", fillOpacity: 1 }).bindTooltip(s.name).addTo(S.layers.base));
    S.layers.dyn = L.layerGroup().addTo(m);
  }
  const st = await api(`/api/state?day=${day()}&t=${tsec()}&method=${$("#jamMethod").value}`);
  S.layers.dyn.clearLayers();
  S.net.edges.forEach((e, i) => {
    L.polyline(e.coords, { color: ratioColor(st.edge_ratio[i]), weight: 7, opacity: 0.75 })
      .bindTooltip(`${esc(e.name)}<br>${st.edge_speed[i]} км/год (${Math.round(st.edge_ratio[i] * 100)} % від вільної)`).addTo(S.layers.dyn);
  });
  st.jams.forEach((j) => {
    const e = S.net.edges[j.edge];
    const mid = [(e.coords[0][0] + e.coords[1][0]) / 2, (e.coords[0][1] + e.coords[1][1]) / 2];
    L.marker(mid, { icon: L.divIcon({ html: "⚠", className: "", iconSize: [20, 20] }) }).bindTooltip(`Затор: ${esc(e.name)}`).addTo(S.layers.dyn);
  });
  const color = Object.fromEntries(S.net.routes.map((r) => [r.line, r.color]));
  st.vehicles.forEach((v) => {
    L.circleMarker([v.lat, v.lon], { radius: 7, color: "#fff", weight: 2, fillColor: color[v.line], fillOpacity: 1 })
      .bindTooltip(`${v.line} · ${v.vehicle}<br>затримка: ${v.delay == null ? "—" : Math.round(v.delay) + " с"}`).addTo(S.layers.dyn);
  });
  $("#vehList").innerHTML = `<div class="muted">${st.vehicles.length} одиниць о ${st.time}; заторів: ${st.jams.length}</div><table>${st.vehicles.sort((a, b) => a.line.localeCompare(b.line)).map((v) => `<tr><td><span class="pill" style="background:${color[v.line]}">${v.line}</span></td><td>${v.vehicle}</td><td class="${v.delay > 180 ? "bad" : "ok"}">${v.delay == null ? "—" : (v.delay / 60).toFixed(1) + " хв"}</td></tr>`).join("")}</table>`;
  setTimeout(() => m.invalidateSize(), 50);
}

// ---------------- громадський транспорт ----------------
async function renderTransit() {
  const d = await api(`/api/transit/delays?day=${day()}&route_id=${encodeURIComponent($("#routeSel").value)}`);
  $("#accInfo").textContent = `Точність визначення моментів прибуття за GPS: ${d.accuracy_s.toFixed(1)} с`;
  chart("chStopDelay", { type: "bar", data: { labels: d.by_stop.map((s) => s.name), datasets: [{ label: "затримка, с", data: d.by_stop.map((s) => s.delay), backgroundColor: d.by_stop.map((s) => (s.delay > 60 ? "#c0392b" : s.delay > 0 ? "#d98a00" : "#2f7d4f")) }] }, options: { plugins: { legend: { display: false } }, scales: { x: { ticks: { maxRotation: 60, minRotation: 40 } } } } });
  chart("chRouteHour", { type: "line", data: { labels: d.by_hour.hours.map((h) => `${h}:00`), datasets: [{ data: d.by_hour.delay, borderColor: "#2f5fd0", tension: 0.3 }] }, options: { plugins: { legend: { display: false } } } });
}
async function renderEta() {
  const d = await api(`/api/transit/eta?day=${day()}&t=${tsec()}&stop=${$("#etaStop").value}`);
  $("#etaInfo").textContent = `${d.stop} · ${hm(tsec())} · ${d.rows.length} транспортних засобів`;
  table("#etaTable", ["Маршрут", "Борт", "Зупинок", "Відстань, км", "Затримка зараз, с", "Розклад, хв", "Історичне, хв", "Ridge, хв", "Бустинг, хв", "Фактично, хв"],
    d.rows.map((r) => ({ cells: [`<span class="pill" style="background:${(S.net.routes.find((x) => x.line === r.line) || {}).color}">${r.line}</span>`, r.vehicle, r.stops_left, r.dist_km, r.delay_now, r.schedule_min, r.historical_min, r.ridge_min, `<b>${r.gboost_min}</b>`, r.true_min] })));
}

// ---------------- дорожній рух ----------------
async function renderTraffic() {
  if (!S.edgeInit) {   // за замовчуванням — ланка з першим справжнім затором тестового дня
    S.edgeInit = true;
    const j0 = await api(`/api/traffic/jams?day=${day()}&method=combined`);
    const hit = j0.rows.find((r) => r.confirmed);
    if (hit) $("#edgeSel").value = String(hit.edge);
  }
  const d = await api(`/api/traffic/edge?day=${day()}&edge=${$("#edgeSel").value}`);
  $("#edgeTitle").textContent = `Швидкість на ланці «${d.name}» (вільна ${d.vff} км/год)`;
  const jamBand = d.times.map((_, b) => (d.true_jams.some((j) => j.start < (b + 1) * 300 && j.end > b * 300) ? d.vff : null));
  chart("chEdge", { type: "line", data: { labels: d.times, datasets: [
    { label: "виміряна швидкість", data: d.speed, borderColor: "#2f5fd0", pointRadius: 0, borderWidth: 1.5 },
    { label: "звичайна (медіана навчальних днів)", data: d.baseline, borderColor: "#999", borderDash: [5, 4], pointRadius: 0, borderWidth: 1.5 },
    { label: "справжній затор (еталон)", data: jamBand, backgroundColor: "rgba(192,57,43,.18)", borderWidth: 0, fill: "origin", pointRadius: 0, stepped: true }] },
    options: { scales: { x: { ticks: { maxTicksLimit: 24 } }, y: { beginAtZero: true, title: { display: true, text: "км/год" } } } } });
  const j = await api(`/api/traffic/jams?day=${day()}&method=${$("#jamMethod").value}`);
  $("#jamTitle").textContent = `Виявлені затори: ${j.rows.length} (справжніх за день: ${j.true_count})`;
  table("#jamTable", ["Ланка", "Початок", "Кінець", "Сер. швидкість, км/год", "Підтверджено еталоном"],
    j.rows.map((r) => ({ cells: [esc(r.name), r.from, r.to, fmt(r.mean_speed, 1), r.confirmed ? '<span class="ok">так</span>' : '<span class="bad">ні</span>'] })));
}

// ---------------- таксі ----------------
async function renderTaxi() {
  const d = await api(`/api/taxi?day=${day()}`);
  const k = [["Поїздок", fmt(d.trips)], ["Сер. відстань, км", fmt(d.avg_km, 2)], ["Сер. тривалість, хв", fmt(d.avg_min, 1)], ["Сер. вартість, грн", fmt(d.avg_fare)], ["Сер. швидкість, км/год", fmt(d.avg_speed_kmh, 1)], ["Виручка, грн", fmt(d.revenue)]];
  $("#taxiKpis").innerHTML = k.map(([a, b]) => `<div class="kpi"><b>${b}</b><span>${a}</span></div>`).join("");
  chart("chTaxi", { data: { labels: [...Array(24).keys()].map((h) => `${h}:00`), datasets: [
    { type: "bar", label: "поїздок", data: d.by_hour, backgroundColor: "#f2b84b", yAxisID: "y" },
    { type: "line", label: "сер. швидкість, км/год", data: d.speed_by_hour, borderColor: "#2f5fd0", yAxisID: "y1", tension: 0.3 }] },
    options: { scales: { y: { position: "left" }, y1: { position: "right", grid: { drawOnChartArea: false } } } } });
  const z = Object.entries(d.by_zone);
  chart("chTaxiZone", { type: "bar", data: { labels: z.map((x) => x[0]), datasets: [{ data: z.map((x) => x[1]), backgroundColor: "#2f7d4f" }] }, options: { indexAxis: "y", plugins: { legend: { display: false } } } });
  const zones = Object.keys(d.od);
  const cols = [...new Set(zones.flatMap((a) => Object.keys(d.od[a])))];
  $("#odTable").innerHTML = `<tr><th>звідки \\ куди</th>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>` + zones.map((a) => `<tr><td><b>${a}</b></td>${cols.map((c) => { const v = d.od[a][c] || 0; return `<td style="background:rgba(47,95,208,${Math.min(v / 60, 0.8)});color:${v > 35 ? "#fff" : "inherit"}">${v || ""}</td>`; }).join("")}</tr>`).join("");
}

// ---------------- маршрути ----------------
async function renderRoute() {
  const m = mkMap("rmap");
  setTimeout(() => m.invalidateSize(), 50);
  if (!S.layers.rbase) {
    S.layers.rbase = L.layerGroup().addTo(m);
    S.net.edges.forEach((e) => L.polyline(e.coords, { color: "#999", weight: 3, opacity: 0.6 }).addTo(S.layers.rbase));
    S.net.stops.forEach((s) => L.circleMarker([s.lat, s.lon], { radius: 4, color: "#333", fillColor: "#fff", fillOpacity: 1, weight: 1 }).bindTooltip(s.name).addTo(S.layers.rbase));
    S.layers.rpath = L.layerGroup().addTo(m);
  }
}
async function findRoute() {
  await renderRoute();
  const d = await api(`/api/route?origin=${$("#rFrom").value}&dest=${$("#rTo").value}&day=${day()}&t=${tsec()}&speeds=${$("#rSpeeds").value}`);
  S.layers.rpath.clearLayers();
  L.polyline(d.path.map((p) => [p.lat, p.lon]), { color: "#2f5fd0", weight: 7 }).addTo(S.layers.rpath);
  const a = d.algorithms;
  $("#rInfo").innerHTML = `<p><b>${esc(d.path[0].name)} → ${esc(d.path[d.path.length - 1].name)}</b></p>
    <p>Відстань: <b>${d.distance_km} км</b>, час у дорозі: <b>${a.astar.cost_min} хв</b> (${hm(tsec())}, ${METHOD_NAMES[d.speeds].toLowerCase()})</p>
    <table><tr><th>Алгоритм</th><th>Розкрито вузлів</th><th>Час, мкс</th><th>Вартість, хв</th></tr>
    <tr><td>Дейкстри</td><td>${a.dijkstra.expanded}</td><td>${a.dijkstra.time_us}</td><td>${a.dijkstra.cost_min}</td></tr>
    <tr><td>A*</td><td>${a.astar.expanded}</td><td>${a.astar.time_us}</td><td>${a.astar.cost_min}</td></tr></table>
    <p class="muted">Шлях: ${d.path.map((p) => esc(p.name)).join(" → ")}</p>`;
}

// ---------------- якість GPS ----------------
async function renderQuality() {
  const d = await api("/api/quality");
  const ms = Object.entries(d.metrics);
  const best = Math.min(...ms.map(([, v]) => v.pos_rmse));
  table("#qTable", ["Метод", "RMSE положення, м", "RMSE швидкості, м/с", "Викиди: точність", "Викиди: повнота", "Похибка прибуття (MAE), с"],
    ms.map(([k, v]) => ({ _best: v.pos_rmse === best, cells: [METHOD_NAMES[k], v.pos_rmse.toFixed(1), v.speed_rmse.toFixed(2), (v.outlier_precision * 100).toFixed(1) + " %", (v.outlier_recall * 100).toFixed(1) + " %", v.arr_mae.toFixed(1)] })));
  $("#qTrip").textContent = d.trip_id;
  const m = mkMap("qmap");
  if (S.layers.q) S.layers.q.clearLayers(); else S.layers.q = L.layerGroup().addTo(m);
  L.polyline(d.true, { color: "#2f7d4f", weight: 6, opacity: 0.5 }).addTo(S.layers.q);
  L.polyline(d.tracks.hybrid, { color: "#2f5fd0", weight: 2 }).addTo(S.layers.q);
  d.raw.forEach(([la, lo, out, rej]) => L.circleMarker([la, lo], { radius: rej ? 6 : 3, color: rej ? "#c0392b" : "#777", weight: 1, fillOpacity: 0.8, fillColor: rej ? "#c0392b" : "#999" }).bindTooltip(rej ? "відкинутий викид" : "GPS-точка").addTo(S.layers.q));
  m.fitBounds(L.latLngBounds(d.true));
  setTimeout(() => m.invalidateSize(), 50);
}

// ---------------- збір даних ----------------
async function renderCollect() {
  const log = await api("/api/ingest/log");
  table("#logTable", ["Час", "Джерело", "Тип", "Прийнято", "Відхилено", "мс", "Причини відхилення"],
    log.map((r) => ({ cells: [r.ts, esc(r.source), r.kind, fmt(r.accepted), fmt(r.rejected), fmt(r.ms), esc(r.note)] })));
  const m = mkMap("omap");
  setTimeout(() => m.invalidateSize(), 50);
  const st = await api("/api/osm_stops");
  if (S.layers.osm) S.layers.osm.clearLayers(); else S.layers.osm = L.layerGroup().addTo(m);
  st.forEach((s) => L.circleMarker([s.lat, s.lon], { radius: 3, color: "#8e44ad", weight: 1, fillOpacity: 0.8 }).bindTooltip(esc(s.name || "без назви")).addTo(S.layers.osm));
  $("#osmInfo").textContent = st.length ? `У базі ${st.length} зупинок з OpenStreetMap` : "Ще не завантажено";
}

// ---------------- оцінювання ----------------
async function renderEval() {
  const e = await api("/api/evaluation");
  const eta = Object.entries(e.eta);
  const bestEta = Math.min(...eta.map(([, v]) => v.mae));
  table("#evEta", ["Метод", "MAE, с", "RMSE, с", "MAPE, %", "У межах ±1 хв, %"], eta.map(([k, v]) => ({ _best: v.mae === bestEta, cells: [METHOD_NAMES[k], v.mae.toFixed(1), v.rmse.toFixed(1), v.mape.toFixed(1), v.within60.toFixed(1)] })));
  chart("chEta", { type: "bar", data: { labels: eta.map(([k]) => METHOD_NAMES[k]), datasets: [{ label: "MAE, с", data: eta.map(([, v]) => v.mae), backgroundColor: ["#8a93a6", "#d98a00", "#7aa2ff", "#2f7d4f"] }] }, options: { plugins: { legend: { display: false } } } });
  const jam = Object.entries(e.congestion);
  const bestJ = Math.max(...jam.map(([, v]) => v.f1));
  table("#evJam", ["Метод", "Precision", "Recall", "F1", "Подій виявлено", "Хибних подій"], jam.map(([k, v]) => ({ _best: v.f1 === bestJ, cells: [METHOD_NAMES[k], v.precision.toFixed(3), v.recall.toFixed(3), v.f1.toFixed(3), (v.event_recall * 100).toFixed(0) + " %", v.false_events] })));
  chart("chJam", { type: "bar", data: { labels: jam.map(([k]) => METHOD_NAMES[k]), datasets: [{ label: "Precision", data: jam.map(([, v]) => v.precision), backgroundColor: "#7aa2ff" }, { label: "Recall", data: jam.map(([, v]) => v.recall), backgroundColor: "#f2b84b" }, { label: "F1", data: jam.map(([, v]) => v.f1), backgroundColor: "#2f7d4f" }] }, options: { scales: { y: { min: 0, max: 1 } } } });
  const tt = Object.entries(e.taxi_tt);
  table("#evTaxi", ["Швидкості ланок", "MAE, с", "MAPE, %", "Зміщення, с"], tt.map(([k, v]) => ({ cells: [METHOD_NAMES[k], v.mae.toFixed(1), v.mape.toFixed(1), v.bias.toFixed(1)] })));
  const r = e.routing_city;
  table("#evRoute", ["Алгоритм", "Розкрито вузлів (сер.)", "Час, мкс", "Однакова вартість"], [
    { cells: ["Дейкстри", r.dijkstra_expanded.toFixed(1), r.dijkstra_us.toFixed(1), (r.same_cost * 100).toFixed(0) + " %"] },
    { cells: ["A*", r.astar_expanded.toFixed(1), r.astar_us.toFixed(1), (r.same_cost * 100).toFixed(0) + " %"] }]);
}

// ---------------- керування ----------------
const renderers = { overview: async () => {}, map: renderMap, transit: renderTransit, traffic: renderTraffic, taxi: renderTaxi, route: renderRoute, quality: renderQuality, collect: renderCollect, eval: renderEval };
function showTab(name) {
  S.tab = name;
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${name}`));
  if (S.sum && S.sum.has_data) renderers[name]().catch((e) => status("Помилка: " + e.message));
  else if (name === "collect") renderCollect().catch(() => {});
}
$("#tabs").addEventListener("click", (e) => e.target.dataset.tab && showTab(e.target.dataset.tab));
$("#time").addEventListener("input", () => { $("#clock").textContent = hm(tsec()); });
$("#time").addEventListener("change", () => ["map"].includes(S.tab) && renderMap());
$("#day").addEventListener("change", () => showTab(S.tab));
$("#routeSel").addEventListener("change", renderTransit);
$("#etaBtn").addEventListener("click", () => renderEta().catch((e) => status(e.message)));
$("#edgeSel").addEventListener("change", renderTraffic);
$("#jamMethod").addEventListener("change", () => (S.tab === "map" ? renderMap() : renderTraffic()));
$("#rBtn").addEventListener("click", () => findRoute().catch((e) => status(e.message)));
$("#play").addEventListener("click", () => {
  if (S.playing) { clearInterval(S.playing); S.playing = null; $("#play").textContent = "▶ Відтворити"; return; }
  if (S.tab !== "map") showTab("map");
  $("#play").textContent = "⏸ Пауза";
  S.playing = setInterval(async () => {
    let t = tsec() + 300; if (t > 82800) t = 21600;
    $("#time").value = t; $("#clock").textContent = hm(t);
    await renderMap();
  }, 1200);
});
async function generate() {
  const btns = [$("#generate"), $("#generate2")];
  btns.forEach((b) => (b.disabled = true));
  status("Моделювання, збір і обробка даних… (≈ 30 с)");
  try {
    const s = await api("/api/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ days: +$("#gdays").value, seed: 42 }) });
    status(`Готово за ${s.timings.total_s} с`);
    await loadSummary();
  } catch (e) { status("Помилка: " + e.message); }
  btns.forEach((b) => (b.disabled = false));
}
$("#generate").addEventListener("click", generate);
$("#generate2").addEventListener("click", generate);
$("#osmBtn").addEventListener("click", async () => {
  $("#osmInfo").textContent = "Запит до OpenStreetMap…";
  try { const r = await api("/api/collect/osm", { method: "POST" }); $("#osmInfo").textContent = `Отримано ${r.count} зупинок (з назвою: ${r.named})`; renderCollect(); }
  catch (e) { $("#osmInfo").textContent = "Помилка: " + e.message; }
});
$("#upForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  try { const r = await api("/api/ingest/upload", { method: "POST", body: new FormData(e.target) }); $("#upInfo").textContent = `Прийнято ${r.accepted}, відхилено ${r.rejected}`; renderCollect(); }
  catch (err) { $("#upInfo").textContent = "Помилка: " + err.message; }
});
init().catch((e) => status("Помилка: " + e.message));
