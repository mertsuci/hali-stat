"use strict";
const view = document.getElementById("view");
const el = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstChild; };
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const TEAM = ["#c8f542", "#e9f2ec"];

let matchId = "demo";
let match = null;
let chosen = 0;
let seekTo = null;
let timer = null;

async function load() {
  if (!match) match = await (await fetch(`/media/${matchId}/match.json`)).json();
  return match;
}

// ---------- match video ----------
function spans(player) {
  const out = [];
  for (const [f] of player.boxes) {
    const last = out[out.length - 1];
    if (last && f - last[1] <= match.fps) last[1] = f; else out.push([f, f]);
  }
  return out;
}

function boxAt(player, f) {
  const b = player.boxes;
  let lo = 0, hi = b.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (b[m][0] <= f) lo = m; else hi = m - 1; }
  const a = b[lo], c = b[lo + 1];
  if (!a || Math.abs(f - a[0]) > 6) return null;
  if (!c || f <= a[0] || c[0] - a[0] > 6) return a.slice(1);
  const t = (f - a[0]) / (c[0] - a[0]);
  return a.slice(1).map((v, i) => v + t * (c[i + 1] - v));
}

async function matchPage() {
  await load();
  const page = el(`<div>
    <h1>${matchId === "demo" ? "Demo maçı" : "Yüklenen klip"}</h1>
    <p class="sub">Videoda bir oyuncuya tıkla ya da listeden seç, tek tuşla kendi anlarını al.</p>
    <div class="cols">
      <div>
        <div class="stage"><video controls muted playsinline preload="auto" src="/media/${matchId}/video.mp4"></video><canvas></canvas></div>
        <div class="strip" title="Seçili oyuncunun göründüğü anlar"></div>
        <p class="note">Yeşil bölümler seçili oyuncunun bulunduğu anlar. Videodaki bir oyuncuya tıklayarak da seçebilirsin.</p>
        <div class="result"></div>
      </div>
      <div class="panel"><h2>Oyuncular</h2><div class="players"></div>
        <button class="btn">Highlight videosu oluştur</button><p class="note status"></p></div>
    </div></div>`);
  view.replaceChildren(page);
  const video = page.querySelector("video"), canvas = page.querySelector("canvas");
  const list = page.querySelector(".players"), strip = page.querySelector(".strip");
  const button = page.querySelector(".btn"), status = page.querySelector(".status"), result = page.querySelector(".result");
  canvas.width = match.width; canvas.height = match.height;
  const ctx = canvas.getContext("2d");
  if (!match.players.length) { button.disabled = true; status.textContent = "Bu klipte yeterince uzun görünen oyuncu bulunamadı."; return; }

  function select(i) {
    chosen = i;
    [...list.children].forEach((c, k) => c.classList.toggle("on", k === i));
    strip.replaceChildren(...spans(match.players[i]).map(([a, b]) =>
      el(`<i style="left:${100 * a / match.frames}%;width:${Math.max(.3, 100 * (b - a) / match.frames)}%"></i>`)));
    result.replaceChildren();
    status.textContent = "";
  }
  match.players.forEach((p, i) => {
    const item = el(`<button class="player"><img alt="" src="/media/${matchId}/thumbs/${p.id}.jpg">
      <div><b>${esc(p.name)}</b><small>${mmss(p.seconds)} görüntü</small></div></button>`);
    item.onclick = () => select(i);
    list.append(item);
  });
  select(Math.min(chosen, match.players.length - 1));

  strip.onclick = (e) => { video.currentTime = e.offsetX / strip.clientWidth * match.frames / match.fps; };
  video.onclick = (e) => {
    const r = canvas.getBoundingClientRect();
    if (e.clientY > r.bottom - 48) return; // the native controls
    const x = (e.clientX - r.left) * match.width / r.width, y = (e.clientY - r.top) * match.height / r.height;
    const f = Math.round(video.currentTime * match.fps);
    const hit = match.players.findIndex((p) => { const b = boxAt(p, f); return b && x >= b[0] - 6 && x <= b[2] + 6 && y >= b[1] - 6 && y <= b[3] + 6; });
    if (hit >= 0) { e.preventDefault(); select(hit); }
  };

  (function draw() {
    if (!canvas.isConnected) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const f = Math.round(video.currentTime * match.fps);
    match.players.forEach((p, i) => {
      const b = boxAt(p, f);
      if (!b) return;
      const x = (b[0] + b[2]) / 2;
      if (i === chosen) {
        ctx.strokeStyle = "#50ffaa"; ctx.lineWidth = 3;
        ctx.beginPath(); ctx.ellipse(x, b[3], (b[2] - b[0]) * .7, 8, 0, 0, 7); ctx.stroke();
        ctx.font = "bold 15px sans-serif"; ctx.textAlign = "center";
        const w = ctx.measureText(p.name).width + 14;
        ctx.fillStyle = "#50ffaa"; ctx.fillRect(x - w / 2, b[1] - 27, w, 21);
        ctx.fillStyle = "#05140c"; ctx.fillText(p.name, x, b[1] - 12);
      } else {
        ctx.fillStyle = "rgba(255,255,255,.7)"; ctx.beginPath(); ctx.arc(x, b[1] - 6, 3.5, 0, 7); ctx.fill();
      }
    });
    requestAnimationFrame(draw);
  })();

  button.onclick = async () => {
    const player = match.players[chosen];
    button.disabled = true;
    status.textContent = "Video hazırlanıyor…";
    try {
      const answer = await (await fetch(`/api/highlight/${matchId}/${player.id}`, { method: "POST" })).json();
      if (answer.error) throw new Error(answer.error);
      if (match.players[chosen] !== player) return;
      status.textContent = "Hazır, videonun altında.";
      result.replaceChildren(el(`<div><video controls autoplay muted src="${answer.url}"></video>
        <a class="btn" download="${esc(player.name)}.mp4" href="${answer.url}">${esc(player.name)} highlight'ını indir</a></div>`));
      result.scrollIntoView({ behavior: "smooth" });
    } catch (error) {
      status.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  };
  if (seekTo !== null) { const t = seekTo; seekTo = null; video.addEventListener("loadedmetadata", () => { video.currentTime = t; video.play(); }); }
}

// ---------- match statistics (from the analysis) ----------
async function statsPage() {
  await load();
  const s = match.stats;
  if (!s) {
    view.replaceChildren(el(`<div><h1>Maç istatistikleri</h1><p class="sub">Yüklenen kliplerde şimdilik oyuncu takibi ve highlight var. Top istatistikleri demo maçında.</p></div>`));
    return;
  }
  const count = (team, type) => s.events.filter((e) => e.team === team && e.type === type).length;
  const total = s.possession[0] + s.possession[1];
  const share = Math.round(100 * s.possession[0] / total);
  const goals = s.events.filter((e) => e.type === "Gol").length;
  const rows = [...match.players].sort((a, b) => (b.passes || 0) - (a.passes || 0) || b.seconds - a.seconds);
  const top = Math.max(...s.timeline.map((t) => t[0] + t[1]), 1);
  const page = el(`<div>
    <h1>Maç istatistikleri</h1><p class="sub">Videodan otomatik çıkarıldı · ${mmss(match.frames / match.fps)} dakikalık bölüm</p>
    <div class="tiles">
      <div class="panel tile"><b>%${share}</b><small>${esc(s.teams[0])} topa sahip olma</small></div>
      <div class="panel tile"><b>${count(0, "Pas") + count(1, "Pas")}</b><small>pas</small></div>
      <div class="panel tile"><b>${count(0, "Top kaybı") + count(1, "Top kaybı")}</b><small>top kaybı</small></div>
      <div class="panel tile"><b>${goals}</b><small>gol</small></div>
    </div>
    <div class="two">
      <div class="panel"><h2>Topa sahip olma</h2>
        <div class="bar"><div style="width:${share}%;background:${TEAM[0]}">%${share}</div><div style="width:${100 - share}%;background:${TEAM[1]}">%${100 - share}</div></div>
        <div class="legend"><span>${esc(s.teams[0])}</span><span>${esc(s.teams[1])}</span></div>
        <table style="margin-top:14px"><tr><th></th><th class="n">${esc(s.teams[0])}</th><th class="n">${esc(s.teams[1])}</th></tr>
        ${["Pas", "Top kaybı"].map((t) => `<tr><td>${t}</td><td class="n">${count(0, t)}</td><td class="n">${count(1, t)}</td></tr>`).join("")}</table></div>
      <div class="panel"><h2>Top kimde, 10 saniyelik dilimlerle</h2>
        <div class="chart">${s.timeline.map(([a, b]) => `<div><i style="height:${100 * a / top}%;background:${TEAM[0]}"></i><i style="height:${100 * b / top}%;background:${TEAM[1]}"></i></div>`).join("")}</div>
        <div class="legend"><span>0:00</span><span>${mmss(match.frames / match.fps)}</span></div></div>
    </div>
    <div class="two">
      <div class="panel"><h2>Olaylar (tıkla, videoda izle)</h2><div class="events"><table></table></div></div>
      <div class="panel"><h2>Oyuncular</h2><table><tr><th>Oyuncu</th><th class="n">Görüntü</th><th class="n">Pas</th><th class="n">Top kaybı</th></tr>
        ${rows.map((p) => `<tr><td>${esc(p.name)}</td><td class="n">${mmss(p.seconds)}</td><td class="n">${p.passes ?? "–"}</td><td class="n">${p.losses ?? "–"}</td></tr>`).join("")}</table></div>
    </div></div>`);
  const table = page.querySelector(".events table");
  for (const e of s.events) {
    const who = e.player === null ? "" : match.players[e.player].name;
    const row = el(`<table><tr><td class="n" style="width:56px">${mmss(e.t)}</td><td><span class="dot" style="background:${TEAM[e.team] || ""}"></span>${esc(e.type)}</td><td>${esc(who || (e.team === null ? "" : s.teams[e.team]))}</td></tr></table>`).querySelector("tr");
    row.onclick = () => { seekTo = Math.max(0, e.t - 2); location.hash = "#mac"; };
    table.append(row);
  }
  view.replaceChildren(page);
}

// ---------- player profile and league table ----------
const SQUAD = [
  { name: "Emre Kaya", pos: "Orta saha", games: 14, goals: 11, assists: 9, pass: 84, shot: 58, duel: 61, km: 4.8, speed: 26.4, form: [6.8, 7.4, 7.1, 8.2, 7.9, 8.5, 8.1, 8.8] },
  { name: "Burak Demir", pos: "Forvet", games: 13, goals: 19, assists: 4, pass: 71, shot: 66, duel: 48, km: 4.1, speed: 28.9, form: [7.0, 7.8, 6.9, 7.5, 8.4, 8.0, 7.6, 8.3] },
  { name: "Can Yıldız", pos: "Defans", games: 14, goals: 2, assists: 6, pass: 88, shot: 31, duel: 72, km: 4.4, speed: 24.7, form: [7.2, 7.0, 7.6, 7.4, 7.9, 7.5, 8.0, 7.8] },
  { name: "Arda Şahin", pos: "Kanat", games: 11, goals: 8, assists: 12, pass: 79, shot: 49, duel: 55, km: 5.2, speed: 29.6, form: [6.5, 7.1, 7.7, 7.3, 8.1, 7.8, 8.4, 8.6] },
  { name: "Kerem Aksoy", pos: "Kaleci", games: 14, goals: 0, assists: 2, pass: 76, shot: 0, duel: 68, km: 2.3, speed: 19.8, form: [7.5, 8.1, 7.2, 7.9, 7.4, 8.3, 7.7, 8.0] },
];
let person = 0;

function heatmap(seed) {
  const spots = [[[52, 30], [62, 40], [44, 22]], [[80, 30], [86, 22], [72, 40]], [[24, 30], [18, 40], [34, 20]], [[60, 10], [78, 12], [48, 52]], [[7, 30], [10, 26], [9, 35]]][seed];
  return `<svg class="pitch" viewBox="0 0 100 60"><defs><radialGradient id="h"><stop offset="0" stop-color="#ffc24b" stop-opacity=".95"/><stop offset=".55" stop-color="#ff6b3d" stop-opacity=".45"/><stop offset="1" stop-color="#ff6b3d" stop-opacity="0"/></radialGradient></defs>
    <rect width="100" height="60" fill="#14532d"/><g fill="none" stroke="#ffffff66" stroke-width=".4"><rect x="2" y="2" width="96" height="56"/><path d="M50 2V58"/><circle cx="50" cy="30" r="8"/><rect x="2" y="17" width="13" height="26"/><rect x="85" y="17" width="13" height="26"/></g>
    ${spots.map(([x, y], i) => `<circle cx="${x}" cy="${y}" r="${18 - 3 * i}" fill="url(#h)"/>`).join("")}</svg>`;
}

function profilePage() {
  const p = SQUAD[person];
  const tile = (v, t) => `<div class="panel tile"><b>${v}</b><small>${t}</small></div>`;
  const page = el(`<div>
    <div class="tabs">${SQUAD.map((q, i) => `<button class="${i === person ? "on" : ""}">${q.name}</button>`).join("")}</div>
    <div class="hero"><div class="avatar">${p.name.split(" ").map((w) => w[0]).join("")}</div><div><h1>${p.name}</h1><div class="sub" style="margin:0">${p.pos} · bu sezon ${p.games} maç</div></div></div>
    <div class="tiles">${tile(p.goals, "gol")}${tile(p.assists, "asist")}${tile(p.km.toFixed(1) + " km", "maç başı koşu")}${tile(p.speed.toFixed(1), "en yüksek hız, km/sa")}</div>
    <div class="two">
      <div class="panel"><h2>Oyun</h2>${[["Pas isabeti", p.pass], ["Şut isabeti", p.shot], ["İkili mücadele", p.duel]].map(([t, v]) => `<div class="meter"><span>${t}</span><span><i style="width:${v}%"></i></span><b>%${v}</b></div>`).join("")}
        <h2 style="margin-top:22px">Son 8 maç puanı</h2><div class="chart" style="height:110px">${p.form.map((v) => `<div title="${v}"><i style="height:${(v - 5) * 25}%;background:var(--green);border-radius:4px"></i></div>`).join("")}</div></div>
      <div class="panel"><h2>Isı haritası</h2>${heatmap(person)}</div>
    </div></div>`);
  page.querySelectorAll(".tabs button").forEach((b, i) => { b.onclick = () => { person = i; profilePage(); }; });
  view.replaceChildren(page);
}

function leaguePage() {
  const rows = SQUAD.map((p, i) => ({ ...p, i, rating: p.form.reduce((a, b) => a + b) / p.form.length })).sort((a, b) => b.rating - a.rating);
  const page = el(`<div><h1>Liderlik tablosu</h1><p class="sub">Halı saha grubunun sezon sıralaması</p>
    <div class="panel"><table><tr><th>#</th><th>Oyuncu</th><th>Mevki</th><th class="n">Maç</th><th class="n">Gol</th><th class="n">Asist</th><th class="n">Pas %</th><th class="n">Puan</th></tr>
    ${rows.map((p, k) => `<tr data-i="${p.i}" style="cursor:pointer"><td>${k + 1}</td><td><b>${p.name}</b></td><td>${p.pos}</td><td class="n">${p.games}</td><td class="n">${p.goals}</td><td class="n">${p.assists}</td><td class="n">${p.pass}</td><td class="n"><b style="color:var(--green)">${p.rating.toFixed(1)}</b></td></tr>`).join("")}</table></div></div>`);
  page.querySelectorAll("tr[data-i]").forEach((r) => { r.onclick = () => { person = +r.dataset.i; location.hash = "#profil"; }; });
  view.replaceChildren(page);
}

// ---------- upload ----------
function uploadPage() {
  const page = el(`<div><h1>Klip yükle</h1><p class="sub">En fazla 3 dakikalık bir halı saha klibi. Her şey bu bilgisayarda işlenir, hiçbir yere gönderilmez.</p>
    <label class="drop"><b>Video seç</b><div class="note">MP4 ya da MOV · bir dakikalık klip birkaç dakika sürer</div><input type="file" accept="video/*"></label>
    <p class="note status" style="font-size:14px"></p>
    ${matchId === "demo" ? "" : '<button class="btn" style="width:auto">Demo maçına dön</button>'}</div>`);
  const input = page.querySelector("input"), status = page.querySelector(".status"), back = page.querySelector("button");
  if (back) back.onclick = () => { matchId = "demo"; match = null; chosen = 0; location.hash = "#mac"; };
  input.onchange = async () => {
    const file = input.files[0];
    if (!file) return;
    input.disabled = true;
    status.textContent = "Yükleniyor…";
    const fail = (text) => { status.textContent = text; input.disabled = false; input.value = ""; };
    try {
      const answer = await (await fetch("/api/upload", { method: "POST", body: file })).json();
      if (answer.error) return fail(answer.error);
      clearInterval(timer);
      timer = setInterval(async () => {
        const job = await (await fetch(`/api/jobs/${answer.job}`)).json();
        if (!job.done) { status.textContent = `${job.step}…`; return; }
        clearInterval(timer);
        if (job.error) return fail(job.error);
        matchId = job.match; match = null; chosen = 0;
        location.hash = "#mac";
      }, 2000);
    } catch (error) {
      fail("Yükleme başarısız oldu.");
    }
  };
  view.replaceChildren(page);
}

const PAGES = { mac: matchPage, istatistik: statsPage, profil: profilePage, lig: leaguePage, yukle: uploadPage };
function route() {
  const name = location.hash.slice(1) in PAGES ? location.hash.slice(1) : "mac";
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("on", a.hash === `#${name}`));
  PAGES[name]();
}
addEventListener("hashchange", route);
route();
