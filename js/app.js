/* The list of receptions, the reading of the open one and the table of players. */
const FIRST = "1925299-8_724", THIRDS = { defensive: "Own third", middle: "Middle third", attacking: "Final third" };
const filter = { late: true, team: "", player: "", third: "" };
let pitch = null, open = null;

/* ── the list ── */
const passes = (r) => (!filter.late || tooLate(r, 0).length) && (!filter.team || teamOf(r) === filter.team)
  && (!filter.player || `${r.match}-${r.player}` === filter.player) && (!filter.third || r.third === filter.third);
const shown = () => RECEPTIONS.filter(passes);

/* how he stood, seen from above with his team attacking upwards: his chest's cone and the passes */
function dialOf(r) {
  const up = (a) => (r.attack > 0 ? 90 : -90) + a, at = (a, d) => `${(20 + d * Math.cos(up(a) * RAD)).toFixed(1)} ${(20 - d * Math.sin(up(a) * RAD)).toFixed(1)}`;
  return `<svg viewBox="0 0 40 40" width="40" height="40" aria-hidden="true"><path d="M20 20L${at(r.chest - CURVE.cone, 18)}A18 18 0 0 0 ${at(r.chest + CURVE.cone, 18)}Z" fill="var(--on)" opacity=".18"/>`
    + r.passes.map((p) => `<path d="M${at(p.bearing, 5)}L${at(p.bearing, 18)}" stroke="var(--${isOn(r, p, 0) ? "on" : "shut"})" stroke-width="3.5" stroke-linecap="round"/>`).join("")
    + `<circle cx="20" cy="20" r="3.5" fill="var(--ink)"/></svg>`;
}
function list() {
  const all = shown();
  $("count").textContent = `${all.length} reception${all.length === 1 ? "" : "s"}`;
  $("rows").innerHTML = all.map((r) => { const n = tooLate(r, 0).length;
    return `<li><button data-id="${r.id}" ${r === open ? 'aria-current="true"' : ""}>${dialOf(r)}<span><b>${player(r, r.player).name}</b><small>${r.clock}, ${teamOf(r)}</small></span><em class="${n ? "shut" : ""}">${n ? `${n} of ${r.passes.length} too late` : "all on"}</em></button></li>`; }).join("")
    || `<li class="none">No receptions with these filters.</li>`;
  $("csv").disabled = !all.length;
  document.querySelectorAll("[data-late]").forEach((b) => b.setAttribute("aria-pressed", (b.dataset.late === "1") === filter.late));
}
function options(id, first, values) { $(id).innerHTML = `<option value="">${first}</option>` + values.map(([v, t]) => `<option value="${v}">${t}</option>`).join(""); $(id).value = filter[id]; }
function squads() {
  const seen = new Map(); for (const r of RECEPTIONS) if (!filter.team || teamOf(r) === filter.team) seen.set(`${r.match}-${r.player}`, player(r, r.player).name);
  if (!seen.has(filter.player)) filter.player = "";
  options("player", "All players", [...seen].sort((a, b) => a[1].localeCompare(b[1])));
}
function setFilter(change) { Object.assign(filter, change); options("team", "All teams", Object.values(DATA.matches).flatMap((m) => [m.home.name, m.away.name]).map((t) => [t, t])); squads(); options("third", "Whole pitch", Object.entries(THIRDS)); list(); }
for (const id of ["team", "player", "third"]) $(id).onchange = (e) => setFilter({ [id]: e.target.value });
document.querySelectorAll("[data-late]").forEach((b) => { b.onclick = () => setFilter({ late: b.dataset.late === "1" }); });
$("rows").onclick = (e) => { const b = e.target.closest("[data-id]"); if (b) { show(b.dataset.id); if (innerWidth < 1000) $("stage").scrollIntoView({ behavior: "smooth" }); } };

function step(by) { const all = shown(), i = all.indexOf(open); if (all.length) show(all[i < 0 ? 0 : (i + by + all.length) % all.length].id); }
$("back").onclick = () => step(-1); $("forth").onclick = () => step(1);

/* a clip list for the video room */
$("csv").onclick = () => {
  const cell = (v) => /[",\n]/.test(v) ? `"${String(v).replaceAll('"', '""')}"` : v ?? "", say = (r, list) => list.map((p) => player(r, p.id).name).join("; ");
  const rows = shown().map((r) => { const half = sides(r)?.better ?? null, late = tooLate(r, 0);
    return [r.match, DATA.matches[r.match].date, fixture(r.match), r.period, r.clock, r.touch, teamOf(r), player(r, r.player).name, THIRDS[r.third], player(r, r.rival).name, r.arrival, r.ball === null ? "" : Math.round(openToBall(r, 0)),
      say(r, r.passes.filter((p) => !late.includes(p))), say(r, late), half === null ? "" : say(r, tooLate(r, half)), whatHeDid(r)]; });
  const text = [["match_id", "date", "match", "period", "clock", "frame", "team", "receiver", "zone", "opponent", "opponent_arrival_s", "degrees_from_square_to_ball", "passes_on", "passes_too_late", "too_late_if_half_turned", "what_he_did"], ...rows].map((r) => r.map(cell).join(",")).join("\r\n");
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob(["\ufeff" + text], { type: "text/csv" })); a.download = "receptions.csv"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

/* ── the open reception ── */
async function show(id, run = true) {
  const r = RECEPTIONS.find((q) => q.id === id) ?? RECEPTIONS.find((q) => q.id === FIRST);
  open = r; document.querySelectorAll("#rows [data-id]").forEach((b) => b.toggleAttribute("aria-current", b.dataset.id === r.id));
  const row = document.querySelector("#rows [aria-current]"), box = $("rows"); if (row && box.scrollHeight > box.clientHeight) { const y = row.offsetTop - box.offsetTop; if (y < box.scrollTop || y > box.scrollTop + box.clientHeight - 70) box.scrollTop = y - row.offsetHeight; }
  $("ctx").textContent = `${player(r, r.player).name} receives from ${player(r, r.passer).name}. ${fixture(r.match)}, ${r.clock}.`;
  $("key").textContent = `Seconds to bring his chest round. The mark is ${surname(r, r.rival)}'s arrival, ${sec(r.arrival)}.`;
  $("yaw").disabled = false; $("better").hidden = $("worse").hidden = !sides(r); read();
  history.replaceState(null, "", "#" + r.id);
  try { await pitch.load(r, run); $("fail").hidden = true; } catch (e) { $("fail").hidden = false; $("fail").textContent = "This clip did not load. Check the connection and choose it again."; }
}
const SCALE = FULL_TURN * 1.15;
let written = "";
function read() {                                                               // everything that changes as he turns
  const r = open, yaw = pitch.now === r ? pitch.state.yaw : 0, now = r.id + yaw; if (now === written) return; written = now;
  $("verdict").textContent = verdict(r, yaw); $("say").textContent = explain(r, yaw);
  $("passes").className = r.passes.length > 3 ? "many" : "";
  $("passes").innerHTML = r.passes.map((p) => { const t = secondsTo(r, p, yaw), ok = isOn(r, p, yaw);
    const look = p.looked === null ? "not faced in 2\u00a0s" : p.looked < 0.1 ? "faced at the touch" : `last faced ${p.looked.toFixed(1)}\u00a0s before`;
    return `<li style="--c:var(--${ok ? "on" : "shut"})"><div class="top"><span>${player(r, p.id).name}</span><span>${ok ? (t ? `On after a turn, ${sec(t)}` : "On, no turn needed") : `Too late, ${sec(t)}`}</span></div>
      <div class="bar"><i style="width:${t / SCALE * 100}%"></i><b style="left:${r.arrival / SCALE * 100}%"></b></div>
      <div class="sub">xThreat ${p.xthreat < 0.001 ? "under 0.001" : p.xthreat.toFixed(3)}${p.line ? ", breaks a line" : ""}, ${look}</div></li>`; }).join("");
  $("yaw").value = yaw; $("yawOut").textContent = r.ball === null ? (yaw ? `${Math.abs(yaw)}° ${yaw > 0 ? "left" : "right"}` : "") : `${Math.round(openToBall(r, yaw))}° from the ball`;
  $("yaw").setAttribute("aria-valuetext", `${$("yawOut").textContent}, ${r.passes.length - tooLate(r, yaw).length} of ${r.passes.length} passes on`);
  $("real").setAttribute("aria-pressed", yaw === 0); const s = sides(r); $("better").setAttribute("aria-pressed", !!s && yaw !== 0 && yaw === s.better); $("worse").setAttribute("aria-pressed", !!s && yaw !== 0 && yaw === s.worse);
}
function clock() {
  const s = pitch.state, d = s.t - pitch.touch, at = pitch.atTouch();
  $("time").max = pitch.end.toFixed(2); $("time").value = s.t; $("now").textContent = at ? "First touch" : `${d < 0 ? "−" : "+"}${Math.abs(d).toFixed(1)} s`;
  $("run").textContent = s.playing ? "Pause" : at ? "See what he did" : s.t >= pitch.end ? "Replay" : "Play";
}
$("better").title = $("worse").title = `${TYPICAL}° from square to the ball: half the receivers in these matches stood that open or more`;
$("run").onclick = () => pitch.state.playing ? pitch.pause() : pitch.play();
$("time").oninput = (e) => pitch.seek(+e.target.value);
$("yaw").oninput = (e) => pitch.turn(+e.target.value);
for (const side of ["better", "worse"]) $(side).onclick = () => pitch.turn(sides(open)[side], true);
$("real").onclick = () => pitch.turn(0, true);

/* ── the players ── */
function people() {
  const rows = new Map(), middle = (v) => { v.sort((a, b) => a - b); const i = v.length / 2; return v.length ? (v.length % 2 ? v[Math.floor(i)] : (v[i - 1] + v[i]) / 2) : null; };
  for (const r of RECEPTIONS) for (const [key, name] of [[teamOf(r), teamOf(r)], [`${r.match}-${r.player}`, player(r, r.player).name]]) {
    const q = rows.get(key) ?? { key, name, team: teamOf(r), n: 0, open: [], passes: 0, late: 0, square: 0, half: 0 }; rows.set(key, q);
    q.n++; q.passes += r.passes.length; q.late += tooLate(r, 0).length;
    if (r.ball !== null) q.open.push(openToBall(r, 0));
  }
  const line = (q, th) => `<tr><th scope="row">${th}</th><td>${q.n}</td><td>${q.open.length ? Math.round(middle(q.open)) + "°" : ""}</td><td>${q.passes}</td><td>${q.late}</td></tr>`;
  $("people").innerHTML = [...rows.values()].filter((q) => q.key === q.team).map((t) => `<details><summary><span>${t.name}</span><span>${t.n} receptions, ${t.late} of ${t.passes} passes too late</span></summary><table>
    <thead><tr><th scope="col">Receiver</th><th scope="col">Receptions</th><th scope="col">From square</th><th scope="col">Passes</th><th scope="col">Too late</th></tr></thead><tbody>${[...rows.values()].filter((q) => q.team === t.team && q.key !== q.team).sort((a, b) => b.n - a.n || a.name.localeCompare(b.name)).map((q) => line(q, `<button data-player="${q.key}">${q.name}</button>`)).join("")}</tbody></table></details>`).join("");
  $("people").onclick = (e) => { const b = e.target.closest("[data-player]"); if (!b) return; setFilter({ late: false, team: "", third: "", player: b.dataset.player }); step(0); scrollTo({ top: 0, behavior: "smooth" }); };
}

document.querySelector("[data-late='1'] span").textContent = RULE.close.receptions_late; document.querySelector("[data-late='0'] span").textContent = RULE.close.receptions;
const STANCE = RULE.stance, HALF = STANCE.angle.indexOf(TYPICAL);
$("claim").textContent = `The wrong side costs ${Math.round(STANCE.worse[HALF] / STANCE.better[HALF])} times the passes`;
$("lead").textContent = `Had every receiver opened up ${TYPICAL}° with the opponent on him, ${STANCE.better[HALF]} of ${STANCE.options} passes would come too late on his better side and ${STANCE.worse[HALF]} on the other.`;
$("proof").textContent = `And too late means not played: players used ${Math.round(100 * RULE.rule.late.share)}% of the passes that came too late, and ${Math.round(100 * RULE.rule.in_time.share)}% of the ones in time.`;

/* ── the story's buttons: each one does something to a real play ── */
const CUED = "1925299-8_472";                                                       // team-mates one way, away from the opponent the other
const ANYWAY = RECEPTIONS.find((r) => tooLate(r, 0).some((p) => p.id === r.to));   // too late by the rule, and played
async function act(what) {
  const up = () => $("stage").scrollIntoView({ behavior: "smooth", block: innerWidth < 1000 ? "start" : "nearest" });
  if (what === "list") { setFilter({ late: true, team: "", player: "", third: "" }); $("side").scrollIntoView({ behavior: "smooth" }); return; }
  if (what === "csv") { setFilter({ late: true, team: "", player: "", third: "" }); $("csv").click(); return; }
  up();
  if (what === "mates" || what === "away") { await show(CUED, false); setTimeout(() => pitch.turn(sides(open)[what === "mates" ? "better" : "worse"], true), 350); return; }
  if (what === "anyway") { await show(ANYWAY.id); return; }
  await show(FIRST, false);
  if (what === "race") pitch.play(); else setTimeout(() => pitch.turn(sides(open)[what], true), 350);
}
document.querySelectorAll("[data-act]").forEach((b) => { b.onclick = () => act(b.dataset.act); });
$("copy").onclick = async () => {
  const yaw = pitch.state.yaw, link = location.protocol.startsWith("http") ? ` ${location.href}` : "";
  const text = `${player(open, open.player).name}, ${open.clock}, ${fixture(open.match)} (match ${open.match}, event ${open.id.split("-")[1]})${yaw ? `, turned ${Math.abs(yaw)}° ${yaw > 0 ? "left" : "right"}` : ""}: ${verdict(open, yaw)}.${link}`;
  try { await navigator.clipboard.writeText(text); } catch { const t = document.createElement("textarea"); t.value = text; document.body.append(t); t.select(); document.execCommand("copy"); t.remove(); }
  $("copied").textContent = `Copied: ${text}`;
};
setFilter({}); people();
document.fonts.load("800 20px Anybody").then(async () => {
  pitch = await makePitch(() => { if (pitch?.now === open) { read(); clock(); } });
  window.review = { pitch, show, step, filter, setFilter, shown, get open() { return open; } };
  await show(location.hash.slice(1) || FIRST);
  addEventListener("hashchange", () => { if (location.hash.slice(1) !== open.id) show(location.hash.slice(1)); });
});
