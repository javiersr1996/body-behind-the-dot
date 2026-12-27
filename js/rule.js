/* The rule of reception.py and the words the page puts on it. Angles in degrees on the pitch plane. */
const $ = (id) => document.getElementById(id);
const RAD = Math.PI / 180, clamp = (v, a, b) => Math.min(Math.max(v, a), b), lerp = (a, b, u) => a + (b - a) * u;
const wrap = (d) => ((d + 180) % 360 + 360) % 360 - 180;
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const RULE = DATA.results.receiving, CURVE = RULE.curve, FULL_TURN = CURVE.seconds.at(-1);
const KNOTS = [[CURVE.cone, 0], ...CURVE.angle.map((a, i) => [a, CURVE.seconds[i]])];
const TYPICAL = Math.round(RULE.open_to_ball.p50);

function turnTime(off) {
  const a = Math.abs(wrap(off));
  if (a <= KNOTS[0][0]) return 0;
  for (let i = 1; i < KNOTS.length; i++) if (a <= KNOTS[i][0]) {
    const [[a0, s0], [a1, s1]] = [KNOTS[i - 1], KNOTS[i]];
    return lerp(s0, s1, (a - a0) / (a1 - a0));
  }
  return FULL_TURN;
}

/* a reception r with the receiver turned `yaw` from how he stood */
const secondsTo = (r, pass, yaw) => turnTime(pass.bearing - r.chest - yaw);
const isOn = (r, pass, yaw) => r.arrival > secondsTo(r, pass, yaw);
const tooLate = (r, yaw) => r.passes.filter((p) => !isOn(r, p, yaw));
const openToBall = (r, yaw) => Math.abs(wrap(r.ball - r.chest - yaw));

/* half-turned as the median receiver, to the side that leaves more passes on and to the other */
function sides(r) {
  if (r.ball === null) return null;
  const [better, worse] = [r.ball + TYPICAL, r.ball - TYPICAL].map((chest) => Math.round(wrap(chest - r.chest)))
    .sort((a, b) => tooLate(r, a).length - tooLate(r, b).length || Math.abs(a) - Math.abs(b));
  return { better, worse };
}

/* ── names and words ── */
const player = (r, id) => DATA.matches[r.match].players[id];
const surname = (r, id) => { const [first, ...rest] = player(r, id).name.split(" "); return first.endsWith(".") ? rest.join(" ") : rest.at(-1) ?? first; };
const teamOf = (r, id = r.player) => DATA.matches[r.match][player(r, id).side].name;
const fixture = (id) => `${DATA.matches[id].home.name} v ${DATA.matches[id].away.name}`;
const sec = (s) => `${s.toFixed(2)}\u00a0s`;
const names = (list) => list.length < 2 ? list.join("") : `${list.slice(0, -1).join(", ")} and ${list.at(-1)}`;

function whatHeDid(r) {
  const after = (r.end - r.touch) / 10, when = after < 0.15 ? "first time" : `${after.toFixed(1)}\u00a0s later`;
  if (r.did === "pass") return `He played it to ${surname(r, r.to)} ${when}${r.found ? "" : " and it did not get there"}.`;
  return { possession_loss: `He lost it ${after < 0.15 ? "at once" : when}.`, shot: `He shot ${when}.`,
    foul_suffered: `He was fouled ${after < 0.15 ? "at once" : when}.`, clearance: `He cleared it ${when}.` }[r.did];
}

function verdict(r, yaw) {
  const late = tooLate(r, yaw).map((p) => surname(r, p.id));
  return late.length ? `Too late for ${names(late)}` : r.passes.length === 1 ? `The pass to ${surname(r, r.passes[0].id)} is on` : r.passes.length === 2 ? "Both passes are on" : `All ${r.passes.length} passes are on`;
}

function explain(r, yaw) {
  const say = (p) => `${surname(r, p.id)} (${sec(secondsTo(r, p, yaw))})`, he = surname(r, r.player);
  const late = tooLate(r, yaw), turn = r.passes.filter((p) => isOn(r, p, yaw) && secondsTo(r, p, yaw) > 0);
  return `${surname(r, r.rival)} gets there in ${sec(r.arrival)}. `
    + (turn.length ? `${he} has time to turn to ${names(turn.map(say))}${late.length ? `, not to ${names(late.map(say))}` : ""}.`
      : late.length ? `${he} cannot turn to ${names(late.map(say))} before that.` : `${he} has ${r.passes.length === 1 ? "it" : "them all"} in front of him.`)
    + (yaw ? "" : ` ${whatHeDid(r)}`);
}
