/* What the page's rule rests on. */
{
  const r = RULE.rule, s = RULE.stance, far = RULE.elsewhere, pct = (v) => `${(v * 100).toFixed(1)}%`, num = (n) => n.toLocaleString("en-GB"), c = CURVE;
  const at = (deg) => s.angle.indexOf(deg), half = at(54), enough = at(42);
  {
    const q = RULE.side, whole = (v) => Math.round(v * 100), of = (d) => `${num(d.lost)} of ${num(d.n)}`, k = q.cues;
    $("c1").textContent = `What can a player go by before the ball comes? Each cue was tried with everybody where they stood half a second before the first touch: ${num(q.receptions)} receptions with the opponent close in ${q.matches} matches, ${num(k.mates.n)} of them with one side better than the other.`;
    $("c2").textContent = `The side where his team-mates are is the better one ${whole(k.mates.right)}% of the time. Away from the nearest opponent, ${whole(k.nearest.right)}%, no better than a coin: the opponent tends to be goal side of him, and in ${whole(q.away_is_backwards)}% of the receptions getting away from him means opening up away from goal.`;
    $("c3").textContent = `Does it expose the ball? Not that these matches show. When the two cues pull to opposite sides, receivers who opened up to their team-mates lost the ball ${of(q.torn.to_mates)} times; the ones who opened up away from the opponent, ${of(q.torn.away)}.`;
    $("c4").textContent = `It is a cue for learning, not a law. In the two matches with body pose it gets ${whole(q.mates_there)}% right and the players themselves got ${whole(q.players)}%. O'Shea, at the top, is one of its misses.`;
    $("cues").innerHTML = [["To his team-mates", "mates", "--on"], ["Inside", "inside", "--on"], ["To the opponents' goal", "goal", "--on"], ["Away from the nearest opponent", "nearest", "--shut"], ["Away from the three nearest", "three", "--shut"]]
      .map(([n, c, v]) => `<div><span>${n}: <b>${whole(k[c].right)}%</b></span><span class="bar" style="--c:var(${v})"><i style="width:${k[c].right * 100}%"></i></span></div>`).join("");
  }
  $("s1").textContent = `With the opponent this close, ${s.as_they_were} of ${s.options} passes were too late as the receivers stood. Square to the ball it would have been ${s.better[0]}. Opened up ${s.angle[half]}°, like the median receiver, it would have been ${s.better[half]} on each man's better side and ${s.worse[half]} on the other.`;
  $("s2").textContent = `About ${s.angle[enough]}° to the better side already leaves ${s.better[enough]}: opening up further adds little. What a player needs before the ball comes is which side.`;
  $("t1").textContent = `Nine passes in ten leave with the chest within ${Math.round(c.cone)}° of the target. When the pass a player ends up choosing sits further round than that, his chest needs a median of ${c.seconds[0].toFixed(2)} s at ${Math.round(c.angle[0])}° and ${c.seconds.at(-1).toFixed(2)} s with it behind him.`;
  $("t2").textContent = `Measured on ${num(c.n.reduce((a, b) => a + b))} turns, from the ${num(RULE.receptions)} receptions with a sound pose of the receiver in two A-League matches. Each match gives much the same curve.`;
  $("t3").textContent = `Each match was judged with the curve of the other. When the nearest opponent arrives before the chest is round, the pass was played ${r.late.played} times in ${r.late.n}. Being behind him is not the reason: with the option just as far behind (120° or more) but time to turn, it was played ${r.behind_in_time.played} times in ${r.behind_in_time.n}.`;
  $("t4").textContent = `The rule also holds in ${far.matches} matches it never saw, where there is no body pose and the chest is a model's guess. The gap is smaller there, as it should be: of its ${RULE.guessed.flagged} "too late" calls in the two matches with body pose, ${RULE.guessed.right} were right.`;
  { const o = ANYWAY, p = o.passes.find((q) => q.id === o.to);
    $("t5").textContent = `The list has ${RULE.close.late} passes too late. The ${s.as_they_were} counted at the top leave out ${RECEPTIONS.filter((q) => q.ball === null).length} receptions where the ball had moved under 2 m in the half second before, too little to say which way he was facing it. One of the ${RULE.close.late} was played all the same: ${player(o, o.player).name} to ${player(o, o.to).name}. He needed ${sec(secondsTo(o, p, 0))}; the opponent took ${sec(o.arrival)}.`; }
  { const l = RULE.lost, [gap, low, high] = l.gap, side = (v) => `${Math.abs(v).toFixed(0)} ${v < 0 ? "fewer" : "more"}`;
    $("t6").textContent = `What this does not show is that a closed body loses more balls. Of the ${l.late.n} receptions with a pass too late, ${l.late.lost} ended in a loss or a failed pass; of the other ${l.rest.n}, ${l.rest.lost}. That is ${gap.toFixed(1)} more in every hundred, and it could be anything from ${side(low)} to ${side(high)}: two matches cannot settle it.`; }
  $("u1").textContent = `Correct the side before the amount. Opened up ${s.angle[half]}° to the wrong side, receivers would have been too late for ${s.worse[half]} passes; just as open to the other, for ${s.better[half]}. The cue I would give him before the ball comes: find your team-mates, not the way out from the opponent.`;
  $("u2").textContent = `Before you mark a pass as missed, check that he had time to turn to it. In these two matches, ${RULE.close.receptions_late} receptions had at least one passing option that the body he had could not reach before the opponent.`;
  const bars = (rows) => rows.map(([n, d, k]) => `<div><span>${n}: <b>${pct(d.share)}</b> of ${num(d.n)}</span><span class="bar" style="--c:var(${k})"><i style="width:${d.share * 200}%"></i></span></div>`).join("");
  $("shares").innerHTML = `<p>Two matches, chest measured</p>` + bars([["Too late", r.late, "--shut"], ["Behind him, in time", r.behind_in_time, "--on"], ["All in time", r.in_time, "--on"]])
    + `<p>${far.matches} other matches, chest guessed, opponent close</p>` + bars([["Too late", far.late, "--shut"], ["All in time", far.in_time, "--on"]]);
  $("notes").innerHTML = [
    `The better side is the one that leaves fewer passes too late with the chest ${s.angle[half]}° from the ball. At 30° or 80°, and looking 0.2 s or 1 s before the touch, the team-mates cue stays between ${Math.round(RULE.side.cues.mates.elsewhere[0] * 100)}% and ${Math.round(RULE.side.cues.mates.elsewhere[1] * 100)}%. Team-mates count within 25 m. How the ball was protected is not measured, and in the ${far.matches} matches without body pose the side he opened up to is the model's guess.`,
    `The turn time is a median over players who did make the pass. The opponent keeps his speed for 0.7 s and then runs straight at 5 m/s, as in <a href="https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking">LaurieOnTracking</a>'s pitch control.`,
    `Turning him changes his chest and nothing else: team-mates, opponents and ball stay where they were, and a pass that is on can still be cut out. His better side is known here because the play is over.`,
    `Two matches: enough to test the rule, not to rate players. xThreat, passing options and lines broken are SkillCorner's.`,
    `Without body pose the model misses the chest by a median of ${DATA.results.scores.receiving.model.median}° at receptions (taking the direction he runs in misses by ${DATA.results.scores.receiving.run.median}°). Good enough to test the rule over many matches, not to judge one play, so those matches are not in the list.`,
    `A paler body is one the cameras did not resolve: his position is tracked, his movement is borrowed from a player who ran the same way.`,
    `A player's view points where his head pointed. His eyes can look elsewhere, so it shows what was in front of him, not what he saw. "Faced" means within 60° of where the head pointed.`,
    `Data: <a href="https://github.com/SkillCorner/opendata">SkillCorner open data</a> and <a href="https://huggingface.co/datasets/SkillCorner/opendata-bodypose">body pose</a>, MIT. Bodies learnt from fits made with <a href="https://github.com/jaime-oriol/trackviz">trackviz</a> on Meta's <a href="https://github.com/facebookresearch/MHR">MHR</a>.`].map((t) => `<li>${t}</li>`).join("");

  const draw = (box, make) => { const go = () => { const w = box.clientWidth, h = Math.min(380, Math.max(270, w * 0.62)); make(box, w, h); }; new ResizeObserver(go).observe(box); };
  const degrees = (x, h, list) => list.map((a) => `<text x="${x(a)}" y="${h - 24}" text-anchor="${a === 180 ? "end" : "middle"}">${a}°</text>`).join("");

  draw($("stanceChart"), (box, w, h) => {
    const l = 44, b = 48, top = 300, x = (a) => l + a / 180 * (w - l - 12), y = (n) => h - b - n / top * (h - b - 10), path = (v) => v.map((n, i) => `${x(s.angle[i]).toFixed(1)},${y(n).toFixed(1)}`).join(" ");
    box.innerHTML = `<svg viewBox="0 0 ${w} ${h}" height="${h}" role="img" aria-label="Passes too late by how far the receiver is from square to the ball: at ${s.angle[half]} degrees, ${s.better[half]} on the better side and ${s.worse[half]} on the other">
      ${[0, 100, 200, 300].map((n) => `<line x1="${l}" x2="${w - 12}" y1="${y(n)}" y2="${y(n)}" stroke="${css("--rule")}"/><text x="${l - 8}" y="${y(n) + 5}" text-anchor="end">${n}</text>`).join("")}
      ${degrees(x, h, [0, 60, 120, 180])}<text x="${w - 12}" y="${h - 2}" text-anchor="end">chest from square to the ball</text>
      <line x1="${l}" x2="${w - 12}" y1="${y(s.as_they_were)}" y2="${y(s.as_they_were)}" stroke="${css("--ink")}" stroke-width="1.5" stroke-dasharray="5 4"/>
      <polyline points="${path(s.worse)}" fill="none" stroke="${css("--shut")}" stroke-width="3" stroke-linejoin="round"/><polyline points="${path(s.better)}" fill="none" stroke="${css("--on")}" stroke-width="3" stroke-linejoin="round"/>
      <text class="k" x="${x(48)}" y="${y(s.worse[at(48)]) - 14}" text-anchor="end">his worse side</text><text class="k" x="${x(118)}" y="${y(88)}" text-anchor="end">his better side</text><text x="${x(62)}" y="${y(s.as_they_were) - 8}">as they stood: ${s.as_they_were}</text>
      <g class="read"><line y1="${y(top)}" y2="${y(0)}" stroke="${css("--ink")}"/><circle r="6" fill="${css("--shut")}" stroke="${css("--paper")}" stroke-width="2"/><circle r="6" fill="${css("--on")}" stroke="${css("--paper")}" stroke-width="2"/></g></svg>`;
    const g = box.querySelector(".read"), [one, two] = g.querySelectorAll("circle");
    const show = (i) => { g.firstElementChild.setAttribute("x1", x(s.angle[i])); g.firstElementChild.setAttribute("x2", x(s.angle[i])); one.setAttribute("cx", x(s.angle[i])); one.setAttribute("cy", y(s.worse[i])); two.setAttribute("cx", x(s.angle[i])); two.setAttribute("cy", y(s.better[i]));
      $("stanceOut").textContent = `At ${s.angle[i]}°: ${s.better[i]} too late on his better side, ${s.worse[i]} on the other, of ${s.options}`; };
    show(half); box.onpointermove = (e) => { const a = (e.clientX - box.getBoundingClientRect().left - l) / (w - l - 12) * 180; show(clamp(Math.round(a / (s.angle[1] - s.angle[0])), 0, s.angle.length - 1)); }; box.onpointerleave = () => show(half);
  });
  draw($("turnChart"), (box, w, h) => {
    const l = 44, b = 48, x = (a) => l + a / 180 * (w - l - 12), y = (v) => h - b - v / 1.4 * (h - b - 14), line = (k) => [[0, 0], [k.cone, 0], ...k.angle.map((a, i) => [a, k.seconds[i]])].map(([a, v]) => `${x(a).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    box.innerHTML = `<svg viewBox="0 0 ${w} ${h}" height="${h}" role="img" aria-label="Turn time rises from zero at ${Math.round(c.cone)} degrees to ${c.seconds.at(-1)} seconds behind him">
      <rect x="${x(0)}" y="${y(1.4)}" width="${x(c.cone) - x(0)}" height="${y(0) - y(1.4)}" fill="${css("--on")}" opacity=".1"/><text x="${x(4)}" y="${y(1.25)}">No turn needed</text>
      ${[0, 0.5, 1].map((v) => `<line x1="${l}" x2="${w - 12}" y1="${y(v)}" y2="${y(v)}" stroke="${css("--rule")}"/><text x="${l - 8}" y="${y(v) + 5}" text-anchor="end">${v}</text>`).join("")}
      ${degrees(x, h, [0, 60, 120, 180])}<text x="${w - 12}" y="${h - 2}" text-anchor="end">angle of the pass from his chest</text>
      ${Object.values(RULE.curve_by_match).map((k) => `<polyline points="${line(k)}" fill="none" stroke="${css("--soft")}" stroke-width="1.5" stroke-dasharray="4 4"/>`).join("")}
      <polyline points="${line(c)}" fill="none" stroke="${css("--on")}" stroke-width="3" stroke-linejoin="round"/>
      ${c.angle.map((a, i) => `<circle cx="${x(a)}" cy="${y(c.seconds[i])}" r="6" fill="${css("--on")}" stroke="${css("--paper")}" stroke-width="2"><title>${Math.round(a)}°: ${c.seconds[i].toFixed(2)} s, ${c.n[i]} turns</title></circle>`).join("")}
      <text class="k" x="${x(c.angle[2]) - 12}" y="${y(c.seconds[2]) - 12}" text-anchor="end">both matches</text><text x="${x(c.angle[2]) + 4}" y="${y(0.12)}" text-anchor="start">dashed: each one</text></svg>`;
  });
}
