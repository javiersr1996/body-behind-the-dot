"""Measure the receiving rule and the torso model; write results.json and data/receptions.js (the page's list)."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import reception as R
import side as S
import torso as T

HERE = Path(__file__).parent
SEED = 7
CURVE = range(-15, 1)             # tenths of a second before a reception the model also learns from
BEHIND = 120                      # degrees from the chest
TEAMS = {"Brisbane FC": "Brisbane Roar"}  # SkillCorner's short names that nobody uses

deg = lambda a: np.abs(np.degrees(T.wrap(a)))
rnd = lambda v, n=1: round(float(v), n)


def samples(m: T.Match, events: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """One row per second of every posed player (k = -99), plus the receiver before each reception."""
    pose = T.load_pose(m.id)
    pose["f"] = np.floor(pose.pose_frame * 0.4 + 0.5).astype(int)  # 25 fps -> 10 fps
    pose["j"] = pd.Series(m.players.index, m.players.player_id).reindex(pose.player_id).to_numpy(int)
    rec = events[events.start_type == "pass_reception"].reset_index(drop=True)
    rec["rid"] = rec.index
    around = pd.concat([rec.assign(f=rec.frame_start + k, k=k) for k in CURVE])
    one = pose.drop_duplicates(["player_id", "f"])[["player_id", "f", "j", "torso"]]
    d = pd.concat([pose[pose.pose_frame % 25 == 0].assign(k=-99),
                   around.merge(one, on=["player_id", "f"])], ignore_index=True)
    d = d[d.f > max(T.LAGS)]
    x, to_ball = T.features(m, d.f.to_numpy(), d.j.to_numpy(int))
    ok = np.isfinite(to_ball)
    x, d = x[ok], d[ok].reset_index(drop=True)
    d["mid"], d["to_ball"] = m.id, to_ball[ok]
    return x, d


def fit(x, d):
    # one in three of the reception frames, at triple weight, so the hard moment is not drowned out
    keep = ((d.k == -99) | (d.k % 3 == 0)).to_numpy()
    w = np.where(d.k[keep] == -99, 1, 3)
    return T.TorsoModel().fit(x[keep], d.to_ball.to_numpy()[keep], d.torso.to_numpy()[keep], w)


def blend(x, d, rows):
    rows = rows.to_numpy()
    return T.Blend().fit(x[rows], d.to_ball.to_numpy()[rows], d.torso.to_numpy()[rows])


def scores(d: pd.DataFrame, rng) -> dict:
    """Median error and share within 30 degrees, model against its rivals."""
    row = lambda g: {"n": len(g)} | {r: {"median": rnd(g[f"e_{r}"].median()),
                                         "within30": rnd((g[f"e_{r}"] < 30).mean(), 3)}
                                     for r in ("model", "mix", "still", "run", "ball")}
    every, rec = d[d.k == -99], d[d.k == 0]
    out = {"all": row(every), "slow": row(every[every.speed < 2]),
           "jog": row(every[every.speed.between(2, 4)]), "fast": row(every[every.speed > 4]),
           "receiving": row(rec)}
    out["by_match"] = {str(m): row(g)["model"]["median"] for m, g in every.groupby("mid")}
    for name, g in (("all", every), ("receiving", rec)):
        groups = [v.to_numpy() for _, v in g.groupby("player_id")[["e_model", "e_mix"]]]
        boot = np.array([np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]), 0)
                         for _ in range(300)])
        ci = lambda v: [rnd(q) for q in np.quantile(v, [0.025, 0.975])]
        out[name]["model"]["ci95"] = ci(boot[:, 0])
        out[name]["edge_over_mix"] = {"median": rnd(g.e_mix.median() - g.e_model.median()),
                                      "ci95": ci(boot[:, 1] - boot[:, 0])}
    return out


def torso_scores(data, models, matches, rng) -> dict:
    """The model's miss on each match, trained on the other, against simpler guesses."""
    parts = []
    for mid, other in zip(T.POSE_MATCHES, T.POSE_MATCHES[::-1]):
        x, d = data[mid]
        guess, _ = models[mid].predict(x, d.to_ball.to_numpy())
        ball, (x_other, d_other) = d.to_ball.to_numpy(), data[other]
        # the blend gets its best chance: one fitted on all moments, another only on receptions
        d = d.assign(mix=np.where(d.k == -99, blend(x_other, d_other, d_other.k == -99).predict(x, ball),
                                  blend(x_other, d_other, d_other.k >= -3).predict(x, ball)),
                     still=fit(T.without_movement(x_other), d_other).predict(T.without_movement(x), ball)[0])
        step = matches[mid].pos[d.f, d.j.astype(int)] - matches[mid].pos[d.f - 3, d.j.astype(int)]
        parts.append(d.assign(guess=guess, speed=np.hypot(*step.T) / 0.3, run=np.arctan2(step[:, 1], step[:, 0])))
    d = pd.concat(parts, ignore_index=True)
    for rule, a in (("model", d.guess), ("mix", d.mix), ("still", d.still), ("run", d.run), ("ball", d.to_ball)):
        d[f"e_{rule}"] = deg(a - d.torso)
    return scores(d, rng)


def curve_dict(c: R.TurnCurve) -> dict:
    return {"cone": rnd(c.cone), "angle": [rnd(a) for a in c.angle], "seconds": [rnd(s, 2) for s in c.seconds],
            "n": [int(n) for n in c.n]}


def receiving(matches, rec, curve, models, rng) -> dict:
    """The turn curve, the rule tried on the match that did not set the curve, what the body decides
    when the opponent is close, and the same rule with guessed chests on the matches without pose."""
    a, b = T.POSE_MATCHES
    own = {mid: R.turn_curve(r) for mid, r in rec.items()}
    every = pd.concat(rec.values(), ignore_index=True)
    o = pd.concat([R.options(matches[a], rec[a], own[b]), R.options(matches[b], rec[b], own[a])], ignore_index=True)
    behind = o[(deg(o.off) >= BEHIND) & (o.spare > 0)]
    to_ball = deg(every.open_to_ball.dropna())

    near = R.close(pd.concat([R.options(matches[m], rec[m], curve) for m in matches], ignore_index=True), curve)
    side = near.merge(every[["mid", "event_id", "open_to_ball"]], on=["mid", "event_id"]).open_to_ball
    late, groups = near.spare <= 0, ["mid", "event_id"]
    guess = pd.concat([R.guessed(m, models[mid]) for mid, m in matches.items()])
    guess = near.merge(guess[[*groups, "chest"]], on=groups, suffixes=("", "_guess"))
    flagged, real = guess.arrival <= curve(guess.bearing - guess.chest_guess), guess.spare <= 0
    return {"receptions": len(every), "options": len(o), "curve": curve_dict(curve),
            "curve_by_match": {str(m): curve_dict(c) for m, c in own.items()},
            "rule": R.rule_check(o, rng) | {"behind_in_time": {
                "n": len(behind), "played": int(behind.targeted.sum()), "share": rnd(behind.targeted.mean(), 3)}},
            "open_to_ball": {"n": len(to_ball)} | {f"p{q}": rnd(np.percentile(to_ball, q)) for q in (25, 50, 75, 90)},
            "close": {"receptions": near.groupby(groups).ngroups, "options": len(near), "late": int(late.sum()),
                      "receptions_late": near[late].groupby(groups).ngroups},
            "stance": R.stance(near, side, curve),
            "guessed": {"flagged": int(flagged.sum()), "right": int((flagged & real).sum()), "late": int(real.sum())}}


def elsewhere(mid: int, model, curve) -> pd.DataFrame:
    m = T.load_match(mid)
    return R.close(R.options(m, R.guessed(m, model), curve), curve)


def listed(m: T.Match, rec: pd.DataFrame, curve: R.TurnCurve) -> list[dict]:
    """The page's receptions: every one where the body can decide, in the order they happened."""
    events, head = T.load_events(m.id).set_index("event_id"), R.heads(m.id)
    ids = m.players.player_id.to_numpy()
    options = dict(list(R.close(R.options(m, rec, curve), curve).groupby("event_id")))
    out = []
    for r in rec[rec.event_id.isin(options)].itertuples():
        e, o = events.loc[r.event_id], options[r.event_id].sort_values("xthreat", ascending=False)
        id_ = lambda v: None if pd.isna(v) else int(v)
        out.append({
            "id": f"{m.id}-{r.event_id}", "match": m.id, "period": int(e.period), "clock": e.time_start.split(".")[0],
            "touch": int(r.frame), "end": int(e.frame_end), "player": int(r.player_id), "passer": id_(e.passer_id),
            "third": e.third_start.split("_")[0], "attack": int(m.attack[r.frame, r.j]), "chest": rnd(np.degrees(r.chest)),
            "ball": None if np.isnan(r.open_to_ball) else rnd(np.degrees(T.wrap(r.chest + r.open_to_ball))),
            "rival": int(ids[o.rival.iloc[0]]), "arrival": rnd(o.arrival.iloc[0], 2), "did": e.end_type,
            "to": id_(e.player_targeted_id) if e.end_type == "pass" else None,
            "found": e.pass_outcome == "successful" if e.end_type == "pass" else None,
            "passes": [{"id": int(p.option_id), "xthreat": rnd(p.xthreat, 4), "line": isinstance(p.line, str),
                        "bearing": rnd(np.degrees(p.bearing)), "looked": look}
                       for p, look in zip(o.itertuples(index=False), R.last_look(m, r, o, head))]})
    return out


def lost(receptions: list[dict], curve: R.TurnCurve, rng) -> dict:
    """How many receptions ended in a loss or a failed pass, with a pass too late and without, and the
    gap between the two shares with its 95% interval over receptions."""
    late = np.array([any(r["arrival"] <= curve(np.radians(p["bearing"] - r["chest"])) for p in r["passes"]) for r in receptions])
    bad = np.array([r["did"] == "possession_loss" or r["found"] is False for r in receptions])
    gap = lambda i: bad[i][late[i]].mean() - bad[i][~late[i]].mean()
    low, high = np.percentile([gap(i) for i in rng.integers(0, len(bad), (4000, len(bad)))], (2.5, 97.5))
    return {"late": {"n": int(late.sum()), "lost": int(bad[late].sum())}, "rest": {"n": int((~late).sum()), "lost": int(bad[~late].sum())},
            "gap": [rnd(100 * v) for v in (gap(slice(None)), low, high)]}


def sheet(mid: int) -> dict:
    """The names, numbers and colours of a match."""
    db, src = duckdb.connect(), lambda t: f"read_parquet('{(T.BRONZE / t).as_posix()}/{mid}.parquet')"
    m = db.sql(f"select * from {src('match')}").df().iloc[0]
    p = db.sql(f"select id, short_name, number, team_id, player_role_acronym from {src('match_players')} order by team_id, number").df()
    team = lambda s: {"name": TEAMS.get(m[f"{s}_team_short_name"], m[f"{s}_team_short_name"]),
                      "shirt": m[f"{s}_team_kit_jersey_color"], "number": m[f"{s}_team_kit_number_color"]}
    return {"date": m.date_time[:10], "round": int(m.competition_round_round_number), "home": team("home"), "away": team("away"),
            "pitch": [float(m.pitch_length), float(m.pitch_width)],
            "players": {str(q.id): {"name": q.short_name, "number": int(q.number), "role": q.player_role_acronym,
                                    "side": "home" if q.team_id == m.home_team_id else "away"} for q in p.itertuples()}}


def cued(mid: int, model, curve) -> list[pd.DataFrame]:
    """The receptions of a match with the side each cue picks: as the page tells it, then at other angles
    and moments. The first also says how each one ended and which way he opened, by the model's guess."""
    m, e = T.load_match(mid), T.load_events(mid)
    d = S.receptions(m, curve)
    chest = R.guessed(m, model).set_index("event_id").chest.reindex(d.event_id).to_numpy()
    d["stood"] = np.where(np.isnan(chest), np.nan, np.where(T.wrap(chest - d.way) >= 0, 1, -1))
    bad = (e.end_type == "possession_loss") | ((e.end_type == "pass") & (e.pass_outcome == "unsuccessful"))
    d["lost"] = pd.Series(bad.to_numpy(), e.event_id).reindex(d.event_id).to_numpy(bool)
    return [d, S.receptions(m, curve, 30), S.receptions(m, curve, 80), S.receptions(m, curve, before=2), S.receptions(m, curve, before=10)]


def cue_check(got: list[list[pd.DataFrame]], rec: pd.DataFrame, rng) -> dict:
    told, *others = (pd.concat(v, ignore_index=True) for v in zip(*got))
    scores = {k: S.score(told, told[k], rng) for k in S.CUES}
    for k in S.CUES:
        scores[k]["elsewhere"] = [f(S.score(o, o[k], rng, 1)["right"] for o in others) for f in (min, max)]
    # the two matches with body pose: the side the players took themselves
    own = told.merge(rec[["mid", "event_id", "open_to_ball"]].dropna(), on=["mid", "event_id"])
    own["players"] = np.where(own.open_to_ball <= 0, 1, -1)
    # the others: team-mates one way, away from the opponent the other
    torn = told[~told.mid.isin(T.POSE_MATCHES) & (told.mates != told.nearest) & told.stood.notna()]
    ended = lambda o: {"n": len(o), "lost": int(o.lost.sum())}
    return {"matches": len(got), "receptions": len(told), "passes": int(told.passes.sum()),
            "best": int(told[["left", "right"]].min(axis=1).sum()), "worst": int(told[["left", "right"]].max(axis=1).sum()),
            "cues": scores, "players": S.score(own, own.players, rng, 1)["right"], "mates_there": S.score(own, own.mates, rng, 1)["right"],
            "away_is_backwards": round(float((told.nearest != told.goal).mean()), 3),
            "torn": {"to_mates": ended(torn[torn.stood == torn.mates]), "away": ended(torn[torn.stood == torn.nearest])}}


def main():
    rng = np.random.default_rng(SEED)
    matches = {mid: T.load_match(mid) for mid in T.POSE_MATCHES}
    rec = {mid: R.receptions(m) for mid, m in matches.items()}
    curve = R.turn_curve(pd.concat(rec.values(), ignore_index=True))
    data = {mid: samples(m, T.load_events(mid)) for mid, m in matches.items()}
    models = {mid: fit(*data[other]) for mid, other in zip(T.POSE_MATCHES, T.POSE_MATCHES[::-1])}
    rule = receiving(matches, rec, curve, models, rng)

    both = fit(np.concatenate([x for x, _ in data.values()]), pd.concat([d for _, d in data.values()], ignore_index=True))
    rest = sorted({int(p.stem) for p in (T.BRONZE / "dynamic_events").glob("*.parquet")} - set(T.POSE_MATCHES))
    far = pd.concat(Parallel(4)(delayed(elsewhere)(mid, both, curve) for mid in rest), ignore_index=True)
    rule["elsewhere"] = {"matches": len(rest), "receptions": far.groupby(["mid", "event_id"]).ngroups} | R.rule_check(far, rng)

    results = {"matches": len(matches), "receiving": rule, "scores": torso_scores(data, models, matches, rng)}
    receptions = [r for mid, m in matches.items() for r in listed(m, rec[mid], curve)]
    rule["lost"] = lost(receptions, curve, rng)
    rule["side"] = cue_check(Parallel(5)(delayed(cued)(mid, both, curve) for mid in [*T.POSE_MATCHES, *rest]),
                             pd.concat(rec.values(), ignore_index=True), rng)
    page = {"matches": {mid: sheet(mid) for mid in matches}, "results": results, "receptions": receptions}
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8", newline="\n")
    (HERE / "data/receptions.js").write_text("const DATA=" + json.dumps(page, separators=(",", ":"), ensure_ascii=False)
                                             + ";\n", encoding="utf-8", newline="\n")
    print(json.dumps(rule, indent=1), len(page["receptions"]), "receptions listed")


if __name__ == "__main__":
    main()
