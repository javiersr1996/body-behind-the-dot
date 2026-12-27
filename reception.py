"""Which passes does a receiver's body leave open?

At his first touch every passing option sits at some angle from his chest. Two times decide whether
it is on: how long players take to bring the chest round to a pass at that angle, measured on the
receptions of the matches with body pose, and how long the nearest opponent needs to reach him.
Angles are radians on the pitch plane, as in torso.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

import torso as T

POSE_PER_FRAME = 2.5                    # body pose at 25 fps, tracking at 10
REACTION, SPEED = 0.7, 5.0              # seconds and m/s, the defaults of LaurieOnTracking's pitch control
EDGES = (90, 110, 130, 150, 180)        # degrees; the first bin starts where the cone ends
CONE_SHARE = 0.9
AWAY = 1.5                               # metres; a pose further than this from the tracked player is not his
SIGHT, LOOK_BACK = 60, 2.0               # half the binocular field in degrees (Henson 1993, as Bekkers 2026); seconds


@dataclass(frozen=True)
class TurnCurve:
    """Seconds from the first touch until the chest is round to a pass at a given angle from it.

    Nothing inside `cone`: that far from the pass, players release it without turning further.
    """

    cone: float            # degrees
    angle: tuple           # degrees, the knots
    seconds: tuple
    n: tuple

    def __call__(self, off) -> np.ndarray:
        """`off` in radians, either side."""
        return np.interp(np.abs(np.degrees(T.wrap(off))), (self.cone, *self.angle), (0, *self.seconds))


def bearing(to, at):
    d = np.asarray(to, float) - np.asarray(at, float)
    return np.arctan2(d[..., 1], d[..., 0])


def arrival(rel, vel):
    """Seconds until an opponent at `rel` (metres from the receiver) moving at `vel` gets to him: he
    keeps going for the reaction time, then runs straight at SPEED."""
    ahead = np.asarray(rel, float) + REACTION * np.asarray(vel, float)
    return REACTION + np.hypot(ahead[..., 0], ahead[..., 1]) / SPEED


def nearest_rival(m: T.Match, f: int, j: int) -> tuple[int, float]:
    """Index of the opponent who can reach player j first at frame f, and his time."""
    team = m.players.team_id.to_numpy()
    t = arrival(m.pos[f] - m.pos[f, j], (m.pos[f] - m.pos[max(f - 3, 0)]) / 0.3)
    t = np.where((team != team[j]) & np.isfinite(t), t, np.inf)
    return int(np.argmin(t)), float(t.min())


def ball_way(m: T.Match, f: int) -> float:
    """Where the ball came from in the half second before frame f; NaN if it moved under 2 metres."""
    came = m.ball[max(f - 5, 0)] - m.ball[f]
    return float(np.arctan2(came[1], came[0])) if np.hypot(*came) > 2 else np.nan


def guessed(m: T.Match, model: T.TorsoModel) -> pd.DataFrame:
    """The receptions of a match without body pose, with the model's guess of the chest."""
    e = T.load_events(m.id)
    e = e[(e.start_type == "pass_reception") & (e.frame_start > max(T.LAGS)) & e.player_id.isin(m.players.player_id)]
    d = pd.DataFrame({"mid": m.id, "event_id": e.event_id, "frame": e.frame_start.astype(int), "player_id": e.player_id})
    d["j"] = pd.Series(m.players.index, m.players.player_id)[d.player_id].to_numpy()
    x, to_ball = T.features(m, d.frame.to_numpy(), d.j.to_numpy())
    ok = np.isfinite(to_ball)
    return d[ok].assign(chest=model.predict(x[ok], to_ball[ok])[0]).reset_index(drop=True)


def receptions(m: T.Match) -> pd.DataFrame:
    """Every reception of the match with the receiver's chest: the angle he was open to the ball, and
    for those that ended in a pass, its angle from the chest at both ends and the time to turn to it."""
    e = T.load_events(m.id)
    pose = {p: g.set_index("pose_frame") for p, g in T.load_pose(m.id).groupby("player_id")}
    col = pd.Series(m.players.index, m.players.player_id)
    rows = []
    for r in e[e.start_type == "pass_reception"].itertuples():
        a, b, j = int(r.frame_start), int(r.frame_end), int(col[r.player_id])
        first = int(round(a * POSE_PER_FRAME))
        if r.player_id not in pose or first not in pose[r.player_id].index:
            continue
        own = pose[r.player_id].torso
        if not np.hypot(*(pose[r.player_id].loc[first, ["hip_x", "hip_y"]] - m.pos[a, j])) < AWAY:
            continue
        row = {"mid": m.id, "event_id": r.event_id, "frame": a, "j": j, "chest": own[first]}
        row["open_to_ball"] = float(T.wrap(ball_way(m, a) - own[first]))
        went = m.ball[min(b + 5, len(m.ball) - 1)] - m.ball[b]
        last = int(round(b * POSE_PER_FRAME))
        if r.end_type == "pass" and np.hypot(*went) > 2 and last in own.index:
            way = np.arctan2(went[1], went[0])
            held = own.loc[first:last]  # the chest from touch to release
            row["path"] = pd.Series(np.degrees(np.abs(T.wrap(way - held.to_numpy()))), (held.index - first) / 25)
            row["at_touch"], row["at_release"] = row["path"].iat[0], row["path"].iat[-1]
        rows.append(row)
    d = pd.DataFrame(rows)
    d["player_id"] = m.players.player_id.to_numpy()[d.j]
    return d


def turn_curve(rec: pd.DataFrame) -> TurnCurve:
    """The curve measured on `rec`: the cone is where 90% of passes leave from; past it, the median
    time until the chest first came inside it, by angle at the touch."""
    p = rec.dropna(subset=["path"])
    cone = float(p.at_release.quantile(CONE_SHARE))
    first = lambda path: (path <= cone).idxmax() if (path <= cone).any() else np.nan
    p = p[p.at_touch > cone]
    p = p.assign(turn=p.path.map(first)).dropna(subset=["turn"])
    g = p.groupby(pd.cut(p.at_touch, (cone, *EDGES)), observed=True)
    return TurnCurve(cone, tuple(g.at_touch.median()), tuple(np.maximum.accumulate(g.turn.median())), tuple(g.size()))


def options(m: T.Match, rec: pd.DataFrame, curve: TurnCurve) -> pd.DataFrame:
    """The passing options open at each first touch, with both times. `spare` is what is left of one
    after the other: at or under zero the opponent is there before the chest is."""
    db = duckdb.connect()
    o = db.sql(f"""select associated_player_possession_event_id event_id, player_id option_id, player_name as name,
        xthreat, xpass_completion xpass, targeted, furthest_line_break line
        from read_parquet('{(T.BRONZE / 'dynamic_events').as_posix()}/{m.id}.parquet')
        where event_type = 'passing_option' and passing_option_at_player_possession_start""").df()
    o = o.drop_duplicates(["event_id", "option_id"])
    o = o[o.option_id.isin(m.players.player_id)]
    col = pd.Series(m.players.index, m.players.player_id)
    d = rec[["mid", "event_id", "frame", "j", "player_id", "chest"]].merge(o, on="event_id")
    k = col[d.option_id].to_numpy()
    d["bearing"] = bearing(m.pos[d.frame, k], m.pos[d.frame, d.j])
    d["off"] = T.wrap(d.bearing - d.chest)
    d["turn"] = curve(d.off)
    rival = {r.event_id: nearest_rival(m, r.frame, r.j) for r in rec.itertuples()}
    d["rival"], d["arrival"] = zip(*d.event_id.map(rival))
    d["spare"] = d.arrival - d.turn
    return d.dropna(subset=["bearing"])


def close(o: pd.DataFrame, curve: TurnCurve) -> pd.DataFrame:
    """The options of receptions where the body can decide: the opponent is there before a full turn."""
    return o[o.arrival < curve.seconds[-1]]


def stance(o: pd.DataFrame, open_to_ball: pd.Series, curve: TurnCurve, step=6) -> dict:
    """How many options `o` would be too late had every receiver stood at each angle from the ball, on
    the side that leaves him more passes and on the other. `open_to_ball` goes with the rows of `o`."""
    o = o[open_to_ball.notna().to_numpy()]
    ball = o.chest.to_numpy() + open_to_ball.dropna().to_numpy()
    late = lambda chest: (o.arrival - curve(o.bearing - chest) <= 0).groupby([o.mid, o.event_id]).sum()
    sides = [(late(ball + a), late(ball - a)) for a in np.radians(range(0, 181, step))]
    return {"options": len(o), "as_they_were": int(late(o.chest).sum()), "angle": list(range(0, 181, step)),
            "better": [int(np.minimum(l, r).sum()) for l, r in sides], "worse": [int(np.maximum(l, r).sum()) for l, r in sides]}


def heads(match_id: int) -> dict:
    """Where every player's head points, by pose frame, from his nose and ears."""
    xy = lambda i: f"[joints[{3 * i + 1}], joints[{3 * i + 2}]]"
    h = duckdb.connect().sql(f"""select player_id, frame, {xy(0)} nose, {xy(4)} l_ear, {xy(5)} r_ear
        from read_parquet('{(T.BRONZE / 'bodypose_players').as_posix()}/{match_id}.parquet') order by frame""").df()
    nose, l_ear, r_ear = (np.array(h[c].tolist(), float) for c in ("nose", "l_ear", "r_ear"))
    h["head"] = bearing(nose, (l_ear + r_ear) / 2)
    return {p: g.set_index("frame")["head"].dropna() for p, g in h.groupby("player_id")}


def last_look(m: T.Match, r, o: pd.DataFrame, head: dict) -> list[float | None]:
    """For each option of reception `r`, how long before the first touch the receiver's head last had
    him in front: 0 at the touch itself, None if never in the LOOK_BACK seconds before it."""
    touch = int(round(r.frame * POSE_PER_FRAME))
    h = head[r.player_id].loc[touch - int(LOOK_BACK * 25):touch]
    f = np.rint(h.index / POSE_PER_FRAME).astype(int)
    out = []
    for k in pd.Series(m.players.index, m.players.player_id)[o.option_id]:
        seen = np.abs(np.degrees(T.wrap(bearing(m.pos[f, k], m.pos[f, r.j]) - h.to_numpy()))) <= SIGHT
        out.append(round(float(touch - h.index[seen].max()) / 25, 2) if seen.any() else None)
    return out


def rule_check(o: pd.DataFrame, rng, draws=1000) -> dict:
    """How often options were played, by whether the rival or the chest gets there first."""
    late = o.spare <= 0
    groups = [g for _, g in o.assign(late=late).groupby(["mid", "event_id"])[["targeted", "late"]]]
    n = np.array([[g.late.sum(), (g.targeted & g.late).sum(), (~g.late).sum(), (g.targeted & ~g.late).sum()]
                  for g in groups], float)
    boot = np.array([n[rng.integers(0, len(n), len(n))].sum(0) for _ in range(draws)])
    side = lambda rows, a: {"n": int(rows.sum()), "played": int(o.targeted[rows].sum()),
                            "share": round(float(o.targeted[rows].mean()), 3),
                            "ci95": np.quantile(boot[:, a + 1] / boot[:, a], [0.025, 0.975]).round(3).tolist()}
    return {"late": side(late, 0), "in_time": side(~late, 2)}
