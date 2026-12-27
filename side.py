"""Which side to open up to: cues a player can read before the ball comes, judged by the passes each side leaves.

He stands at the median receiver's angle to the ball, on one side of its line or the other. The better side
is the one with fewer passes too late. A cue only sees where everybody was BEFORE the first touch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import reception as R
import torso as T

ANGLE = 54        # degrees from square to the ball: the median receiver
BEFORE = 5        # tracking frames (10 fps) before the first touch
REACH = 25        # metres within which team-mates count
CUES = ["mates", "inside", "goal", "nearest", "three"]


def side_of(way: float, direction) -> int:
    """+1 if `direction` lies to the left of the line `way` points along, -1 to the right."""
    return 1 if np.cos(way) * direction[1] - np.sin(way) * direction[0] >= 0 else -1


def cues(m: T.Match, f: int, j: int, way: float) -> dict[str, int]:
    """The side each cue sends player j to, as everybody stood at frame f; `way` points from him to the ball."""
    team, at = m.players.team_id.to_numpy(), m.pos[f] - m.pos[f, j]
    far, up = np.hypot(*at.T), m.attack[f, j]
    ours = np.flatnonzero((team == team[j]) & (far < REACH) & (far > 0))
    theirs = np.flatnonzero((team != team[j]) & np.isfinite(far))
    theirs = theirs[np.argsort(far[theirs])]
    point = {"mates": at[ours].mean(0) if len(ours) else (up, 0), "inside": (0, -m.pos[f, j, 1]),
             "goal": (up * 52.5 - m.pos[f, j, 0], -m.pos[f, j, 1]), "nearest": -at[theirs[0]], "three": -at[theirs[:3]].mean(0)}
    return {k: side_of(way, v) for k, v in point.items()}


def receptions(m: T.Match, curve: R.TurnCurve, angle=ANGLE, before=BEFORE) -> pd.DataFrame:
    """One row per reception with the opponent close: the passes (and their threat) that come too late with
    the chest `angle` degrees to the left and to the right of the ball, and the side each cue picks."""
    e = T.load_events(m.id)
    e = e[(e.start_type == "pass_reception") & (e.frame_start > max(T.LAGS)) & e.player_id.isin(m.players.player_id)]
    r = pd.DataFrame({"mid": m.id, "event_id": e.event_id, "frame": e.frame_start.astype(int), "player_id": e.player_id})
    r["j"] = pd.Series(m.players.index, m.players.player_id)[r.player_id].to_numpy()
    r["chest"] = [R.ball_way(m, f) for f in r.frame]              # square to the ball
    r = r[r.chest.notna() & np.isfinite(m.pos[r.frame, r.j, 0]) & np.isfinite(m.pos[r.frame - before, r.j, 0])]
    o = R.close(R.options(m, r, curve), curve)
    for name, turn in (("left", angle), ("right", -angle)):
        o[name] = o.arrival <= curve(o.bearing - o.chest - np.radians(turn))
        o[name + "_threat"] = o[name] * o.xthreat.fillna(0)
    d = o.groupby("event_id").agg(mid=("mid", "first"), frame=("frame", "first"), j=("j", "first"), way=("chest", "first"), passes=("left", "size"),
                                  **{k: (k, "sum") for k in ("left", "right", "left_threat", "right_threat")}).reset_index()
    return d.join(pd.DataFrame([cues(m, f - before, j, w) for f, j, w in zip(d.frame, d.j, d.way)]))


def score(d: pd.DataFrame, pick: pd.Series, rng, draws=1000) -> dict:
    """How often `pick` is the better side where the side matters, with its 95% interval over matches, and
    how many passes come too late that way."""
    late = np.where(pick == 1, d.left, d.right)
    matters = (d.left != d.right).to_numpy()
    right = pd.Series(late == d[["left", "right"]].min(axis=1))[matters].groupby(d.mid[matters].to_numpy()).agg(["sum", "size"]).to_numpy()
    again = right[rng.integers(0, len(right), (draws, len(right)))].sum(1)
    return {"n": int(matters.sum()), "right": round(float(right[:, 0].sum() / right[:, 1].sum()), 4), "late": int(late.sum()),
            "ci95": [round(float(v), 3) for v in np.percentile(again[:, 0] / again[:, 1], (2.5, 97.5))]}
