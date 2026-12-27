"""Guess which way a player's torso faces from tracking dots alone.

Angles are radians on the pitch plane, 0 along +x, counter-clockwise. The model works in each
player's own frame, turned so that the ball is straight ahead, and sees only the past.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.special import i0e, i1e
from sklearn.ensemble import HistGradientBoostingRegressor

BRONZE = Path(os.environ.get(
    "BRONZE", Path(__file__).resolve().parents[1] / "tracklab/pipeline/data/bronze/football"))
POSE_MATCHES = (1925299, 1996435)
GOAL_X = 52.5
LAGS = (3, 6, 10, 15)  # tenths of a second before now
TWIST = np.radians(75)     # shoulders further round than this from the hips are a pose gone wrong
JOINT = {"lShoulder": 6, "rShoulder": 7, "lHip": 17, "rHip": 18}


def wrap(a):
    """Angle difference folded to (-pi, pi]."""
    return np.angle(np.exp(1j * np.asarray(a)))


def facing(left, right):
    """Direction a left-right body line faces: the line turned by +90 degrees."""
    d = np.asarray(right) - np.asarray(left)
    return np.arctan2(d[..., 0], -d[..., 1])


def torso_angle(l_sh, r_sh, l_hip, r_hip):
    """Torso direction: halfway between where the shoulders and the hips face."""
    return np.angle(np.exp(1j * facing(l_sh, r_sh)) + np.exp(1j * facing(l_hip, r_hip)))


@dataclass
class Match:
    """One match's 10 fps tracking as arrays indexed by frame and player."""

    id: int
    players: pd.DataFrame  # player_id, team_id, role, name; the row is the player's index
    pos: np.ndarray        # frames x players x 2, metres
    seen: np.ndarray       # frames x players, the camera detected him
    ball: np.ndarray       # frames x 2
    attack: np.ndarray     # frames x players, +1 if his team attacks towards +x
    has_ball: np.ndarray   # frames x players, 1 / 0 / -1 (unknown)
    height: np.ndarray = None  # frames, the ball above the grass


def load_match(match_id: int) -> Match:
    db = duckdb.connect()
    src = lambda t: f"read_parquet('{(BRONZE / t / f'{match_id}.parquet').as_posix()}')"
    players = db.sql(f"""select id player_id, team_id, player_role_acronym as role,
        short_name as name from {src('match_players')} order by id""").df()
    frames = db.sql(f"""select frame, period, ball_x, ball_y, ball_z, possession_group g,
        possession_player_id p from {src('tracking_frames')} order by frame""").df()
    obj = db.sql(f"select frame, player_id, x, y, is_detected from {src('tracking_objects')}").df()
    n = int(frames.frame.max()) + 1
    col = pd.Series(players.index, players.player_id)
    f, j = obj.frame.to_numpy(), col.reindex(obj.player_id).to_numpy(int)
    pos = np.full((n, len(players), 2), np.nan)
    seen = np.zeros((n, len(players)), bool)
    pos[f, j] = obj[["x", "y"]].to_numpy()
    seen[f, j] = obj.is_detected.to_numpy(bool)
    ball = np.full((n, 2), np.nan)
    ball[frames.frame] = frames[["ball_x", "ball_y"]].to_numpy(float)
    height = np.full(n, np.nan)
    height[frames.frame] = frames.ball_z.to_numpy(float)
    period = np.zeros(n, int)
    period[frames.frame] = frames.period.fillna(0).to_numpy(int)

    team = players.team_id.to_numpy()
    attack = np.zeros((n, len(players)))
    for p in range(1, period.max() + 1):
        for t in np.unique(team):
            keeper = (team == t) & (players.role == "GK").to_numpy()
            side = -np.sign(np.nanmean(pos[period == p][:, keeper, 0]))  # his goal is behind him
            attack[np.ix_(period == p, team == t)] = side
    # "home team" / "away team" -> team_id, read off the frames that also name the player
    named = frames.dropna(subset=["g", "p"])
    owner = (named.assign(t=players.set_index("player_id").team_id.reindex(named.p).to_numpy())
             .groupby("g").t.agg(lambda s: s.mode().iat[0]))
    owns = np.full(n, -1.0)
    owns[frames.frame] = frames.g.map(owner).fillna(-1).to_numpy(float)
    has_ball = np.where(owns[:, None] < 0, -1, owns[:, None] == team[None])
    return Match(match_id, players, pos, seen, ball, attack, has_ball, height)


def load_events(match_id: int) -> pd.DataFrame:
    """The match's player possessions, in order, with who passed the ball before each."""
    db = duckdb.connect()
    e = db.sql(f"""select * from read_parquet('{(BRONZE / 'dynamic_events').as_posix()}/{match_id}.parquet')
        where event_type = 'player_possession' order by index""").df()
    e["passer_id"] = e.player_id.shift()
    e["pass_frame"] = e.frame_end.shift()
    e["from_channel"], e["from_third"] = e.channel_end.shift(), e.third_end.shift()
    return e


def load_pose(match_id: int, where: str = "true") -> pd.DataFrame:
    """Torso angle and hips' place per pose frame (25 fps) of the players with a sound pose."""
    db = duckdb.connect()
    cols = ", ".join(f"joints[{3 * i + a + 1}] {n}_{'xy'[a]}" for n, i in JOINT.items() for a in (0, 1))
    p = db.sql(f"""select frame pose_frame, player_id, {cols}
        from read_parquet('{(BRONZE / 'bodypose_players').as_posix()}/{match_id}.parquet')
        where {where} order by player_id, frame""").df()
    pt = lambda n: p[[f"{n}_x", f"{n}_y"]].to_numpy(float)
    l_sh, r_sh, l_hip, r_hip = (pt(n) for n in JOINT)
    p["torso"] = torso_angle(l_sh, r_sh, l_hip, r_hip)
    p[["hip_x", "hip_y"]] = (l_hip + r_hip) / 2
    sound = np.abs(wrap(facing(l_sh, r_sh) - facing(l_hip, r_hip))) < TWIST
    return p.loc[sound, ["pose_frame", "player_id", "torso", "hip_x", "hip_y"]].dropna()


def features(m: Match, f: np.ndarray, j: np.ndarray, lags=LAGS) -> tuple[np.ndarray, np.ndarray]:
    """Features of player j at frame f, and the direction to the ball they are measured from."""
    me, ball = m.pos[f, j], m.ball[f]
    to_ball = np.arctan2(ball[:, 1] - me[:, 1], ball[:, 0] - me[:, 0])
    turn = np.exp(-1j * to_ball)
    local = lambda v: (lambda z: (z.real, z.imag))((v[..., 0] + 1j * v[..., 1]) * turn)
    team = m.players.team_id.to_numpy()
    att = m.attack[f, j]
    out = [np.hypot(*(ball - me).T)]
    for lag in lags:
        g = np.maximum(f - lag, 0)
        out += [*local(me - m.pos[g, j]), *local(m.ball[g] - me)]
    step = me - m.pos[np.maximum(f - lags[0], 0), j]
    run = np.arctan2(step[:, 1], step[:, 0]) - to_ball
    out += [np.hypot(*step.T) / (lags[0] / 10), np.cos(run), np.sin(run)]
    goal = np.c_[att * GOAL_X - me[:, 0], -me[:, 1]]
    ang = np.arctan2(goal[:, 1], goal[:, 0]) - to_ball
    out += [np.cos(ang), np.sin(ang), np.hypot(*goal.T), me[:, 0] * att, me[:, 1] * att]
    rel = m.pos[f] - me[:, None]
    dist = np.hypot(rel[..., 0], rel[..., 1])
    for same in (False, True):
        ok = (team[None] == team[j][:, None]) == same
        d = np.where(ok & (np.arange(len(team))[None] != j[:, None]), dist, np.nan)
        d = np.where(np.isnan(d), np.inf, d)
        order = np.argsort(d, 1)[:, :2]
        for c in range(2):
            pick = order[:, c]
            out += [*local(rel[np.arange(len(f)), pick]), d[np.arange(len(f)), pick]]
        w = np.isfinite(d)
        out += [*local(np.where(w[..., None], np.nan_to_num(rel), 0).sum(1) / np.maximum(w.sum(1), 1)[:, None])]
    out += [m.has_ball[f, j], (m.players.role.to_numpy()[j] == "GK").astype(float)]
    x = np.column_stack(out)
    return np.where(np.isfinite(x), x, np.nan), to_ball


class TorsoModel:
    """Two regressions, for the cosine and the sine of the angle from the ball.

    The length R of the predicted (cos, sin) says how sure the model is: near 1 when players in
    that situation all face the same way, near 0 when they face anywhere.
    """

    def __init__(self, **kw):
        kw = {"max_iter": 300, "learning_rate": 0.07, "min_samples_leaf": 60,
              "l2_regularization": 1.0, "random_state": 0} | kw
        self.parts = [HistGradientBoostingRegressor(**kw) for _ in range(2)]

    def fit(self, x, to_ball, torso, weight=None):
        rel = torso - to_ball
        for part, y in zip(self.parts, (np.cos(rel), np.sin(rel))):
            part.fit(x, y, sample_weight=weight)
        return self

    def predict(self, x, to_ball):
        z = self.parts[0].predict(x) + 1j * self.parts[1].predict(x)
        return wrap(np.angle(z) + to_ball), np.clip(np.abs(z), 0.01, 0.995)


# where things sit in the columns of `features`
SPEED = 1 + 4 * len(LAGS)
HEADINGS = slice(SPEED + 1, SPEED + 5)  # cosine and sine of the run, then of the goal


def without_movement(x):
    """The same features minus everything that needs the past: a still photo of the dots."""
    return np.delete(x, slice(1, SPEED + 3), axis=1)


class Blend:
    """The fair simple rival: a weighted mix of facing the run, the ball and the goal, per speed band."""

    def _design(self, x):
        band = np.digitize(x[:, SPEED], [1, 2, 4])
        z = np.nan_to_num(np.c_[np.ones(len(x)), x[:, HEADINGS]])
        return np.hstack([z * (band == b)[:, None] for b in range(4)])

    def fit(self, x, to_ball, torso):
        rel = torso - to_ball
        self.w = np.linalg.lstsq(self._design(x), np.c_[np.cos(rel), np.sin(rel)], rcond=None)[0]
        return self

    def predict(self, x, to_ball):
        c, s = (self._design(x) @ self.w).T
        return wrap(np.arctan2(s, c) + to_ball)


def fan(r, share=0.8):
    """Half-width (radians) of the fan that should hold `share` of the torsos, a von Mises of mean length r."""
    r = np.asarray(r, float)
    grid_k = np.concatenate([[0], np.geomspace(0.02, 400, 300)])
    length = i1e(grid_k) / i0e(grid_k)
    t = np.linspace(0, np.pi, 721)
    pdf = np.exp(grid_k[:, None] * (np.cos(t)[None] - 1))
    step = np.diff(t) * (pdf[:, 1:] + pdf[:, :-1]) / 2
    cdf = np.concatenate([np.zeros((len(grid_k), 1)), np.cumsum(step, 1)], 1)
    cdf /= cdf[:, -1:]
    half = np.array([np.interp(share, c, t) for c in cdf])
    return np.interp(r, length, half)
