"""Four seconds of every player's joints and the ball around each listed reception, into data/clips.

A player the cameras did not resolve borrows the movement of one who ran the same way, turned to
where torso.py's model guesses his chest: the clip marks those frames.
"""

from __future__ import annotations

import base64
import gzip
import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

import make_data as D
import reception as R
import rig
import torso as T

HERE = Path(__file__).parent
SPAN = np.arange(-36, 61)      # body pose frames (25 fps) around the first touch
STEP = 3                       # one in three is stored; the page draws a smooth path through them
GAP = 10                       # holes up to this many frames are bridged
UNIT = 0.005                   # joints travel as int16 multiples of 5 mm, places in cm
J = {n: i for i, n in enumerate(rig.USED)}
KEEP = [rig.JOINTS.index(n) for n in rig.USED]


def load(mid: int, touch: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Joints (window, player, frame, joint, xyz) around each first touch; NaN where not resolved."""
    at = np.round(touch * 2.5).astype(int)
    windows = pd.DataFrame({"w": range(len(at)), "lo": at + SPAN[0], "hi": at + SPAN[-1]})  # noqa: F841, read by duckdb
    db = duckdb.connect()
    d = db.sql(f"""select w, frame - lo as k, player_id, joints from windows join
        read_parquet('{(T.BRONZE / 'bodypose_players').as_posix()}/{mid}.parquet') on frame between lo and hi""").df()
    col = pd.Series(range(len(ids)), ids)
    out = np.full((len(at), len(ids), len(SPAN), len(KEEP), 3), np.nan)
    out[d.w, col[d.player_id], d.k] = np.array(d.joints.tolist(), float).reshape(-1, len(rig.JOINTS), 3)[:, KEEP]
    return out


def steady(j: np.ndarray, place: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One player's joints with short holes bridged and jitter taken out, his lowest foot brought to
    the ground, and which frames he has: a pose AWAY from where he is tracked is someone else's."""
    ok = rig.whole(j) & (np.nan_to_num(np.linalg.norm(j[:, J["midHip"], :2] - place, axis=1), nan=99) < R.AWAY)
    if ok.sum() < 5:
        return j, np.zeros(len(j), bool)
    have, k = np.flatnonzero(ok), np.arange(len(j))
    before, after = np.maximum.accumulate(np.where(ok, k, -99)), np.minimum.accumulate(np.where(ok, k, 999)[::-1])[::-1]
    full = np.stack([np.interp(k, have, v) for v in j[have].reshape(len(have), -1).T], 1)
    full = gaussian_filter1d(full, 1.2, axis=0, mode="nearest").reshape(j.shape)
    low = full[:, rig.FEET, 2].min(1)
    ground = np.array([low[max(i - 8, 0):i + 9].min() for i in k])
    full[..., 2] -= gaussian_filter1d(ground, 4, mode="nearest")[:, None]
    return full, ok | (after - before <= GAP)


def chest_of(j):
    return T.torso_angle(*(j[..., J[n], :2] for n in ("lShoulder", "rShoulder", "lHip", "rHip")))


def turned(v, a):
    """Vectors (..., n, 2 or 3) turned by angles a (...) about the vertical."""
    c, s = np.cos(a)[..., None], np.sin(a)[..., None]
    out = v.copy()
    out[..., 0], out[..., 1] = c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]
    return out


def gait(place, chest) -> np.ndarray:
    """What a body has to match to lend its movement: speed ahead and across his chest, and his turning."""
    v = gaussian_filter1d(np.gradient(place, 1 / 25, axis=-2), 3, axis=-2)
    v = turned(v[..., None, :], -chest)[..., 0, :]
    spin = np.gradient(np.unwrap(chest, axis=-1), 1 / 25, axis=-1)
    return np.concatenate([v, 0.5 * gaussian_filter1d(spin, 3, axis=-1)[..., None]], -1)[..., ::6, :].reshape(*chest.shape[:-1], -1)


def tracked(m: T.Match, touch: int, players: np.ndarray, model) -> tuple[np.ndarray, np.ndarray]:
    """Place and guessed chest of `players` over the clip, from the tracking alone."""
    f = np.arange(touch - 16, touch + 26)
    at = (touch * 2.5 + SPAN) / 2.5
    x, to_ball = T.features(m, np.tile(f, len(players)), np.repeat(players, len(f)))
    chest = np.full(len(x), np.nan)
    ok = np.isfinite(to_ball)
    chest[ok] = model.predict(x[ok], to_ball[ok])[0]
    line = lambda v: np.interp(at, f[np.isfinite(v)], v[np.isfinite(v)]) if np.isfinite(v).any() else np.zeros(len(at))
    place = np.stack([[line(m.pos[f, p, c]) for c in (0, 1)] for p in players]).transpose(0, 2, 1)
    chest = np.stack([np.arctan2(line(np.sin(c)), line(np.cos(c))) for c in chest.reshape(len(players), -1)])
    z = gaussian_filter1d(np.exp(1j * chest).real, 5, axis=1) + 1j * gaussian_filter1d(np.exp(1j * chest).imag, 5, axis=1)
    return gaussian_filter1d(place, 4, axis=1), np.angle(z)


def packed(a: np.ndarray) -> str:
    """An int16 array whose first axis is time: change from frame to frame, bytes in planes, gzip, base64."""
    d = a.reshape(len(a), -1).astype(np.int16)
    d[1:] -= d[:-1].copy()
    planes = np.ascontiguousarray(d.T).view(np.uint8).reshape(-1, 2).T
    return base64.b64encode(gzip.compress(planes.tobytes(), 9, mtime=0)).decode()


def main():
    text = (HERE / "data/receptions.js").read_text(encoding="utf-8")
    page = json.loads(re.search(r"const DATA=(.*);", text).group(1))
    matches = {mid: T.load_match(mid) for mid in T.POSE_MATCHES}
    data = [D.samples(m, T.load_events(mid)) for mid, m in matches.items()]
    model = D.fit(np.concatenate([x for x, _ in data]), pd.concat([d for _, d in data], ignore_index=True))

    clips = []  # one per reception and player
    for mid, m in matches.items():
        ids = m.players.player_id.to_numpy()
        rows = [r for r in page["receptions"] if r["match"] == mid]
        joints = load(mid, np.array([r["touch"] for r in rows]), ids)
        for r, all_j in zip(rows, joints):
            on = np.flatnonzero(np.isfinite(m.pos[r["touch"], :, 0]))
            place, chest = tracked(m, r["touch"], on, model)
            for n, p in enumerate(on):
                j, ok = steady(all_j[p], place[n])
                clips.append({"id": r["id"], "player": int(ids[p]), "j": j, "ok": ok, "place": place[n], "chest": chest[n]})

    whole = [c for c in clips if c["ok"].all()]
    lent_j = np.stack([c["j"] for c in whole])
    lent_at, lent_chest = lent_j[:, :, J["midHip"], :2], chest_of(lent_j)
    lent_gait = gait(lent_at, lent_chest)
    lent = lent_j.copy()
    lent[..., :2] -= lent_at[:, :, None]
    lent = turned(lent, -lent_chest)

    need = [c for c in clips if not c["ok"].all()]
    k = np.arange(len(SPAN))
    for c in need:
        if c["ok"].any():  # lean the guess on the nearest frames he does have
            have = np.flatnonzero(c["ok"])
            near = have[np.abs(k[:, None] - have).argmin(1)]
            fade = np.exp(-np.abs(k - near) / 20)
            c["chest"] = c["chest"] + T.wrap(chest_of(c["j"][near]) - c["chest"][near]) * fade
            c["place"] = c["place"] + (c["j"][near, J["midHip"], :2] - c["place"][near]) * fade[:, None]
    pick = cdist(gait(np.stack([c["place"] for c in need]), np.stack([c["chest"] for c in need])), lent_gait).argmin(1)
    for c, q in zip(need, pick):
        body = turned(lent[q], c["chest"])
        body[..., :2] += c["place"][:, None]
        far = np.array([np.abs(k[~c["ok"]] - i).min() for i in k])  # frames to the nearest one he lacks
        w = np.clip(far / 6, 0, 1)[:, None, None]
        c["j"] = np.where(w > 0, w * np.where(w > 0, c["j"], 0) + (1 - w) * body, body)

    out = HERE / "data/clips"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.js"):
        old.unlink()
    by, size = {}, 0
    for c in clips:
        by.setdefault(c["id"], []).append(c)
    for r in page["receptions"]:
        m, c = matches[r["match"]], by[r["id"]]
        last = int(np.clip((r["end"] - r["touch"]) * 2.5 + 15, 24, SPAN[-1]))
        take = np.flatnonzero((SPAN % STEP == 0) & (SPAN <= last + STEP))
        j = np.stack([x["j"][take] for x in c], 1)
        root = j[:, :, J["midHip"], :2]
        rel = j.copy()
        rel[..., :2] -= root[:, :, None]
        f = np.arange(r["touch"] - 16, r["touch"] + 27)
        ball = np.c_[m.ball[f], m.height[f]]
        ball = np.stack([np.interp((r["touch"] * 2.5 + SPAN[take]) / 2.5, f[np.isfinite(v)], v[np.isfinite(v)]) for v in ball.T], 1)
        ball[:, 2] = np.maximum(ball[:, 2], 0.11)
        clip = {"frames": len(take), "touch": int(np.flatnonzero(SPAN[take] == 0)[0]), "fps": 25 / STEP, "unit": UNIT,
                "players": [x["player"] for x in c],
                "at": packed(np.rint(root * 100)), "joints": packed(np.rint(rel / UNIT)), "ball": packed(np.rint(ball * 100)),
                "measured": packed(np.stack([x["ok"][take] for x in c], 1))}
        text = f'clip("{r["id"]}",{json.dumps(clip, separators=(",", ":"))});\n'
        (out / f"{r['id']}.js").write_text(text, encoding="utf-8", newline="\n")
        size += len(text)
    share = np.mean([c["ok"].mean() for c in clips])
    print(f"{len(by)} clips, {size / 1e6:.1f} MB; {share:.1%} of player-frames measured, {len(whole)} whole movements to lend")


if __name__ == "__main__":
    main()
