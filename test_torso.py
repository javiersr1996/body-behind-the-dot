import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import torso as T

HERE = Path(__file__).parent


def body(angle, at=(3.0, -2.0)):
    """Shoulders and hips of someone at `at` facing `angle`: his left is 90 degrees to the left."""
    left = np.array([np.cos(angle + np.pi / 2), np.sin(angle + np.pi / 2)])
    at = np.array(at)
    return at + 0.2 * left, at - 0.2 * left, at + 0.12 * left, at - 0.12 * left


def test_torso_faces_where_the_body_faces():
    for a in np.radians([0, 45, 90, 179, -179, -90]):
        assert abs(T.wrap(T.torso_angle(*body(a)) - a)) < 1e-9


def test_differences_fold_over_the_half_turn():
    assert np.isclose(np.degrees(T.wrap(np.radians(179) - np.radians(-179))), -2)


def match(frames=60, seed=0):
    rng = np.random.default_rng(seed)
    players = pd.DataFrame({"player_id": range(6), "team_id": [1, 1, 1, 2, 2, 2],
                            "role": ["GK", "CF", "CB"] * 2, "name": list("abcdef")})
    pos = np.cumsum(rng.normal(0, 0.3, (frames, 6, 2)), 0) + rng.uniform(-30, 30, (6, 2))
    attack = np.tile([1, 1, 1, -1, -1, -1], (frames, 1)).astype(float)
    return T.Match(0, players, pos, np.ones((frames, 6), bool),
                   np.cumsum(rng.normal(0, 1, (frames, 2)), 0), attack, np.ones((frames, 6)))


def test_the_model_never_sees_the_future():
    a, b = match(), match()
    b.pos[31:] += 50
    b.ball[31:] -= 50
    f, j = np.full(6, 30), np.arange(6)
    np.testing.assert_array_equal(T.features(a, f, j)[0], T.features(b, f, j)[0])
    assert not np.array_equal(T.features(a, f + 1, j)[0], T.features(b, f + 1, j)[0])


def test_turning_the_whole_pitch_changes_nothing():
    a, b = match(), match()
    b.pos, b.ball, b.attack = -b.pos, -b.ball, -b.attack  # the same scene seen from the other end
    f, j = np.full(6, 30), np.arange(6)
    np.testing.assert_allclose(T.features(a, f, j)[0], T.features(b, f, j)[0], atol=1e-9)


def test_without_movement_forgets_the_past():
    a, b = match(), match()
    b.pos[:30] += 5
    b.ball[:30] -= 5
    f, j = np.full(6, 30), np.arange(6)
    still = lambda m: T.without_movement(T.features(m, f, j)[0])
    np.testing.assert_array_equal(still(a), still(b))


def test_fan_holds_the_share_it_promises():
    rng = np.random.default_rng(0)
    for kappa in (0.5, 3, 20):
        draws = rng.vonmises(0, kappa, 40_000)
        half = T.fan(np.cos(draws).mean(), 0.8)
        assert abs((np.abs(draws) <= half).mean() - 0.8) < 0.01


def test_readme_numbers_come_from_results():
    r = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    s, readme = r["scores"], (HERE / "README.md").read_text(encoding="utf-8")
    rows = {"Receiving a pass": "receiving", "All moments": "all"}
    for label, key in rows.items():
        cells = re.search(rf"^\|{label}\|(.+)\|$", readme, re.M).group(1).split("|")
        assert cells == [f"{s[key][k]['median']}°" for k in ("model", "mix", "still", "run", "ball")]
    v, rule = r["receiving"], r["receiving"]["rule"]
    st, far = v["stance"], v["elsewhere"]
    assert st["angle"][9] == 54
    late, fine, behind = rule["late"], rule["in_time"], rule["behind_in_time"]
    for text in (f"{late['played']} of {late['n']}", f"{fine['played']} of {fine['n']:,}",
                 f"{behind['played']} of {behind['n']}", f"{v['curve']['seconds'][0]:.2f} s",
                 f"{v['curve']['seconds'][-1]:.2f} s", f"{v['close']['receptions']} receptions",
                 f"{v['close']['receptions_late']} receptions", f"{st['as_they_were']} of {st['options']}", f"been {st['better'][0]}.",
                 f"{st['better'][9]} on each man's better side, {st['worse'][9]} on the other", f"{v['guessed']['right']} of {v['guessed']['flagged']}",
                 f"{far['matches']} other matches", f"{far['late']['played']} of {far['late']['n']}",
                 f"{far['in_time']['played']:,} of {far['in_time']['n']:,}", f"{v['lost']['late']['lost']} of {v['lost']['late']['n']} receptions", f"{v['lost']['rest']['lost']} of {v['lost']['rest']['n']} without one",
                 f"{v['receptions']:,} receptions", f"{v['open_to_ball']['p50']:.0f}°"):
        assert text in readme, text
