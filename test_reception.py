import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import reception as R
import torso as T

HERE = Path(__file__).parent
CURVE = R.TurnCurve(60.0, (90.0, 150.0), (0.4, 1.0), (10, 10))


def test_no_turn_inside_the_cone_and_the_same_to_both_sides():
    off = np.radians([0, 59, -59, 75, 90, -90, 180])
    np.testing.assert_allclose(CURVE(off), [0, 0, 0, 0.2, 0.4, 0.4, 1.0])


def test_turning_to_190_degrees_is_turning_to_170_the_other_way():
    assert np.isclose(CURVE(np.radians(190)), CURVE(np.radians(170)))


def test_a_rival_already_running_at_him_arrives_first():
    still, coming, leaving = R.arrival([[5, 0]] * 3, [[0, 0], [-4, 0], [4, 0]])
    assert np.isclose(still, 0.7 + 5 / 5) and coming < still < leaving


def test_nearest_rival_skips_team_mates_and_missing_players():
    players = pd.DataFrame({"player_id": range(4), "team_id": [1, 1, 2, 2], "role": ["CF"] * 4, "name": list("abcd")})
    pos = np.tile(np.array([[0, 0], [1, 0], [6, 0], [np.nan, np.nan]], float), (5, 1, 1))
    m = T.Match(0, players, pos, np.ones((5, 4), bool), np.zeros((5, 2)), np.ones((5, 4)), np.ones((5, 4)))
    who, when = R.nearest_rival(m, 4, 0)
    assert who == 2 and np.isclose(when, 0.7 + 6 / 5)


def test_the_curve_reads_the_first_moment_the_chest_is_round():
    path = lambda start, turn: pd.Series([start, start, 40.0], [0.0, turn / 2, turn])
    rec = pd.DataFrame({"path": [path(100.0, 0.4)] * 20 + [path(20.0, 0.4)] * 20})
    rec["at_touch"], rec["at_release"] = [p.iat[0] for p in rec.path], [p.iat[-1] for p in rec.path]
    c = R.turn_curve(rec)
    assert c.cone == 40 and c.angle == (100.0,) and c.seconds == (0.4,) and c.n == (20,)


def test_standing_the_other_way_round_swaps_the_better_side():
    o = pd.DataFrame({"mid": 1, "event_id": ["a", "a"], "arrival": 0.6, "chest": 0.0, "bearing": np.radians([100, 170])})
    s = R.stance(o, pd.Series([0.0, 0.0]), CURVE, step=90)
    assert s["as_they_were"] == 1                       # 170 degrees away takes 1.0 s, 100 takes 0.5
    assert s["better"] == [1, 0, 0] and s["worse"] == [1, 1, 0]


def page():
    text = (HERE / "data/receptions.js").read_text(encoding="utf-8")
    return json.loads(re.search(r"const DATA=(.*);", text).group(1))


def test_the_list_is_what_the_rule_says():
    data = page()
    assert data["results"] == json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    c, close = data["results"]["receiving"]["curve"], data["results"]["receiving"]["close"]
    curve = R.TurnCurve(c["cone"], tuple(c["angle"]), tuple(c["seconds"]), tuple(c["n"]))
    late = [sum(r["arrival"] <= curve(np.radians(p["bearing"] - r["chest"])) for p in r["passes"]) for r in data["receptions"]]
    assert len(late) == close["receptions"] and sum(late) == close["late"] and sum(n > 0 for n in late) == close["receptions_late"]
    lost = data["results"]["receiving"]["lost"]
    ended = [r["did"] == "possession_loss" or r["found"] is False for r in data["receptions"]]
    assert lost["late"] == {"n": close["receptions_late"], "lost": sum(b for b, n in zip(ended, late) if n)}
    assert lost["rest"]["lost"] == sum(b for b, n in zip(ended, late) if not n)


def test_every_reception_has_its_clip_and_its_players():
    for r in page()["receptions"]:
        clip = json.loads(re.match(r'clip\("[^"]+",(.*)\);', (HERE / f"data/clips/{r['id']}.js").read_text(encoding="utf-8")).group(1))
        assert {r["player"], r["rival"], *(p["id"] for p in r["passes"])} <= set(clip["players"]), r["id"]
        assert clip["frames"] > clip["touch"] == 12
