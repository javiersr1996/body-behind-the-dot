import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import side as S
import torso as T

HERE = Path(__file__).parent


def pitch(places, teams, attack=1):
    """A match of one frame: player 0 receives."""
    pos = np.array([places], float)
    players = pd.DataFrame({"player_id": range(len(teams)), "team_id": teams})
    return T.Match(1, players, pos, np.ones(pos.shape[:2], bool), np.zeros((1, 2)), np.full(pos.shape[:2], attack), np.ones(pos.shape[:2]))


def test_left_and_right_of_the_way_to_the_ball():
    assert S.side_of(0, (1, 2)) == 1 and S.side_of(0, (1, -2)) == -1
    assert S.side_of(np.pi, (1, 2)) == -1


def test_each_cue_points_where_it_says():
    # the ball comes from behind; team-mates to his left, the opponent on his left too, the centre to his right
    m = pitch([(0, 10), (5, 18), (-5, 20), (1, 13), (30, 8), (30, 9)], [1, 1, 1, 2, 2, 2])
    c = S.cues(m, 0, 0, np.pi)
    assert c["mates"] == S.side_of(np.pi, (0, 1)) and c["inside"] == -c["mates"] and c["nearest"] == -c["mates"]


def test_far_team_mates_do_not_count():
    m = pitch([(0, 0), (0, 10), (0, -S.REACH - 1), (3, 3)], [1, 1, 1, 2])
    assert S.cues(m, 0, 0, 0)["mates"] == 1


def test_a_cue_that_is_always_right_scores_one():
    d = pd.DataFrame({"mid": [1, 1, 2, 2], "left": [0, 2, 1, 3], "right": [1, 0, 1, 0]})
    best = pd.Series(np.where(d.left <= d.right, 1, -1))
    s = S.score(d, best, np.random.default_rng(0), 50)
    assert s["right"] == 1 and s["n"] == 3 and s["late"] == 1
    assert S.score(d, -best, np.random.default_rng(0), 50)["right"] == 0


def test_the_play_the_page_shows_and_the_readme_figures():
    page = json.loads(re.search(r"const DATA=(.*);", (HERE / "data/receptions.js").read_text(encoding="utf-8"))[1])
    shown = re.search(r'const CUED = "([^"]+)"', (HERE / "js/app.js").read_text(encoding="utf-8"))[1]
    assert any(r["id"] == shown for r in page["receptions"])
    q, readme = page["results"]["receiving"]["side"], (HERE / "README.md").read_text(encoding="utf-8")
    mates, away = q["cues"]["mates"], q["cues"]["nearest"]
    for text in (f"{mates['right']:.0%} of the time ({mates['ci95'][0]:.0%} to {mates['ci95'][1]:.0%})", f"over {mates['n']:,} receptions of {q['matches']} matches",
                 f"nearest opponent: {away['right']:.0%}", f"{q['torn']['to_mates']['lost']} of {q['torn']['to_mates']['n']}", f"{q['torn']['away']['lost']} of {q['torn']['away']['n']}"):
        assert text in readme, text
