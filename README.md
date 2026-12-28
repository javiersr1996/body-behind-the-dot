# The body behind the dot

**Which passes does a receiver's body leave open?** At the first touch, some passing options sit in front of his chest and some behind it. This project times both sides of the race, his chest coming round to the pass and the nearest opponent coming to him, and shows it in 3D for the 312 receptions of two A-League matches where the opponent was closer than a full turn.

![A reception in 3D: O'Shea has time to turn to one of the two passes that need it before the opponent arrives](docs/cover.jpg)

[Open the page](https://javiersr1996.github.io/body-behind-the-dot/), or `index.html` from disk: no server needed.

- **The list:** filter by team, receiver, part of the pitch, or only the 34 receptions with a pass too late. Save it as a spreadsheet with match, period, clock and frame to cut the video.
- **The reception:** turn the receiver and the passes he has time for change with him. Watch it from behind play, from above or through any player's eyes.
- **Each reception has its own link**, to send one play to a coach.

## What I found

SkillCorner has opened body pose (29 joints, 25 fps) for two A-League matches: 1,394 receptions with a sound pose of the receiver.

- **Which side matters more than how far.** With the opponent close, 34 of 593 passes were too late as the receivers stood. Square to the ball it would have been 66. Opened up 54°, like the median receiver: 17 on each man's better side, 172 on the other.
- **Open up to your team-mates, not away from the opponent.** With everybody where they stood half a second before the ball came, the side where his team-mates are is the better one 72% of the time (69% to 74%), over 1,164 receptions of 20 matches where the side matters. Away from the nearest opponent: 47%, no better than a coin. It does not show in lost balls: 204 of 790 for those who opened up to their team-mates, 163 of 637 for the others.
- **A turn has a price.** Nine passes in ten leave with the chest within 66° of the target. When the chosen pass sits further round, the chest needs a median of 0.24 s at 78° and 1.16 s with it behind him. Both matches give much the same curve.
- **Too late means not played.** Judging each match with the curve of the other: when the opponent arrives before the chest is round, the option was played 3 of 52 times; otherwise, 882 of 2,754. Being behind him is not the reason: 120° or more from the chest but with time to turn, 58 of 212.
- **It holds in 18 other matches**, without body pose and with the chest guessed by the model below: 48 of 297 against 1,541 of 5,130 with the opponent close. The gap is smaller because the guess gets about half of the "too late" calls right (22 of 42), so those matches test the rule and stay out of the list.

## When there is no body pose

`torso.py` guesses the chest from the dots alone: two gradient boosting regressions on positions and the last 1.5 s of movement. Each match is guessed by a model that never saw it.

|Median miss|Model|Blend of run, ball and goal|Model without movement|He faces his run|He faces the ball|
|---|---|---|---|---|---|
|Receiving a pass|14.9°|17.6°|21.3°|53.6°|22.6°|
|All moments|10.8°|13.3°|28.0°|18.0°|33.1°|

## What it is for

- **Coaching:** work on which side a player opens to before working on how much. The cue: find your team-mates, not the way out from the opponent. The page has a drill to start from and shows a player his own receptions.
- **Analysis:** before marking a pass as missed, check that the receiver had time to turn to it.

## Limits

- Two matches: enough to test the rule, not to rate players or teams.
- The turn time is a median over players who did make the pass. The opponent keeps his speed for 0.7 s, then runs straight at 5 m/s.
- It does not show that a closed body loses more balls: 10 of 34 receptions with a pass too late ended in a loss or a failed pass, and 72 of 278 without one. The gap is too uncertain to call.
- Turning the receiver moves nobody else, and a pass that is on can still be cut out. His better side is known here because the play is over.
- About a quarter of the bodies on screen borrow their movement, because the cameras did not resolve them. They are drawn paler.

## Run it

The data comes from the public pipeline of [pitch-and-parquet](https://github.com/javiersr1996/pitch-and-parquet) (its football bronze tables, body pose included). Point `BRONZE` at its `pipeline/data/bronze/football`; by default it is looked for in a sibling folder called `tracklab`.

```bash
uv sync
uv run python make_data.py    # results.json and data/receptions.js
uv run python make_clips.py   # data/clips, one file per reception
uv run pytest
```

|File|What it does|
|---|---|
|`torso.py`|Loads a match; guesses the chest from the dots|
|`reception.py`|The rule: turn time against the opponent's arrival|
|`rig.py`|Moves a 3D body straight from the 29 joints, with no fitting|
|`js/`|The page: the rule, the 3D scene, the list and the evidence|

`data/body.js` holds the body and is already built. `make_body.py` learns how it follows the joints from a passage fitted with [trackviz](https://github.com/jaime-oriol/trackviz) (commit 8137f5d); on frames kept aside, its skin stays a median of 3.3 cm from the fitted one. It needs an environment of its own: trackviz with its `avatars` extra on Python 3.12, torch 2.11, and `TRACKVIZ_DATA` pointing at SkillCorner's open data.

```bash
python make_body.py 1925299 39660 39735   # match, first and last tracking frame
```

## Credits

MIT licence; third-party notices in [NOTICE.md](NOTICE.md). Data: [SkillCorner open data](https://github.com/SkillCorner/opendata) and [opendata-bodypose](https://huggingface.co/datasets/SkillCorner/opendata-bodypose). Using orientation to rate passes was done before by [Arbués-Sangüesa et al. (2020)](https://arxiv.org/abs/2004.07209).
