"""The no-coach run: the same training as the coached players had, from zero, but nobody changes anything on the way.

  python scripts/solo.py train        until the whole budget is used; a STOP file in runs/solo ends it cleanly, the same command continues it

Same as the coached run (runs/champion to runs/aims): network size, two networks, 24 billion decisions per network, 4096 matches at once,
the learning settings, versions kept every 0.5%, and the first short help to find the ball. Different, on purpose:
  - the scores stay as they were before the first change: +1 for a goal, -1 for conceding, nothing else
  - the final rules of the game from the first minute, because that is the game both are compared in
  - opponents are only itself and its own older versions, no practice situations made by the coach
"""

import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import football.game as game  # noqa: E402
from football.learn import Fixed, Recipe, Trainer  # noqa: E402

OUT = ROOT / "runs" / "solo"
SEEDS = [71, 72]
# The champion's settings on 24 December at 15:00. Its first help faded out over 2% of 12 billion decisions, which is 1% of 24.
RECIPE = Recipe(goal=1.0, concede=1.0, ball_forward=0.4, near_ball=0.2, fade_until=0.01, old_share=0.25, scatter=0.7, restart_after=12.0,
                lr=7e-4, lr_end=1e-4, discount=0.99, trace=0.95, clip=0.2, epochs=3, minibatches=8, entropy=0.02, entropy_end=0.002, mirror=0.3)  # fmt: skip
FIXED = Fixed(per_team=2, matches=4096, horizon=32, decisions=24_000_000_000, width=256, versions=480, league=True, aims=True)
SAVE_AT = tuple(n / 200 for n in range(201))


def train(out: Path = OUT, fixed: Fixed = FIXED, device: str = "cuda:0", stop_at: float = 1.0) -> bool:
    out.mkdir(parents=True, exist_ok=True)
    chosen, plan = out / "rules.json", out / "plan.json"
    if not chosen.exists():
        chosen.write_text(json.dumps(game.DRIBBLING), encoding="utf-8")
        plan.write_text(json.dumps({"recipe": asdict(RECIPE), "fixed": asdict(fixed), "seeds": SEEDS}, indent=2), encoding="utf-8")
    # Whatever changes elsewhere in the project, this run keeps what it began with.
    known = json.loads(plan.read_text(encoding="utf-8"))
    game.PHYSICS.update(json.loads(chosen.read_text(encoding="utf-8")))
    t = Trainer(Recipe(**known["recipe"]), Fixed(**known["fixed"]), known["seeds"], out, device)
    say = lambda text, **_: print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}", flush=True)  # noqa: E731
    say(f"{t.updates} updates of {t.per_update} decisions, rules {json.loads(chosen.read_text(encoding='utf-8'))}")
    finished = t.train(stop_at=stop_at, report_every=60, say=say, save_at=SAVE_AT, keep_going=True)
    say("done" if finished else "stopped")
    return finished


if __name__ == "__main__":
    if sys.argv[1:] != ["train"]:
        raise SystemExit(__doc__)
    train()
