"""Train players. Example: python scripts/train.py --out runs/gen1 --recipe coach/gen1.json --seeds 11 12 13"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from football.learn import Fixed, Recipe, Trainer  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
p.add_argument("--recipe", type=Path)
p.add_argument("--seeds", type=int, nargs="+", default=[1])
p.add_argument("--per-team", type=int, default=2)
p.add_argument("--matches", type=int, default=Fixed.matches)
p.add_argument("--million", type=float, default=Fixed.decisions / 1e6, help="player decisions per seed")
p.add_argument("--stop-at", type=float, default=1.0, help="share of the budget, 0.5 for a screening run")
a = p.parse_args()
if (a.out / "run.json").exists() and not (a.out / "state.pt").exists():
    raise SystemExit(f"{a.out} already holds a run")
recipe = Recipe.load(a.recipe) if a.recipe else Recipe()
t = Trainer(recipe, Fixed(a.per_team, a.matches, decisions=int(a.million * 1e6)), a.seeds, a.out)
print(f"{len(a.seeds)} seeds, {t.updates} updates, {t.agents} learning players per seed", flush=True)
t.train(a.stop_at)
print(f"done in {t.seconds:.0f} s, {t.done_updates * t.per_update * t.g / t.seconds / 1e6:.2f}M decisions/s", flush=True)
