"""Quick Elo of the newest (or a named) version of runs/long, measured in the same matches as Rhino.

  python scripts/pilots/long_check.py [0803]
"""

import json
import sys

sys.path[:0] = ["scripts", "scripts/pilots", "."]
import elo
import torch

from football import game
from football.players import Net

game.PHYSICS.update(game.DRIBBLING)
torch.manual_seed(8)
name = sys.argv[1] if len(sys.argv) > 1 else max(p.stem for p in (elo.ROOT if hasattr(elo, "ROOT") else __import__("pathlib").Path(".")).glob("runs/long/seed72/*.pt"))
ai = elo.ais()
fixed = {k: float(v) for k, v in json.load(open("coach/elo.json"))["ratings"].items()}
P = {"new": [Net.load(f"runs/long/seed{s}/{name}.pt", elo.DEV).sharp() for s in (71, 72)], "Rhino": ai["Rhino"][1]}
RIVALS, N = ["Rhino", "Lion", "Tiger", "Cheetah", "Panther", "Rabbit"], 4000
sides = [(P[p][s], P[p][s], ai[r][1][k]) for p in P for s in (0, 1) for r in RIVALS for k in (0, 1)]
d = elo.batch(sides, N // 2, seed=6100)
print("version", name)
i = 0
for p in P:
    total = {r: [0, 0, 0] for r in RIVALS}
    ratings = []
    for s in (0, 1):
        rows = {}
        for r in RIVALS:
            rows[r] = [a + b for a, b in zip(d[i], d[i + 1])]
            total[r] = [a + b for a, b in zip(total[r], rows[r])]
            i += 2
        near = ["Lion", "Tiger", "Cheetah"]  # not Rhino, so that both are rated by the same rivals
        ratings.append(round(elo.fit(["me"], [("me", r, rows[r]) for r in near], {r: fixed[r] for r in near})["me"]))
    print(f"{p}: Elo of its two networks {ratings}, mean {sum(ratings) / 2:.0f}")
    for r, x in total.items():
        w, e, l = (v / sum(x) for v in x)
        print(f"   v {r:8} won {w:.1%} drew {e:.1%} lost {l:.1%}  ({sum(x)} matches)")
