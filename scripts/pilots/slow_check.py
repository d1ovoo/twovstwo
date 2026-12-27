"""Rhino's slow training (runs/slow) next to Griffin's fast one (runs/long): Elo from the same matches, and against each other.

  python scripts/pilots/slow_check.py     only after runs/slow has stopped, because it reads its state.pt

The fair rival is `runs/long` at the same number of decisions. Both networks count, on both sides.
"""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import elo  # noqa: E402

from football import game  # noqa: E402
from football.players import Net  # noqa: E402

SLOW, LONG, SLOW_ALL, LONG_ALL = ROOT / "runs" / "slow", ROOT / "runs" / "long", 29.4, 36.6  # billions of decisions at 100%
RIVALS, NEAR, N = ["Rhino", "Lion", "Tiger", "Cheetah", "Panther", "Rabbit"], ["Lion", "Tiger", "Cheetah"], 2000

game.PHYSICS.update(game.DRIBBLING)
torch.manual_seed(9)
state = torch.load(SLOW / "state.pt", map_location="cpu", weights_only=True)
share = state["log"][-1]["share"]
print(f"slow run stopped at {share:.1%} = {share * SLOW_ALL:.1f} billion decisions; runs/long 0738 = {0.738 * LONG_ALL:.1f} billion")
actor = [w.to(elo.DEV) for w in state["weights"][:6]]  # the other six belong to the network that only helps in training
now = Net(actor)
versions = lambda run, name: [Net.load(run / f"seed{s}" / f"{name}.pt", elo.DEV).sharp() for s in (71, 72)]  # noqa: E731
ai = elo.ais()
P = {"slow 0857": versions(SLOW, "0857"), "slow 0878": versions(SLOW, "0878"), "slow 0898": versions(SLOW, "0898"), "slow now": [now.pick([k]).sharp() for k in (0, 1)],
     "fast 0738": versions(LONG, "0738"), "Griffin": versions(LONG, "0803"), "Rhino": ai["Rhino"][1]}  # fmt: skip
fixed = {k: float(v) for k, v in json.loads(elo.OUT.read_text())["ratings"].items()}


def play(pairs: list, seed: int) -> list:
    out = []
    for k in range(0, len(pairs), 24):
        out += elo.batch(pairs[k : k + 24], N, seed=seed + k)
    return out


add = lambda rows: [sum(c) for c in zip(*rows)]  # noqa: E731
text = lambda r: "won {:5.1%} drew {:5.1%} lost {:5.1%} points {:.1%}".format(*(v / sum(r) for v in r), (r[0] + r[1] / 2) / sum(r))  # noqa: E731
done = iter(play([(P[p][s], P[p][s], ai[r][1][k]) for p in P for s in (0, 1) for r in RIVALS for k in (0, 1)], 7100))
for p in P:
    rows = {(s, r): add([next(done), next(done)]) for s in (0, 1) for r in RIVALS}
    own = [round(elo.fit(["me"], [("me", r, rows[s, r]) for r in NEAR], {r: fixed[r] for r in NEAR})["me"]) for s in (0, 1)]
    print(f"{p}: Elo of its two networks {own}, mean {sum(own) / 2:.0f}")
    for r in RIVALS:
        print(f"   v {r:8}", text(add([rows[0, r], rows[1, r]])))
direct = [("slow now", b) for b in ("fast 0738", "Griffin", "slow 0857")]
done = iter(play([(P[a][s], P[a][s], P[b][k]) for a, b in direct for s in (0, 1) for k in (0, 1)], 8100))
for a, b in direct:
    four = [next(done) for _ in range(4)]
    print(f"{a} v {b}:", text(add(four)), "| by network", [f"{(r[0] + r[1] / 2) / sum(r):.0%}" for r in four])
