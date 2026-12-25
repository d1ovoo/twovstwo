"""Do players take their kick-ins? Share kicked within 4 seconds, by side and by part of the pitch: python scripts/kick_ins.py runs/gen1 [matches] [version, such as 0120, then sharp]"""

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # stays out of the way of training
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from football.game import KICK_IN, MATCH, OBS, Game  # noqa: E402
from football.report import load, seeds_of  # noqa: E402

run, m = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 150
net = load(run, "cpu", *sys.argv[3:4])
net = net.sharp() if "sharp" in sys.argv else net
g = len(net.weights[0])
torch.manual_seed(0)
game = Game(g * m, 2, "cpu", seed=5)
group = torch.arange(g * m) // m
given, taken = torch.zeros(g, 2, 3), torch.zeros(g, 2, 3)  # seed, left/right, own/middle/their third
open_, where, who = torch.zeros(g * m, dtype=torch.bool), torch.zeros(g * m, 2, dtype=torch.long), torch.zeros(g * m, dtype=torch.long)
for _ in range(MATCH - 1):
    move, kick = net(game.see().reshape(g, -1, OBS))
    game.step(move.reshape(-1, 4), kick.reshape(-1, 4))
    now = game.now
    # Settle the waiting kick-ins first. Kick-ins still waiting when a match ends are not counted.
    kicked = open_ & (((now["used"].long() >> who) & 1) == 1)
    new = now["out"] == KICK_IN
    done = kicked | (open_ & (now["out"] > 0))
    for value, table in ((done, given), (kicked, taken)):
        table.index_put_((group[value], where[value, 0], where[value, 1]), torch.ones(int(value.sum())), accumulate=True)
    open_ = (open_ & ~done) | new
    taker = now["taker"].long()
    side = torch.where(taker < 2, 1.0, -1.0)
    spot = now["ball"] * side[:, None]
    here = torch.stack([(spot[:, 1] < 0).long(), ((spot[:, 0] + 15) / 10).long().clamp(0, 2)], 1)
    where, who = torch.where(new[:, None], here, where), torch.where(new, taker, who)
print("share of kick-ins kicked in time (number of kick-ins)")
for k, seed in enumerate(seeds_of(run)):
    for s, name in enumerate(("left", "right")):
        parts = "  ".join(f"{p} {taken[k, s, n] / given[k, s, n].clamp(min=1):4.0%} ({given[k, s, n]:.0f})" for n, p in enumerate(("own third", "middle", "their third")))
        print(f"{seed.name} {name:5} {taken[k, s].sum() / given[k, s].sum().clamp(min=1):4.0%}   {parts}")
