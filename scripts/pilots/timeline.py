"""How a version plays against itself under its own rules, always measured the same way, so versions can be compared.

  python scripts/pilots/timeline.py RUN STAGE RULES.json [NAME]

Everything is per match and for both teams together. "Whole team at the ball": share of open play in which both players of a team are
within 3 m of it. "Boxed in": the player with the ball has an opponent within 1.6 m; counted once per spell with the ball.
"""
import json, sys; sys.path.insert(0, ".")
from pathlib import Path
import torch
import football.game as G
from football.players import Net

run, stage, name = Path(sys.argv[1]), sys.argv[2], (sys.argv[4:] or [sys.argv[2]])[0]
G.PHYSICS.update(json.loads(Path(sys.argv[3]).read_text()))
D, n = "cuda:0", 2000
net = Net.join([Net.load(run / f"seed{s}" / f"{stage}.pt", D) for s in (71, 72)]).sharp()
torch.manual_seed(5)
g, bits = G.Game(n, 2, D, seed=99), torch.arange(4, device=D)
FOES = torch.tensor([[2, 3], [2, 3], [0, 1], [0, 1]], device=D)
R, c = torch.arange(n, device=D), {k: 0.0 for k in ("quick", "dash", "side", "end", "crowd", "open", "boxed", "boxed_quick", "g0", "g2")}
chain, last = torch.zeros(n, device=D), torch.full((n,), -1, device=D)
was, tried = torch.full((n,), -1, device=D), torch.zeros(n, dtype=torch.bool, device=D)
for t in range(600):
    m, k = [x.reshape(n, 4) for x in net(g.see().clone().reshape(2, -1, g.sees))]
    op = g.now["piece"] == 0
    before, waits = g.now["stats"].clone(), g.now["quick"].clone()
    g.step(m, k)
    w = g.now
    quick = ((w["used"][:, None] >> bits) & 1).bool() & (k == G.QUICK) & op[:, None]
    c["quick"] += quick.sum().item()
    c["dash"] += ((w["quick"] > waits) & ~quick).sum().item()  # bursts without the ball
    c["side"] += (w["out"] == G.KICK_IN).sum().item()
    c["end"] += ((w["out"] > 0) & (w["out"] != G.KICK_IN)).sum().item()
    op = (w["piece"] == 0) & (w["over"] == 0)
    gap = (w["pos"] - w["ball"][:, None]).norm(dim=-1)
    c["crowd"] += (((gap[:, :2] < 3).all(1) | (gap[:, 2:] < 3).all(1)) & op).sum().item()
    c["open"] += op.sum().item()
    h = w["holder"].long()
    near = (w["pos"][R[:, None], FOES[h.clamp(min=0)]] - w["pos"][R, h.clamp(min=0)][:, None]).norm(dim=-1).amin(1)
    boxed = op & (h >= 0) & (near < 1.6) & (gap[R, h.clamp(min=0)] <= 0.9)
    new = boxed & (was != h)
    c["boxed"] += new.sum().item()
    was = torch.where(boxed, h, torch.where((h != was) | ~op, -1, was))
    # passes in a row by the scoring team, restarts not counted
    team = torch.where(h >= 0, h // 2, last)
    done = (w["stats"] - before)[:, :, G.STATS.index("completed")].float()
    chain = torch.where((team != last) | (w["out"] > 0), 0, chain) + torch.where(team >= 0, done[R, team.clamp(min=0)], 0)
    goal = w["goal"] != 0
    c["g0"] += goal.sum().item()
    c["g2"] += (goal & (chain >= 2)).sum().item()
    last = torch.where(w["over"] > 0, -1, team)
    chain = torch.where(w["over"] > 0, 0, chain)
s = g.now["stats"].float().sum((0, 1))
print("TIME " + json.dumps(dict(name=name, stage=stage, passes=round(s[G.STATS.index("completed")].item() / n, 2), quick=round(c["quick"] / n, 2), dash=round(c["dash"] / n, 2), side=round(c["side"] / n, 1), end=round(c["end"] / n, 1),
      crowd=round(100 * c["crowd"] / c["open"], 1), boxed=round(c["boxed"] / n, 1), goals=round(c["g0"] / n, 2), passed_goals=round(100 * c["g2"] / max(c["g0"], 1), 1))))
