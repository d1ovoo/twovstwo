"""What play looks like, for one stage: python look.py runs/x 1000 [matches]"""
import sys
from pathlib import Path
sys.path.insert(0, ".")
import torch
import json, football.game as rules_of
if (Path(sys.argv[1]) / "rules.json").exists(): rules_of.PHYSICS.update(json.loads((Path(sys.argv[1]) / "rules.json").read_text()))
from football.game import Game, MATCH, S, PITCH
from football.report import load
run, stage = Path(sys.argv[1]), sys.argv[2]
m = int(sys.argv[3]) if len(sys.argv) > 3 else 400
net = load(run, "cuda:0", stage); g = len(net.weights[0])
torch.manual_seed(0)
game = Game(g * m, 2, "cuda:0", seed=5)
c = {k: 0.0 for k in "scrum free one_team wall corner ball_speed hard soft".split()}
heat = torch.zeros(6, 4, device="cuda:0"); goals_from = []; shots_from = []
start = torch.zeros(g * m, device="cuda:0"); shots_before = game.now["stats"][:, :, S["shots"]].clone()
for t in range(MATCH - 1):
    move, kick = net(game.see().reshape(g, -1, game.view.shape[-1]))
    ball0 = game.now["ball"].clone()
    game.step(move.reshape(-1, 4), kick.reshape(-1, 4))
    n = game.now; b = n["ball"]; d = (n["pos"] - b[:, None]).norm(dim=-1) < 1.3
    a, z = d[:, :2].any(1), d[:, 2:].any(1)
    c["scrum"] += (a & z).float().mean().item(); c["free"] += (~a & ~z).float().mean().item(); c["one_team"] += (a ^ z).float().mean().item()
    c["wall"] += ((b[:, 1].abs() > 8.8) | ((b[:, 0].abs() > 13.8) & (b[:, 1].abs() > rules_of.PHYSICS["goal_half"]))).float().mean().item()
    c["corner"] += ((b[:, 0].abs() > 11) & (b[:, 1].abs() > 6)).float().mean().item()
    c["ball_speed"] += n["ball_vel"].norm(dim=1).mean().item()
    used = ((n["used"][:, None] >> torch.arange(4, device="cuda:0")) & 1).bool(); k = kick.reshape(-1, 4)
    c["hard"] += (used & (k == 2)).float().sum(1).mean().item(); c["soft"] += (used & (k == 1)).float().sum(1).mean().item()
    s = n["stats"][:, :, S["shots"]]; new = s > shots_before; shots_before = s.clone()
    for team, side in ((0, 1), (1, -1)):
        goal = torch.tensor([15.0 * side, 0.0], device="cuda:0")
        if new[:, team].any(): shots_from.append((ball0[new[:, team]] - goal).norm(dim=1))
    heat += torch.histc(((b[:, 0] + 15) / 5).long().clamp(0, 5) * 4 + ((b[:, 1] + 10) / 5).long().clamp(0, 3).float(), 24, 0, 23).reshape(6, 4)
for k in c: c[k] /= (1 if k in ("hard", "soft") else MATCH - 1)
sc = n["score"].float()
print(run.name, stage, {k: round(v, 2) for k, v in c.items()})
sf = torch.cat(shots_from)
print("matches without a goal", round((sc.sum(1) == 0).float().mean().item(), 3), "draws", round((sc[:, 0] == sc[:, 1]).float().mean().item(), 3), "goals/match both", round(sc.sum(1).mean().item(), 3))
print("shot distance quartiles", [round(v, 1) for v in sf.quantile(torch.tensor([.1, .25, .5, .75, .9], device="cuda:0")).tolist()], "shots", len(sf) / (g * m))
print("ball heat (columns = length)"); print((heat.T.flip(0) / heat.sum() * 100).round(decimals=1).cpu())
