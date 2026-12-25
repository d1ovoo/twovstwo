"""What players choose when they can kick, split by where the ball would go."""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
import torch, football.game as G
run = Path(sys.argv[1])
if (run / "rules.json").exists(): G.PHYSICS.update(json.loads((run / "rules.json").read_text()))
from football.report import load
from football.players import run as fwd, split, draw
net = load(run, "cpu", sys.argv[2]); g = len(net.weights[0]); m = 200
torch.manual_seed(1); game = G.Game(g*m, 2, "cpu", seed=9)
P, H, W, Fr = [], [], [], []
side = torch.tensor([1., 1., -1., -1.])
for t in range(400):
    seen = game.see().reshape(g, -1, G.OBS); lm, lk = split(fwd(net.weights, seen))
    mv, kk = draw(lm), draw(lk); p = lk.exp().reshape(-1, 4, 3)
    n = game.now; d = n["ball"][:, None] - n["pos"]; can = (d.norm(dim=-1) <= .9) & (n["rest"] <= 1e-5)
    fwdness = d[..., 0] * side / d.norm(dim=-1).clamp(min=1e-6)
    P.append(p[can]); H.append(-(lm.exp()*lm).sum(-1).reshape(-1,4)[can]); W.append(fwdness[can])
    game.step(mv.reshape(-1,4), kk.reshape(-1,4))
P, H, W = torch.cat(P), torch.cat(H), torch.cat(W)
e = -(P.clamp(min=1e-9)*P.clamp(min=1e-9).log()).sum(-1)
print(run.name, sys.argv[2], "moments per player and minute", round(len(P)/(g*m*4)*600/400,1), "| none/soft/hard", [round(v,2) for v in P.mean(0).tolist()], "| kick entropy in reach", round(e.mean().item(),2), "| move entropy in reach", round(H.mean().item(),2))
for a, b, name in ((-1,-.5,"ball towards own goal"),(-.5,.5,"ball sideways"),(.5,1.01,"ball forwards")):
    q = (W>=a)&(W<b); print("   ", name.ljust(22), f"{q.float().mean().item():.0%}", [round(v,2) for v in P[q].mean(0).tolist()])
