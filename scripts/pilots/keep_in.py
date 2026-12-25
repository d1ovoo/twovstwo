"""Do the rules reward kicking the ball out? The same players on both sides, but team 0 never kicks it straight over a side line,
unless it goes to the teammate (within 2 m of him, and he stands before the line).

  python scripts/pilots/keep_in.py RUN STAGE none|turn|soft|wait [rule=value ...]

When the kick a player of team 0 chose would cross a side line: turn = the nearest direction that stays in, just as hard; soft = a soft kick
the same way if that stays in, otherwise like turn; wait = no kick. If these win less than "none", kicking it out pays under these rules.
Also prints what a kick-in is worth: goals for minus against in the 8 s after it, for the team that takes it.
"""
import json, math, os, sys; sys.path.insert(0, ".")
from pathlib import Path
import torch
import football.game as G
from football.players import Net

run, stage, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
G.PHYSICS.update(json.loads((run / "rules.json").read_text()) if (run / "rules.json").exists() else {})
G.PHYSICS.update({a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[4:]})
P, D, n = G.PHYSICS, "cuda:0", int(os.environ.get("MATCHES", 6000))
net = Net.join([Net.load(run / f"seed{s}" / f"{stage}.pt", D) for s in (71, 72)]).sharp()
torch.manual_seed(5)
g = G.Game(n, 2, D, seed=23)
g.now["stats"].zero_()
R, unit = torch.arange(n, device=D), torch.nn.functional.normalize
a8 = torch.arange(8, device=D) * math.pi / 4
W = torch.cat([torch.zeros(1, 2, device=D), torch.stack([a8.cos(), a8.sin()], 1)])
goals, outs, changed = torch.zeros(n, 2, device=D), torch.zeros(2, device=D), 0
since, taker, worth = torch.full((n,), 999, device=D), torch.zeros(n, device=D), torch.zeros(3, device=D)
open_in, first = torch.zeros(n, dtype=torch.bool, device=D), torch.zeros(3, device=D)  # who has the ball first after a kick-in


def rolls_out(b: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Whether a ball kicked like this crosses a side line before it stops, if nobody touches it."""
    small = lambda x: torch.where(x.abs() < 1e-6, 1e-6, x)  # noqa: E731
    ty = (torch.sign(small(v[..., 1])) * 10.2 - b[..., 1]) / small(v[..., 1])
    tx = (torch.sign(small(v[..., 0])) * 15.2 - b[..., 0]) / small(v[..., 0])
    return ((b + v / P["drag"])[..., 1].abs() > 10.2) & (ty <= tx)


for t in range(599):
    m, k = [x.reshape(n, 4).clone() for x in net(g.see().clone().reshape(2, -1, g.sees))]
    w = g.now
    b, bv = w["ball"], w["ball_vel"]
    if mode != "none":
        fast = P["first_time"] * (1 - P["top_speed"] / bv.norm(dim=1).clamp(min=1e-6)).clamp(min=0)[:, None]
        for q in (0, 1):
            d = b - w["pos"][:, q]
            u = unit(d, dim=1)
            hit = (k[:, q] > 0) & (k[:, q] < 3) & (w["rest"][:, q] <= 0.01) & (d.norm(dim=1) <= 0.9) & (w["piece"] == 0)
            way = u[:, None] + P["aim"] * W[None]
            back = (way * u[:, None]).sum(-1, keepdim=True)
            way = unit(torch.where(back < 0, way - u[:, None] * back, way), dim=-1)
            extra = (w["vel"][:, q] * P["carry"] + bv * fast)[:, None]
            speed = torch.where(k[:, q] == 1, P["soft"], P["hard"])[:, None, None]
            out = rolls_out(b[:, None], way * speed + extra)
            to_mate, go = w["pos"][:, 1 - q] - b, unit(way[R, m[:, q]] * speed[:, 0] + extra[:, 0], dim=1)
            ahead = (to_mate * go).sum(1)
            is_pass = (ahead > 1) & ((to_mate - go * ahead[:, None]).norm(dim=1) < 2)
            bad = hit & out[R, m[:, q]] & ~is_pass
            changed += bad.sum().item()
            turn = (way * way[R, m[:, q]][:, None]).sum(-1).masked_fill(out, -9).argmax(1)
            if mode == "soft":
                fine = ~rolls_out(b, way[R, m[:, q]] * P["soft"] + extra[:, 0])
                k[:, q] = torch.where(bad & fine, 1, k[:, q])
                bad = bad & ~fine
            if mode == "wait":
                k[:, q] = torch.where(bad, 0, k[:, q])
            else:
                m[:, q] = torch.where(bad, turn, m[:, q])
    g.step(m, k)
    w = g.now
    goal = w["goal"].float()
    goals += torch.stack([goal > 0, goal < 0], 1).float()
    worth[:2] += torch.stack([((goal * taker > 0) & (since < 80)).sum(), ((goal * taker < 0) & (since < 80)).sum()]).float()
    since = torch.where(w["over"] > 0, 999, since + 1)
    x = w["out"] == G.KICK_IN
    mine = w["taker"] < 2
    outs += torch.stack([(x & ~mine).sum(), (x & mine).sum()]).float()
    since, taker = torch.where(x, 0, since), torch.where(x, torch.where(mine, 1.0, -1.0), taker)
    worth[2] += x.sum()
    has = w["holder"].long()
    ours = torch.where(has < 2, 1.0, -1.0) == taker
    done = open_in & (has >= 0) & (w["piece"] == 0)
    first += torch.stack([(done & ours).sum(), (done & ~ours).sum(), (open_in & ((w["out"] > 0) | (w["over"] > 0))).sum()]).float()
    open_in = (open_in & ~done & (w["out"] == 0) & (w["over"] == 0)) | x
d = goals[:, 0] - goals[:, 1]
passes = w["stats"].float().mean(0)[:, 3]
print(f"KEEP {stage} {' '.join(sys.argv[3:]):16s} won {(d > 0).float().mean():.0%} lost {(d < 0).float().mean():.0%} | goals {goals[:, 0].mean():.2f}:{goals[:, 1].mean():.2f}"
      f" | passes {passes[0]:.2f}:{passes[1]:.2f} | over a side line {outs[0] / n:.1f}:{outs[1] / n:.1f} | kicks changed {changed / n:.1f}"
      f" | a kick-in: goal within 8 s {worth[0] / worth[2]:.1%}, against {worth[1] / worth[2]:.1%}"
      f", its own team has the ball first {first[0] / first.sum():.0%}, the other {first[1] / first.sum():.0%}")
