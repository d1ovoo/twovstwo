"""The moments in which a player is about to kick the ball straight over a side line: was there something better to do?

  python scripts/pilots/kicked_out.py RUN STAGE [rule=value ...]

Each moment is played on for 8 s in several ways that differ in this one decision only (or its first 0.6 s, for the ways to run with the ball).
Kicks at the teammate that he can reach before the line are left out.
"""
import json, math, sys; sys.path.insert(0, ".")
from pathlib import Path
import torch
import football.game as G
from football.players import Net

run, stage = Path(sys.argv[1]), sys.argv[2]
G.PHYSICS.update(json.loads((run / "rules.json").read_text()) if (run / "rules.json").exists() else {})
G.PHYSICS.update({a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[3:]})
P, D, n, unit = G.PHYSICS, "cuda:0", 2500, torch.nn.functional.normalize
net = Net.join([Net.load(run / f"seed{s}" / f"{stage}.pt", D) for s in (71, 72)]).sharp()
torch.manual_seed(3)
MATE, SIDE = torch.tensor([1, 0, 3, 2], device=D), torch.tensor([1.0, 1.0, -1.0, -1.0], device=D)
a8 = torch.arange(8, device=D) * math.pi / 4
WAYS = torch.cat([torch.zeros(1, 2, device=D), torch.stack([a8.cos(), a8.sin()], 1)])


def act(g, n):
    return [x.reshape(n, 4).clone() for x in net(g.see().clone().reshape(2, -1, g.sees))]


def rolls_out(b, v):
    small = lambda x: torch.where(x.abs() < 1e-6, 1e-6, x)  # noqa: E731
    ty = (torch.sign(small(v[..., 1])) * 10.2 - b[..., 1]) / small(v[..., 1])
    tx = (torch.sign(small(v[..., 0])) * 15.2 - b[..., 0]) / small(v[..., 0])
    return ((b + v / P["drag"])[..., 1].abs() > 10.2) & (ty <= tx)


def kicks(w, q, power):
    """Speed of the ball after each of the 9 kicks player q can choose."""
    R = torch.arange(len(q), device=D)
    b, bv = w["ball"], w["ball_vel"]
    u = unit(b - w["pos"][R, q], dim=1)
    way = u[:, None] + P["aim"] * WAYS[None] * SIDE[q][:, None, None]
    back = (way * u[:, None]).sum(-1, keepdim=True)
    way = unit(torch.where(back < 0, way - u[:, None] * back, way), dim=-1)
    fast = P["first_time"] * (1 - P["top_speed"] / bv.norm(dim=1).clamp(min=1e-6)).clamp(min=0)[:, None]
    return way * power[:, None, None] + (w["vel"][R, q] * P["carry"] + bv * fast)[:, None]


g, keep = G.Game(n, 2, D, seed=17), []
R = torch.arange(n, device=D)
for t in range(560):
    m, k = act(g, n)
    w = g.now
    if t % 8 == 4:
        gap = (w["pos"] - w["ball"][:, None]).norm(dim=-1)
        hit = (k > 0) & (k < 3) & (w["rest"] <= 0.01) & (gap <= 0.9) & (w["piece"] == 0)[:, None] & (w["over"] == 0)[:, None]
        q = torch.where(hit, -gap, -9.0).argmax(1)
        v = kicks(w, q, torch.where(k[R, q] == 1, P["soft"], P["hard"]))[R, m[R, q]]
        to, go = w["pos"][R, MATE[q]] - w["ball"], unit(v, dim=1)
        ahead = (to * go).sum(1)
        is_pass = (ahead > 1) & ((to - go * ahead[:, None]).norm(dim=1) < 2)
        r = ((hit.sum(1) == 1) & rolls_out(w["ball"], v) & ~is_pass & (w["clock"] > 90)).nonzero()[:, 0]
        if len(r):
            keep.append(({x: a[r].clone() for x, a in w.items()}, q[r], m[r], k[r]))
    g.step(m, k)
S = {x: torch.cat([a[0][x] for a in keep])[:12000] for x in keep[0][0]}
q, m0, k0 = [torch.cat([a[i] for a in keep])[:12000] for i in (1, 2, 3)]
N, team, R = len(q), q // 2, torch.arange(len(q), device=D)
hard = kicks(S, q, torch.full((N,), P["hard"], device=D))
out = rolls_out(S["ball"][:, None], hard)
chosen = unit(hard, dim=-1)[R, m0[R, q]]
turn = (unit(hard, dim=-1) * chosen[:, None]).sum(-1).masked_fill(out, -9).argmax(1)
to = unit(S["pos"][R, MATE[q]] - S["ball"], dim=1)
fit, mate_way = (unit(hard, dim=-1) * to[:, None]).sum(-1).max(1)
foes = S["pos"][R[:, None], torch.where((q < 2)[:, None], torch.tensor([2, 3], device=D), torch.tensor([0, 1], device=D))]
near = (foes - S["pos"][R, q][:, None]).norm(dim=-1).amin(1)
flee = S["pos"][R, q] - (foes / ((foes - S["pos"][R, q][:, None]).norm(dim=-1, keepdim=True) + 0.1)).sum(1) / (1 / ((foes - S["pos"][R, q][:, None]).norm(dim=-1, keepdim=True) + 0.1)).sum(1)
inward = torch.stack([SIDE[q] * 0.6, -torch.sign(S["ball"][:, 1])], 1) + unit(flee, dim=1)
steps = WAYS[1:][None] * SIDE[q][:, None, None]
inward = (steps * unit(inward, dim=1)[:, None]).sum(-1).argmax(1) + 1
x = S["ball"][:, 0] * SIDE[q]
print(f"KICKED {stage} {' '.join(sys.argv[3:])}: {N} moments; opponent within 1.2 m {(near < 1.2).float().mean():.0%}, 1.2-2.5 m {((near >= 1.2) & (near < 2.5)).float().mean():.0%}, further {(near >= 2.5).float().mean():.0%};"
      f" own third {(x < -5).float().mean():.0%}, middle {(x.abs() <= 5).float().mean():.0%}, last third {(x > 5).float().mean():.0%}; a kick at the teammate possible {(fit > 0.94).float().mean():.0%}")
groups = {"all": torch.ones(N, dtype=torch.bool, device=D), "opp <1.2 m": near < 1.2, "1.2-2.5 m": (near >= 1.2) & (near < 2.5), "opp >2.5 m": near >= 2.5}
for name in ("as chosen", "turned to stay in", "soft, same way", "at the teammate", "no kick, run on", "runs inside, 0.6 s"):
    res = []
    for rep in range(2):
        h = G.Game(N, 2, D, seed=100 + rep)
        for key, a in h.now.items():
            a.copy_(S[key])
        done, val, outs = torch.zeros(N, dtype=torch.bool, device=D), torch.zeros(N, device=D), torch.zeros(N, device=D)
        for t in range(80):
            m, k = act(h, N)
            if t == 0:
                m, k = m0.clone(), k0.clone()
                if name == "turned to stay in":
                    m[R, q], k[R, q] = turn, 2
                elif name == "soft, same way":
                    k[R, q] = 1
                elif name == "at the teammate":
                    m[R, q], k[R, q] = torch.where(fit > 0.94, mate_way, m[R, q]), 2
                elif name == "no kick, run on":
                    k[R, q] = 0
            if name == "runs inside, 0.6 s" and t < 6:
                m[R, q], k[R, q] = inward, 0
            h.step(m, k)
            w = h.now
            gl = w["goal"] * torch.where(team == 0, 1, -1)
            val = torch.where(~done, gl.float(), val)
            done |= gl != 0
            if t < 25:
                outs = torch.maximum(outs, (w["out"] == G.KICK_IN).float())
        res.append(torch.stack([(val > 0).float() - (val < 0).float(), outs]))
    r = torch.stack(res).mean(0)
    print(f"KICKED   {name:20s} over a side line within 2.5 s {r[1].mean():.0%} | goals for minus against in 8 s: "
          + ", ".join(f"{a} {r[0][b].mean():+.1%} (+-{2 * r[0][b].std().item() / max(b.sum().item(), 1) ** 0.5:.1%})" for a, b in groups.items()))
