"""The moments in which the player with the ball could use the quick move: is it better than what he does?

  python scripts/pilots/boxed_in.py RUN STAGE [rule=value ...]

Each moment is played on for 8 s in several ways that differ in this one decision only. "Best way" picks, for each moment, the direction that
did best in half of the repeats and reports how it does in the other half, so luck does not count.
"""
import json, math, os, sys; sys.path.insert(0, ".")
from pathlib import Path
import torch
import football.game as G
from football.players import Net, move_with, run as think

run, stage = Path(sys.argv[1]), sys.argv[2]
G.PHYSICS.update(json.loads((run / "rules.json").read_text()) if (run / "rules.json").exists() else {})
G.PHYSICS.update({a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[3:]})
P, D, n = G.PHYSICS, "cuda:0", 3500
QUICKLY = "QUICKLY" in os.environ  # only the quick move, to compare rules
raw = Net.join([Net.load(run / f"seed{s}" / f"{stage}.pt", D) for s in (71, 72)])
net = raw.sharp()
TIGHT = 1.6
torch.manual_seed(3)
SIDE = torch.tensor([1.0, 1.0, -1.0, -1.0], device=D)
FOES = torch.tensor([[2, 3], [2, 3], [0, 1], [0, 1]], device=D)
a8 = torch.arange(8, device=D) * math.pi / 4
WAYS = torch.stack([a8.cos(), a8.sin()], 1)


def act(g, n):
    return [x.reshape(n, 4).clone() for x in net(g.see().clone().reshape(2, -1, g.sees))]


g, keep, R = G.Game(n, 2, D, seed=17), [], torch.arange(n, device=D)
for t in range(560):
    m, k = act(g, n)
    w = g.now
    if t % 5 == 4:
        gap = (w["pos"] - w["ball"][:, None]).norm(dim=-1)
        q = gap.argmin(1)
        near = (w["pos"][R[:, None], FOES[q]] - w["pos"][R, q][:, None]).norm(dim=-1).amin(1)
        ok = (gap[R, q] <= P["reach"]) & (w["rest"][R, q] <= 0.01) & (w["piece"] == 0) & (w["over"] == 0) & (near < TIGHT) & (w["clock"] > 90)
        r = ok.nonzero()[:, 0]
        if len(r):
            keep.append(({x: a[r].clone() for x, a in w.items()}, q[r], m[r], k[r]))
    g.step(m, k)
S = {x: torch.cat([a[0][x] for a in keep]) for x in keep[0][0]}
q, m0, k0 = [torch.cat([a[i] for a in keep]) for i in (1, 2, 3)]
N, R = len(q), torch.arange(len(q), device=D)

# only where the rules allow the quick move: try it and see whether anybody bursts away
h = G.Game(N, 2, D, seed=1)
for x, a in h.now.items():
    a.copy_(S[x])
m, k = torch.zeros_like(m0), torch.zeros_like(k0)
m[R, q], k[R, q] = 1, G.QUICK
h.step(m, k)
can = (h.now["rest"][R, q] > 0.3).nonzero()[:, 0][:5000]
ready = len(can) / N if len(can) < 5000 else float("nan")
S, q, m0, k0 = {x: a[can] for x, a in S.items()}, q[can], m0[can], k0[can]
N, R, team = len(q), torch.arange(len(q), device=D), q // 2
foes = S["pos"][R[:, None], FOES[q]]
me, ball = S["pos"][R, q], S["ball"]
near = (foes - me[:, None]).norm(dim=-1)
two = (near < 2.5).all(1)
mate = S["pos"][R, torch.tensor([1, 0, 3, 2], device=D)[q]]
print(f"BOXED {stage} {' '.join(sys.argv[3:])}: {len(can) / n:.1f} moments a match looked at, the quick move was possible in {ready:.0%} of those boxed in; both opponents within 2.5 m {two.float().mean():.0%}, teammate 4+ m away {((mate - ball).norm(dim=1) > 4).float().mean():.0%};"
      f" chosen: quick move {(k0[R, q] == 3).float().mean():.0%}, kick {((k0[R, q] > 0) & (k0[R, q] < 3)).float().mean():.0%}, nothing {(k0[R, q] == 0).float().mean():.0%}")


def play(moves, kick, reps, base):
    out = []
    for rep in range(reps):
        h = G.Game(N, 2, D, seed=base + rep)
        for x, a in h.now.items():
            a.copy_(S[x])
        done, val, lost, first = torch.zeros(N, dtype=torch.bool, device=D), torch.zeros(N, device=D), torch.zeros(N, device=D), torch.zeros(N, dtype=torch.bool, device=D)
        for t in range(80):
            m, k = act(h, N)
            if t == 0:
                m, k = m0.clone(), k0.clone()
                if kick is not None:
                    k[R, q] = kick
                if moves is not None:
                    m[R, q] = moves
            h.step(m, k)
            w = h.now
            gl = w["goal"] * torch.where(team == 0, 1, -1)
            val = torch.where(~done, gl.float(), val)
            done |= gl != 0
            has = w["holder"].long()
            lost = torch.where(~first & (t < 20) & (has >= 0) & (has // 2 != team), 1.0, lost)
            first |= (has >= 0) & (has // 2 != team) | (w["out"] > 0)
        out.append(torch.stack([(val > 0).float() - (val < 0).float(), lost]))
    return torch.stack(out)  # reps, 2, N


def show(name, r):
    b, l = r.mean(0)
    e = 2 * b.std().item() / N**0.5
    print(f"BOXED   {name:26s} goals for minus against in 8 s {b.mean():+.1%} (+-{e:.1%}), ball lost within 2 s {l.mean():.0%} | both opponents close {b[two].mean():+.1%}, one {b[~two].mean():+.1%}")


show("as they play", play(None, None, 4, 100))
if not QUICKLY:
    show("no quick move, no kick", play(None, 0, 2, 100))
show("quick move, same way", play(None, 3, 4, 100))
each = torch.stack([play(torch.full((N,), d + 1, device=D), 3, 4, 200 + 10 * d) for d in range(8)])  # 8, reps, 2, N
best = each[:, :2, 0].mean(1) - 0.3 * each[:, :2, 1].mean(1)  # goals are rare, so losing the ball helps to choose
pick = best.argmax(0)
show("quick move, best way", each[pick, 2:, :, R].permute(1, 2, 0))
# Which way do they burst? Their own chances of each direction with the quick button, before sharpening.
h = G.Game(N, 2, D, seed=1)
for x, a in h.now.items():
    a.copy_(S[x])
with torch.no_grad():
    seen = h.see().clone().reshape(2, -1, h.sees)
    ways = move_with(think(raw.weights, seen), torch.full(seen.shape[:2], G.QUICK, device=D), seen).exp().reshape(N, 4, -1)[R, q]
print(f"BOXED   with the quick button they press the best direction {ways[R, pick + 1].mean():.0%} of the time (by luck 11%), no direction {ways[:, 0].mean():.0%}")
if QUICKLY:
    sys.exit()
kicks = torch.stack([play(torch.full((N,), d + 1, device=D), 2, 4, 200 + 10 * d) for d in range(8)])
pick = (kicks[:, :2, 0].mean(1) - 0.3 * kicks[:, :2, 1].mean(1)).argmax(0)
show("hard kick, best way", kicks[pick, 2:, :, R].permute(1, 2, 0))
