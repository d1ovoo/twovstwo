"""Editing Griffin's weights directly, without any training: the tools to try an edit and see what it does to the Elo.

`rate` plays every edited network, as a team of two, against the same rivals with the same seeds. An edit counts only if it also wins in
fresh matches with other seeds. The untouched copies are in runs/edit/original; nothing else is changed.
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

game.PHYSICS.update(game.DRIBBLING)
D, SEEDS, AT_ONCE = elo.DEV, (71, 72), 40_000
FIXED = {k: float(v) for k, v in json.loads(elo.OUT.read_text(encoding="utf-8"))["ratings"].items()}
FIXED["Griffin"] = 3289.0
# Where each output lies: directions to run, kick choice (none, soft, hard, quick), directions to kick, directions of the quick move.
RUN, KICK, AIM, DASH = slice(0, 9), slice(9, 13), slice(13, 22), slice(22, 31)


def weights(path) -> list[torch.Tensor]:
    return Net.load(Path(path), D).weights


def original() -> dict[int, list[torch.Tensor]]:
    return {s: weights(ROOT / "runs" / "edit" / "original" / f"{s}.pt") for s in SEEDS}


def rivals(names=("Griffin", "Rhino", "Lion", "Tiger")) -> dict[str, list[Net]]:
    ai = elo.ais()
    first = original()
    return {n: [Net(first[s]).sharp() for s in SEEDS] if n == "Griffin" else ai[n][1] for n in names}


def rate(nets: list, against: dict[str, list[Net]], matches: int = 1000, seed: int = 1) -> list[dict]:
    """Elo and points per rival for each network. `matches` per pairing; each rival has two networks, so twice that per rival."""
    pairs = [(Net(w).sharp(), r, k) for w in nets for r in against for k in (0, 1)]
    size, rows = max(1, AT_ONCE // matches), []
    per = 2 * len(against)
    size = max(per, size // per * per)  # whole networks per batch, so that everybody meets the same seeds
    for at in range(0, len(pairs), size):
        torch.manual_seed(seed)
        rows += elo.batch([(n, n, against[r][k]) for n, r, k in pairs[at : at + size]], matches, seed=seed)
    out = []
    for n in range(len(nets)):
        mine = rows[n * per : (n + 1) * per]
        by = {r: [a + b for a, b in zip(mine[2 * i], mine[2 * i + 1])] for i, r in enumerate(against)}
        rating = elo.fit(["me"], [("me", r, g) for r, g in by.items()], {r: FIXED[r] for r in against})["me"]
        out.append({"elo": rating, "points": {r: (g[0] + g[1] / 2) / sum(g) for r, g in by.items()}})
    return out


def edited(w: list[torch.Tensor], **changes) -> list[torch.Tensor]:
    """A copy with gains and pushes: gain_kick=1.5 makes the kick choice more decided, hard=0.2 makes hard kicks likelier, ..."""
    w = [x.clone() for x in w]
    for name, v in changes.items():
        if name.startswith("gain_"):
            part = {"run": RUN, "kick": KICK, "aim": AIM, "dash": DASH}[name[5:]]
            w[4][..., part] *= v
            w[5][..., part] *= v
        elif name in ("none", "soft", "hard", "quick"):
            w[5][..., 9 + ("none", "soft", "hard", "quick").index(name)] += v
        elif name == "stand":
            w[5][..., 0] += v
        elif name.startswith("see"):  # see21_23=1.1: how strongly these inputs count
            for n in name[3:].split("_"):
                w[0][:, int(n)] *= v
        elif name.startswith("layer"):  # steeper or flatter units
            k = 2 * (int(name[5:]) - 1)
            w[k] *= v
            w[k + 1] *= v
        else:
            raise KeyError(name)
    return w


def mix(parts: list, shares: list[float]) -> list[torch.Tensor]:
    return [sum(s * p[n] for p, s in zip(parts, shares)) for n in range(len(parts[0]))]


def seen_in_play(w: list[torch.Tensor], matches: int = 400, seed: int = 5) -> torch.Tensor:
    """What a team of this network sees in matches against itself, both with and without the ball."""
    net, g, out = Net(w).sharp(), game.Game(matches, 2, D, seed=seed, stagger=True), []
    torch.manual_seed(seed)
    for t in range(300):
        v = g.see().clone()
        if t % 15 == 0:
            out.append(v.reshape(-1, g.sees))
        m, k = net(v.reshape(1, -1, g.sees))
        g.step(m.reshape(matches, 4), k.reshape(matches, 4))
    return torch.cat(out)


def spare(w: list[torch.Tensor], seen: torch.Tensor) -> tuple[list[int], list[int], torch.Tensor, torch.Tensor]:
    """The units of both hidden layers in order of how little they do, and what each one outputs on average."""
    a = torch.tanh(seen @ w[0][0] + w[1][0])
    b = torch.tanh(a @ w[2][0] + w[3][0])
    one = (a.std(0) * w[2][0].norm(dim=1)).argsort().tolist()
    two = (b.std(0) * w[4][0].norm(dim=1)).argsort().tolist()
    return one, two, a.mean(0), b.mean(0)


def with_rule(w: list[torch.Tensor], conditions: list[tuple[dict[int, float], float]], pushes: dict[int, float], units: tuple, used: int = 0) -> list[torch.Tensor]:
    """A rule written into units that did almost nothing: if every condition holds, these outputs get these pushes.

    A condition is ({input: weight, ...}, limit) and holds where the weighted sum is above the limit. `used` counts units already taken.
    """
    w = [x.clone() for x in w]
    one, two, mean_a, mean_b = units
    first, second = one[used : used + len(conditions)], two[used]
    for u in first:  # what the old unit gave on average goes into the next layer's bias, so nothing else shifts
        w[3][0, 0] += mean_a[u] * w[2][0, u]
        w[2][0, u] = 0
    w[5][0, 0] += mean_b[second] * w[4][0, second]
    w[4][0, second] = 0
    w[2][0, :, second] = 0
    w[3][0, 0, second] = -3.0 * (len(conditions) - 1)
    for u, (sums, limit) in zip(first, conditions):
        size = max(abs(x) for x in sums.values())
        w[0][0, :, u] = 0
        for n, x in sums.items():
            w[0][0, n, u] = 60 * x / size
        w[1][0, 0, u] = -60 * limit / size
        w[2][0, u, second] = 3.0
    for out, push in pushes.items():
        w[4][0, second, out] = push / 2
        w[5][0, 0, out] += push / 2
    return w
