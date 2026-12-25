"""Elo ratings for every AI on the play page, and for you.

  python scripts/elo.py ladder       plays the pairs that are still missing and rates everybody (coach/elo.json)
  python scripts/elo.py teammates    how much one player counts in a team, needed to rate a person who plays next to an AI
  python scripts/elo.py you          your rating so far

All matches are under the current rules. 400 points more means winning 10 times as often; a draw counts as half a win. Rabbit is always 1000.
The person's rating comes from finished Solo and Ranked matches under exactly these rules.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import football.game as game  # noqa: E402
from football.arena import contest  # noqa: E402
from football.game import MOVES, OBS  # noqa: E402
from football.players import KICKS, Bot, Net, has_aims, newborn, with_aims, with_quick_move, with_waits  # noqa: E402

LIST, OUT = ROOT / "coach" / "models.json", ROOT / "coach" / "elo.json"
GAMES, HUMANS = ROOT / "runs" / "elo_games.json", ROOT / "runs" / "human_matches.jsonl"
DEV, WIDTH, MATCHES = "cuda:0", 256, 400  # matches per pair and side of the pairing, so 800 per pair
ANCHOR, SCALE = ("Rabbit", 1000.0), math.log(10) / 400
DULL = 0.4  # Ranked leaves out AIs who draw more often than this in such matches: hardly anybody scores, so luck decides
RECENT = 30  # your newest matches; older ones say little about how you play now


def rules_code() -> str:
    """Changes whenever the rules of the game do, so matches under other rules are never mixed in."""
    return hashlib.sha256(json.dumps(game.DRIBBLING, sort_keys=True).encode()).hexdigest()[:8]


def alike(net: Net) -> Net:
    """The same players as networks of one common shape, so that many different AIs can play in one batch. They decide exactly as before."""
    w = net.weights
    if w[0].shape[2] < WIDTH:
        wide = []
        for n, part in enumerate(w):
            big = part.new_zeros(part.shape[0], part.shape[1] if n % 2 or n == 0 else WIDTH, part.shape[2] if n >= len(w) - 2 else WIDTH)
            big[:, : part.shape[1], : part.shape[2]] = part
            wide.append(big)
        w = wide
    if w[-1].shape[-1] == MOVES + KICKS:
        w = with_quick_move(w, 1e-30)
    if not has_aims(w[-1]):
        w = with_aims(w)
    if w[0].shape[1] == OBS:
        w = with_waits(w)
    return Net(w, net.rng, net.chance)


def stack(nets: list[Net]) -> Net:
    """One network per group. Each keeps its own `chance`."""
    joined = Net.join([alike(n) for n in nets])
    joined.chance = torch.tensor([float(n.chance) for n in nets for _ in range(len(n.weights[0]))], device=joined.weights[0].device)[:, None]
    return joined


def ais(device: str = DEV) -> dict[str, tuple[str, list]]:
    """Name: (what identifies its files, its two players), exactly as they play on the page."""
    found = {}
    for e in json.loads(LIST.read_text(encoding="utf-8")):
        files = [e["file"].format(seed=s) for s in e["seeds"]]
        nets = [Net.load(ROOT / f, device) for f in (files[0], files[-1])]
        found[e["name"]] = (e["file"], nets if e["file"].startswith("runs/gen") else [n.sharp() for n in nets])
    return found | {"Turtle": ("bot", [Bot(), Bot()]), "Snail": ("untrained", [Net(newborn(1, device, [1]))] * 2)}


def results(score: torch.Tensor) -> list[list[int]]:
    """Won, drawn and lost per group."""
    gap = score[..., 0] - score[..., 1]
    return torch.stack([(gap > 0).sum(-1), (gap == 0).sum(-1), (gap < 0).sum(-1)], 1).tolist()


def batch(pairs: list, matches: int, seed: int) -> list[list[int]]:
    """Each pair is (team A, team B) with a network, or the scripted bot, per place: a, its teammate, and the rivals' one."""
    out = [None] * len(pairs)
    for kinds in {tuple(isinstance(p, Bot) for p in pair) for pair in pairs}:
        which = [n for n, pair in enumerate(pairs) if tuple(isinstance(p, Bot) for p in pair) == kinds]
        a, mate, b = (Bot() if kinds[k] else stack([pairs[n][k] for n in which]) for k in range(3))
        if all(pairs[n][0] is pairs[n][1] for n in which):
            mate = a
        r = contest(a, b, len(which), matches, DEV, seed=seed, mate=mate)
        for n, row in zip(which, results(r["score"])):
            out[n] = row
    return out


def fit(names: list[str], games: list[tuple[str, str, list[float]]], fixed: dict[str, float] | None = None) -> dict[str, float]:
    """The ratings under which the results are most likely. Half a match won and lost per pair keeps 100% results from pushing a rating to infinity.

    With `fixed`, those ratings stay as they are and only the others are found.
    """
    known = fixed or {ANCHOR[0]: ANCHOR[1]}
    free = [n for n in names if n not in known]
    at = {n: k for k, n in enumerate([*free, *known])}
    x = torch.zeros(len(free), dtype=torch.double, requires_grad=True)
    rest = torch.tensor([(v - 1000) * SCALE for v in known.values()], dtype=torch.double)
    i, j = (torch.tensor([at[g[k]] for g in games]) for k in (0, 1))
    n = torch.tensor([sum(g[2]) + 1 for g in games], dtype=torch.double)
    share = torch.tensor([g[2][0] + g[2][1] / 2 + 0.5 for g in games], dtype=torch.double) / n
    best = torch.optim.LBFGS([x], max_iter=500, line_search_fn="strong_wolfe", tolerance_grad=1e-9)

    def loss() -> torch.Tensor:
        best.zero_grad()
        r = torch.cat([x, rest])
        value = (n * torch.nn.functional.binary_cross_entropy_with_logits(r[i] - r[j], share, reduction="none")).sum() / n.sum()
        value.backward()
        return value

    best.step(loss)
    return dict(known) | {name: 1000 + x[at[name]].item() / SCALE for name in free}


def expected(gap: float) -> float:
    return 1 / (1 + math.exp(-gap * SCALE))


def ladder() -> None:
    game.PHYSICS.update(game.DRIBBLING)
    torch.manual_seed(11)
    everybody, code = ais(), rules_code()
    saved = json.loads(GAMES.read_text(encoding="utf-8")) if GAMES.exists() else {}
    key = lambda a, b: f"{code}|{everybody[a][0]}|{everybody[b][0]}"  # noqa: E731
    names = list(everybody)
    missing = [(a, b) for n, a in enumerate(names) for b in names[n + 1 :] if key(a, b) not in saved]
    for start in range(0, len(missing), 40):
        part = missing[start : start + 40]
        # As on the page: one side has the first of its two players twice, the other side the second.
        sides = [(everybody[a][1][k], everybody[a][1][k], everybody[b][1][1 - k]) for a, b in part for k in (0, 1)]
        done = batch(sides, MATCHES, seed=700 + start)
        for n, (a, b) in enumerate(part):
            saved[key(a, b)] = [u + v for u, v in zip(done[2 * n], done[2 * n + 1])]
        GAMES.write_text(json.dumps(saved, indent=1), encoding="utf-8")
        print(f"{min(start + 40, len(missing))} of {len(missing)} pairs", flush=True)
    games = [(a, b, saved[key(a, b)]) for n, a in enumerate(names) for b in names[n + 1 :]]
    found = fit(names, games)
    off = [abs((r[0] + r[1] / 2) / sum(r) - expected(found[a] - found[b])) for a, b, r in games]
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    data = {"rules": code, "ratings": {n: round(found[n]) for n in sorted(found, key=found.get, reverse=True)},
            "typical_error": round(sum(off) / len(off), 3), "largest_error": round(max(off), 3)}  # fmt: skip
    if old.get("rules") == code:
        data |= {k: old[k] for k in ("own_share", "draws") if k in old}
    OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=1))


def teammates() -> None:
    """AIs stand in for the person: H and a teammate X against two of X, as in Ranked. How much of H's lead over X does the team keep?"""
    game.PHYSICS.update(game.DRIBBLING)
    torch.manual_seed(12)
    everybody, data = ais(), json.loads(OUT.read_text(encoding="utf-8"))
    r = data["ratings"]
    pairs = [(h, x) for h in everybody for x in everybody if h != x and abs(r[h] - r[x]) < 1000]
    done = batch([(everybody[h][1][0], everybody[x][1][0], everybody[x][1][1]) for h, x in pairs], MATCHES, seed=900)
    gap = torch.tensor([(r[h] - r[x]) * SCALE for h, x in pairs], dtype=torch.double)
    n = torch.tensor([sum(d) + 1 for d in done], dtype=torch.double)
    share = torch.tensor([d[0] + d[1] / 2 + 0.5 for d in done], dtype=torch.double) / n
    tries = torch.linspace(0.02, 1.5, 149, dtype=torch.double)
    miss = torch.nn.functional.binary_cross_entropy_with_logits(tries[:, None] * gap, share.expand(149, -1), reduction="none").mean(1)
    own = tries[miss.argmin()].item()
    off = (torch.sigmoid(own * gap) - share).abs()
    for up, name in ((gap > 0, "stronger than the teammate"), (gap < 0, "weaker")):
        alone = tries[torch.nn.functional.binary_cross_entropy_with_logits(tries[:, None] * gap[up], share[up].expand(149, -1), reduction="none").mean(1).argmin()]
        print(f"own share if {name}: {alone:.2f}")
    for (h, x), d in list(zip(pairs, done))[::9]:
        print(f"{h:8} with {x:8} against two {x:8} {r[h] - r[x]:+5d}  {(d[0] + d[1] / 2) / sum(d):.0%}  expected {expected(own * (r[h] - r[x])):.0%}")
    # Against some AIs a better player shows less in the result, so each has a share of its own, if enough pairs tell.
    by = {}
    for name in everybody:
        at = torch.tensor([x == name for _, x in pairs])
        if at.sum() >= 4:
            by[name] = round(tries[torch.nn.functional.binary_cross_entropy_with_logits(tries[:, None] * gap[at], share[at].expand(149, -1), reduction="none").mean(1).argmin()].item(), 2)
    even = batch([(e[1][0], e[1][0], e[1][1]) for e in everybody.values()], MATCHES, seed=901)
    data["draws"] = {name: round(d[1] / sum(d), 2) for name, d in zip(everybody, even)}
    print("own share by opponent", by)
    print("draws among equals", data["draws"])
    data["own_share"] = {"value": round(own, 2), "by": by, "pairs": len(pairs), "typical_error": round(off.mean().item(), 3)}
    OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(data["own_share"])


def you(file: Path = HUMANS) -> dict | None:
    """The most likely rating of the person at the keyboard and the range that holds it with 90% probability, or None before the first match."""
    if not OUT.exists():
        return None
    data = json.loads(OUT.read_text(encoding="utf-8"))
    r, own = data["ratings"], data.get("own_share", {}).get("value")
    if own is None or data["rules"] != rules_code():
        return None
    lines = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()] if file.exists() else []
    mine = [m for m in lines if m["mode"] == "with_ai" and m.get("code") == data["rules"] and {m.get("with"), m.get("against")} <= set(r)][-RECENT:]
    if not mine:
        return None
    at = torch.arange(-1000.0, max(r.values()) + 1500, 5, dtype=torch.double)
    belief = -0.5 * ((at - 1000) / 800) ** 2  # before any match: anything is possible, extremes are less likely
    for m in mine:
        part = data["own_share"].get("by", {}).get(m["against"], own)
        lead = (part * at + (1 - part) * r[m["with"]] - r[m["against"]]) * SCALE
        ours, theirs = m["score"]
        share = 0.5 + 0.5 * ((ours > theirs) - (ours < theirs))
        belief = belief + share * torch.nn.functional.logsigmoid(lead) + (1 - share) * torch.nn.functional.logsigmoid(-lead)
    chance = belief.softmax(0)
    total = chance.cumsum(0)
    low, high = (at[(total >= q).nonzero()[0, 0]].item() for q in (0.05, 0.95))
    return {"matches": len(mine), "rating": round((chance * at).sum().item()), "low": round(low), "high": round(high)}


def rival(file: Path = HUMANS) -> str:
    """One of the two AIs closest to your rating, in turn: matches that could go either way say the most about you.

    It is your teammate as well as both opponents. AIs who mostly draw are left out.
    """
    data, me = json.loads(OUT.read_text(encoding="utf-8")), you(file)
    r, draws = data["ratings"], data.get("draws", {})
    lively = [n for n in r if draws.get(n, 0) <= DULL] or list(r)
    near = sorted(lively, key=lambda n: abs(r[n] - (me["rating"] if me else ANCHOR[1])))[:2]
    played = [json.loads(line).get("against") for line in file.read_text(encoding="utf-8").splitlines() if line.strip()] if file.exists() else []
    return near[1] if len(near) > 1 and played and played[-1] == near[0] else near[0]


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["ladder"]:
            ladder()
        case ["teammates"]:
            teammates()
        case ["you"]:
            print(you())
        case _:
            raise SystemExit(__doc__)
