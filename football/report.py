"""Everything measured about one generation, and whether a new recipe is accepted.

The coach may never change anything in this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from football.arena import contest, exam, summary, win_rate
from football.game import DECISION, MATCH, PHYSICS, PITCH, Game
from football.players import Bot, Net, Still, newborn

ZONES = (6, 4)  # the passing network is drawn between these areas of the pitch
ACCEPT_WIN, ACCEPT_EACH, ACCEPT_DROP = 0.55, 0.50, 0.03


def seeds_of(run: Path) -> list[Path]:
    return sorted(run.glob("seed*"))


def load(run: Path, device: str, stage: str = "1000") -> Net:
    """All seeds of a run at one point of their training."""
    return Net.join([Net.load(s / f"{stage}.pt", device) for s in seeds_of(run)])


def untrained(groups: int, device: str) -> Net:
    return Net(newborn(groups, device, list(range(500, 500 + groups))))


def spread(values: list[float]) -> dict[str, object]:
    return {"mean": sum(values) / len(values), "seeds": [round(v, 4) for v in values]}


def versus(new: Net, old: Net, device: str, matches: int = 600, seed: int = 0) -> list[list[float]]:
    """Win rate of every new seed (rows) against every old seed (columns)."""
    a, b = len(new.weights[0]), len(old.weights[0])
    rows = [i for i in range(a) for _ in range(b)]
    columns = [j for _ in range(a) for j in range(b)]
    win = contest(new.pick(rows), old.pick(columns), a * b, matches, device, seed=seed)["win"]
    return [[round(v, 4) for v in row] for row in win.reshape(a, b).tolist()]


def merge(rows: list[dict]) -> dict:
    """Averages the summaries of several seeds and keeps the separate values."""
    out: dict = {}
    for key in rows[0]:
        if isinstance(rows[0][key], dict):
            out[key] = merge([r[key] for r in rows])
        else:
            out[key] = spread([r[key] for r in rows])
    return out


def passing_map(net: Net, device: str, matches: int = 300) -> dict:
    """Where passes start and end, average positions, and team shape through a match, for one player against itself."""
    game = Game(matches, 2, device, seed=77)
    nx, ny = ZONES
    L, W = PITCH[2]
    links = torch.zeros(nx * ny, nx * ny, device=device)
    heat = torch.zeros(nx * ny, device=device)
    shape = []

    def zone(p: torch.Tensor) -> torch.Tensor:
        x = ((p[:, 0] + L) / (2 * L) * nx).long().clamp(0, nx - 1)
        y = ((p[:, 1] + W) / (2 * W) * ny).long().clamp(0, ny - 1)
        return y * nx + x

    for t in range(MATCH - 1):
        move, kick = net(game.see().reshape(1, -1, game.view.shape[-1]))
        game.step(move.reshape(matches, 4), kick.reshape(matches, 4))
        now = game.now
        done = now["pass_done"]
        for team, side in ((0, 1.0), (1, -1.0)):
            hit = (done > 0) & ((done - 1) // 2 == team)
            if hit.any():
                pair = zone(now["pass_from_at"][hit] * side) * nx * ny + zone(now["pass_to_at"][hit] * side)
                links += torch.bincount(pair, minlength=(nx * ny) ** 2).reshape(nx * ny, nx * ny)
        for k in range(4):
            heat += torch.bincount(zone(now["pos"][:, k] * (1.0 if k < 2 else -1.0)), minlength=nx * ny)
        if t % 10 == 9:
            p = now["pos"]
            apart = (p[:, 0] - p[:, 1]).norm(dim=1)
            depth = (p[:, 0, 0] - p[:, 1, 0]).abs()
            width = (p[:, 0, 1] - p[:, 1, 1]).abs()
            shape.append([round(v.mean().item(), 2) for v in (apart, depth, width)])
    strongest = links.flatten().topk(40)
    teams = 2 * matches
    return {
        "zones": ZONES,
        "goal": PHYSICS["goal_half"],
        "links": [[int(i) // (nx * ny), int(i) % (nx * ny), round(v / teams, 4)]
                  for v, i in zip(strongest.values.tolist(), strongest.indices.tolist()) if v > 0],
        "heat": [round(v, 4) for v in (heat / heat.sum()).tolist()],
        "shape": shape,
    }  # fmt: skip


def measure(run: Path, device: str = "cuda:0", matches: int = 1000) -> dict:
    """The full report of one generation: play, exam, stranger test and solo test."""
    net = load(run, device)
    g = len(net.weights[0])
    itself = contest(net, net.pick(list(range(g))), g, matches, device, seed=11)
    bot = contest(net, Bot(), g, matches, device, seed=12)
    report = {
        "run": run.name,
        "seeds": [s.name for s in seeds_of(run)],
        "play": merge([summary(itself["stats"][k]) for k in range(g)]),
        "win_v_bot": spread(bot["win"].tolist()),
        "exam": {k: spread(v) for k, v in exam(net, Bot(), g, device).items()},
    }
    if g > 1:
        # Every pair of different seeds as teammates, compared with each playing beside its own copy. Same opponents.
        pairs = [(a, b) for a in range(g) for b in range(g) if a != b]
        rival = [next(c for c in range(g) if c not in p) if g > 2 else p[1] for p in pairs]
        me, stranger, foe = net.pick([a for a, _ in pairs]), net.pick([b for _, b in pairs]), net.pick(rival)
        mixed = contest(me, foe, len(pairs), matches, device, seed=13, mate=stranger)
        own = contest(me, foe, len(pairs), matches, device, seed=13)
        report["stranger"] = {
            "with_stranger": spread(mixed["win"].tolist()),
            "with_own": spread(own["win"].tolist()),
            "passes_with_stranger": spread([summary(s)["passes_per_match"] for s in mixed["stats"]]),
            "passes_with_own": spread([summary(s)["passes_per_match"] for s in own["stats"]]),
        }
    order = [(k + 1) % g for k in range(g)]
    solo = contest(net, net.pick(order), g, matches, device, seed=14, mate=Still())
    normal = contest(net, net.pick(order), g, matches, device, seed=14)
    report["solo"] = {"with_still": spread(solo["win"].tolist()), "normal": spread(normal["win"].tolist())}
    report["map"] = passing_map(net.pick([0]), device)
    return report


EVENTS = {"goals": "First goal", "completed": "First completed pass", "assists": "First assist",
          "one_twos": "First one-two", "attack_cover": "First attack and cover"}  # fmt: skip


def milestones(run: Path, device: str = "cuda:0", matches: int = 400) -> dict:
    """At which share of training each event became normal: in 10% of matches and twice as often as for untrained players."""
    stages = sorted(p.stem for p in seeds_of(run)[0].glob("*.pt"))
    g = len(seeds_of(run))
    nets = Net.join([load(run, device, s) for s in stages])
    n = len(stages) * g
    stats = contest(nets, nets.pick(list(range(n))), n, matches, device, seed=21)["stats"]
    base = contest(zero := untrained(1, device), zero, 1, 4 * matches, device, seed=22)["stats"]
    before = summary(base[0])["matches_with"]
    win = contest(nets, Bot(), n, matches, device, seed=23)["win"].reshape(len(stages), g)
    rows = [[summary(stats[i * g + k])["matches_with"] for k in range(g)] for i in range(len(stages))]
    out = {"stages": [int(s) / 10 for s in stages], "untrained": before, "events": {}}
    lucky = json.loads(p.read_text(encoding="utf-8")) if (p := run / "first_seen.json").exists() else {}
    for key, name in EVENTS.items():
        share = [sum(r[key] for r in row) / g for row in rows]
        reached = next((int(s) / 10 for s, v in zip(stages, share) if v >= 0.10 and v >= 2 * before[key]), None)
        seen = [100 * v for v in lucky.get(key, []) if v is not None]
        out["events"][name] = {"share_of_matches": [round(v, 4) for v in share], "reached_at": reached,
                               "first_by_luck": round(min(seen), 2) if seen else None}  # fmt: skip
    average = win.mean(1).tolist()
    out["events"]["First win over the scripted bot"] = {
        "share_of_matches": [round(v, 4) for v in average],
        "reached_at": next((int(s) / 10 for s, v in zip(stages, average) if v > 0.5), None),
    }
    return out


def judge(new: Path, current: Path, older: list[Path], device: str = "cuda:0") -> dict:
    """The full test of a coach change: 3 new seeds against the current 3."""
    a, b = load(new, device), load(current, device)
    table = versus(a, b, device)
    each = [sum(row) / len(row) for row in table]
    total = sum(each) / len(each)
    g = len(a.weights[0])
    checks = {}
    for name, rival in [("scripted bot", Bot())] + [(p.name, load(p, device)) for p in older]:
        if isinstance(rival, Bot):
            now = contest(a, rival, g, 1000, device, seed=31)["win"].mean().item()
            was = contest(b, rival, g, 1000, device, seed=31)["win"].mean().item()
        else:
            now = torch.tensor(versus(a, rival, device, seed=32)).mean().item()
            was = torch.tensor(versus(b, rival, device, seed=32)).mean().item()
        checks[name] = {"new": round(now, 4), "current": round(was, 4)}
    accepted = total >= ACCEPT_WIN and min(each) > ACCEPT_EACH and all(c["new"] >= c["current"] - ACCEPT_DROP for c in checks.values())
    return {"win": round(total, 4), "each_seed": [round(v, 4) for v in each], "table": table, "others": checks, "accepted": accepted}


def screen(new: Path, current: Path, device: str = "cuda:0") -> dict:
    """The short test: one seed at half length against the current players at the same point of their training."""
    table = versus(load(new, device, "0500"), load(current, device, "0500"), device, matches=1000)
    win = sum(table[0]) / len(table[0])
    return {"win": round(win, 4), "table": table, "promising": win > 0.5}


def write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


assert MATCH * DECISION == 60 and win_rate(torch.tensor([[[1, 0], [0, 0]]])).item() == 0.75
