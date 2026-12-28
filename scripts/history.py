"""Everything we know about a whole training, in one folder, so the coached and the no-coach run can be compared.

  python scripts/history.py log RUN        copies the complete training log and all settings (needs no graphics card)
  python scripts/history.py measure RUN    plays every saved version (every 0.5% of the budget); continues where it stopped
  python scripts/history.py compare        tables and charts of both, in runs/comparison
  python scripts/history.py final          the two final versions directly against each other

RUN is coached (runs/champion up to runs/aims) or solo. Output in runs/comparison/RUN: log.csv has one row per update, versions.json one per version.
Every version is measured under the final rules, whatever rules it trained with, always against the same opponents.
"""

import csv
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import torch  # noqa: E402

import elo  # noqa: E402
import football.game as game  # noqa: E402
from football.arena import contest, summary  # noqa: E402
from football.picture import line_chart, save, titled  # noqa: E402
from football.players import Net  # noqa: E402

RUNS, OUT = ROOT / "runs", ROOT / "runs" / "comparison"
SEEDS = (71, 72)
# The coached run, in order: folder, first and last version that belong to it, and how much of the 24 billion its own budget was.
# Where a stretch was tried again from an earlier point, only the try that went on is listed.
COACHED = (("champion", 0, 265, 0.5), ("fix_concede", 276, 286, 0.5), ("champion", 290, 1000, 0.5), ("stretch_varied", 515, 515, 1), ("quick", 520, 560, 1),
           ("first_time", 565, 575, 1), ("poke", 580, 590, 1), ("dribbler", 595, 675, 1), ("turning", 680, 735, 1), ("passing", 740, 800, 1), ("aims", 805, 1000, 1),
           ("long", 689, 820, 1.525), ("finish", 1000, 1000, 1.30086), ("long-final", 836, 1000, 1.525))  # fmt: skip
BUDGETS = (12, 24, 24.6, 36.6)  # billions; the log counts from the last start of another budget, always as a share of that one
PANEL = ("Turtle", "Rabbit", "Wolf", "Bear", "Shark", "Panther", "Tiger")  # rated opponents, weak to strong
STATE = {"coached": RUNS / "long-final" / "state.pt", "solo": RUNS / "solo" / "state.pt"}


def versions(run: str) -> list[tuple[float, Path, str]]:
    """Share of the 24 billion decisions, folder and stage of every saved version."""
    parts = COACHED if run == "coached" else (("solo", 0, 1000, 1),)
    found = []
    for folder, first, last, size in parts:
        for file in sorted((RUNS / folder / "seed71").glob("*.pt")):
            if first <= int(file.stem) <= last and (RUNS / folder / "seed72" / file.name).exists():
                found.append((int(file.stem) / 1000 * size, RUNS / folder, file.stem))
    # The first half was saved twice as often; every 0.5% is enough.
    return [v for v in found if v[1].name != "champion" or int(v[2]) % 10 == 0]


def log(run: str) -> None:
    out = OUT / run
    out.mkdir(parents=True, exist_ok=True)
    if time.time() - STATE[run].stat().st_mtime < 600:
        raise SystemExit(f"{STATE[run]} was saved less than 10 minutes ago. Never read it while that run is training; try again after it has ended.")
    state = torch.load(STATE[run], map_location="cpu", weights_only=True)
    rows, size, sizes = state["log"], 0, []
    for n, r in enumerate(rows):
        size += n > 0 and (r["share"] < rows[n - 1]["share"] or r["share"] > rows[n - 1]["share"] + 0.01)  # the budget grew here, or got shorter
        sizes.append(BUDGETS[size] / 24 if run == "coached" else 1)
    assert run != "coached" or size == len(BUDGETS) - 1, "a budget is missing in BUDGETS"
    with (out / "log.csv").open("w", newline="", encoding="utf-8") as file:
        wide = [k for k in rows[0] if isinstance(rows[0][k], list)]
        flat = [k for k in rows[0] if k not in wide and k != "share"]
        write = csv.writer(file)
        write.writerow(["update", "share_of_24_billion", *flat, *(f"{k}_{s}" for k in wide for s in SEEDS)])
        for n, r in enumerate(rows):
            write.writerow([n, r["share"] * sizes[n], *(r[k] for k in flat), *(v for k in wide for v in r[k])])
    (out / "first_seen.json").write_text(json.dumps(state["first"]), encoding="utf-8")
    folders = dict.fromkeys(p[0] for p in COACHED) if run == "coached" else ["solo"]
    for folder in folders:
        for file in [*(RUNS / folder).glob("*.json"), *(RUNS / folder).glob("*.txt")]:
            (out / "settings" / folder).mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, out / "settings" / folder / file.name)
    print(f"{run}: {len(rows)} updates, {state['seconds'] / 3600:.1f} hours of training, {len(versions(run))} versions")


def style(net: Net, groups: int, matches: int) -> list[dict]:
    """Against itself, each version is one group. Counted by the same rules as scripts/pilots/timeline.py, per match and for both teams together."""
    dev, n = elo.DEV, groups * matches
    g = game.Game(n, 2, dev, seed=99)
    side = torch.zeros(n, device=dev)
    crowd, runs_open, bursts, quick = (torch.zeros(n, device=dev) for _ in range(4))
    bits = torch.arange(4, device=dev)
    for _ in range(game.MATCH):
        move, kick = net(g.see().reshape(groups, matches * 4, g.sees))
        move, kick = move.reshape(n, 4), kick.reshape(n, 4)
        was_open, waits = g.now["piece"] == 0, g.now["quick"].clone()
        g.step(move, kick)
        w = g.now
        made = ((w["used"][:, None] >> bits) & 1).bool() & (kick == game.QUICK) & was_open[:, None]
        quick += made.sum(1)
        bursts += ((w["quick"] > waits) & ~made).sum(1)
        side += w["out"] == game.KICK_IN
        now_open = (w["piece"] == 0) & (w["over"] == 0)
        near = (w["pos"] - w["ball"][:, None]).norm(dim=-1) < 3
        crowd += (near[:, :2].all(1) | near[:, 2:].all(1)) & now_open
        runs_open += now_open
    stats, score = g.now["stats"].reshape(groups, matches, 2, -1), g.now["score"].reshape(groups, matches, 2)
    per = lambda x: x.reshape(groups, matches).mean(1).tolist()  # noqa: E731
    together = [summary(s) for s in stats]
    keep = ("shots_per_match", "passes_per_match", "assists_per_match", "pass_success", "one_twos_per_match", "attack_cover_per_match", "teammate_distance", "passes_before_goal")
    crowded = (crowd.reshape(groups, -1).sum(1) / runs_open.reshape(groups, -1).sum(1)).tolist()
    return [{**{k: round(t[k], 4) for k in keep}, "goals_both": s.float().sum(-1).mean().item(), "goalless": (s.sum(-1) == 0).float().mean().item(), "over_side_line": a,
             "quick_with_ball": b, "quick_without_ball": c, "team_at_ball": d} for t, s, a, b, c, d in zip(together, score, per(side), per(quick), per(bursts), crowded)]  # fmt: skip


def measure(run: str, at_once: int = 10, matches: int = 200) -> None:
    game.PHYSICS.update(game.DRIBBLING)
    file = OUT / run / "versions.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(file.read_text(encoding="utf-8")) if file.exists() else []
    done = {(r["folder"], r["stage"]) for r in rows}
    ratings, everybody = json.loads(elo.OUT.read_text(encoding="utf-8"))["ratings"], elo.ais()
    todo = [v for v in versions(run) if (v[1].name, v[2]) not in done]
    for start in range(0, len(todo), at_once):
        part = todo[start : start + at_once]
        torch.manual_seed(start)
        nets = [[Net.load(folder / f"seed{s}" / f"{stage}.pt", elo.DEV).sharp() for s in SEEDS] for _, folder, stage in part]
        # Both networks of a version, each against the other network of the opponent.
        sides = [(nets[v][k], nets[v][k], everybody[name][1][1 - k]) for v in range(len(part)) for name in PANEL for k in (0, 1)]
        found = iter(elo.batch(sides, matches, seed=40))
        looks = style(elo.stack([n for pair in nets for n in pair]), 2 * len(part), 300)
        for v, (share, folder, stage) in enumerate(part):
            games = {name: [next(found) for _ in SEEDS] for name in PANEL}
            each = [elo.fit(["me"], [("me", name, g[k]) for name, g in games.items()], {n: float(ratings[n]) for n in PANEL})["me"] for k in (0, 1)]
            rows.append({"share": round(share, 5), "folder": folder.name, "stage": stage, "elo": round(sum(each) / 2), "elo_by_seed": [round(e) for e in each], "against": games,
                         "style": {key: [looks[2 * v][key], looks[2 * v + 1][key]] for key in looks[0]}})  # fmt: skip
        rows.sort(key=lambda r: r["share"])
        draft = file.with_suffix(".tmp")
        draft.write_text(json.dumps(rows), encoding="utf-8")
        draft.replace(file)
        print(f"{run}: {start + len(part)} of {len(todo)}, {part[-1][0]:.1%}: Elo {rows[-1]['elo'] if part[-1][0] == rows[-1]['share'] else ''}", flush=True)


CHARTS = (("elo", "Elo", "Same opponents and same rules for both runs"), ("passes_per_match", "Passes", "Completed per match and team"),
          ("goals_both", "Goals", "Per match, both teams together"), ("team_at_ball", "Crowding", "Share of open play with a whole team at the ball"),
          ("over_side_line", "Balls over a side line", "Per match"), ("assists_per_match", "Assists", "Per match and team"),
          ("quick_without_ball", "Quick moves without the ball", "Per match"), ("teammate_distance", "Distance between teammates", "Metres"))  # fmt: skip


def value(row: dict, key: str) -> float:
    return float(row["elo"]) if key == "elo" else sum(row["style"][key]) / 2


def along(rows: list[dict], key: str, shares: list[float]) -> list[float]:
    """The average of the versions within 1.25% of the budget around each point, or else the nearest one."""
    out = []
    for s in shares:
        near = [value(r, key) for r in rows if abs(r["share"] - s) <= 0.0125] or [value(min(rows, key=lambda r: abs(r["share"] - s)), key)]
        out.append(sum(near) / len(near))
    return out


def rate(rows: list[dict]) -> None:
    """Elo again from the saved results, with today's ratings of the opponents. They move a little with every new AI, and both runs need the same ones."""
    fixed = {n: float(v) for n, v in json.loads(elo.OUT.read_text(encoding="utf-8"))["ratings"].items() if n in PANEL}
    for row in rows:
        row["elo_by_seed"] = [round(elo.fit(["me"], [("me", name, g[k]) for name, g in row["against"].items()], fixed)["me"]) for k in (0, 1)]
        row["elo"] = round(sum(row["elo_by_seed"]) / 2)


def compare(out: Path = OUT) -> None:
    """Both runs side by side: a table per 5% of the budget, charts, and the two final versions directly against each other."""
    runs = {name: json.loads((out / run / "versions.json").read_text(encoding="utf-8")) for name, run in (("Coached", "coached"), ("No coach", "solo"))}
    for rows in runs.values():
        rate(rows)
    until = min(rows[-1]["share"] for rows in runs.values())
    shares = [until * n / 40 for n in range(41)]
    panels = []
    for key, title, note in CHARTS:
        lines = {name: along(rows, key, shares) for name, rows in runs.items()}
        most = max(max(v) for v in lines.values()) or 1.0
        step = 10 ** (len(str(int(most))) - 1) if most >= 1 else 0.1
        panels.append(line_chart(title, note, [round(100 * s, 1) for s in shares], lines, ("% of the training", ""), step * -(-most // step), percent=key == "team_at_ball"))
    sheet = titled([("", "", p) for p in panels], 2, "Coached and no coach")
    save(sheet, out / "comparison.png")
    keys = [c[0] for c in CHARTS] + [k for k in runs["Coached"][0]["style"] if k not in {c[0] for c in CHARTS}]
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        write = csv.writer(file)
        write.writerow(["share", *(f"{k} {name}" for k in keys for name in runs)])
        table = {(k, name): along(rows, k, shares[::2]) for k in keys for name, rows in runs.items()}
        for n, s in enumerate(shares[::2]):
            write.writerow([round(s, 4), *(round(table[k, name][n], 3) for k in keys for name in runs)])
    print(out / "comparison.png")


def final() -> None:
    """The last version of each run directly against the other, 4,000 matches."""
    game.PHYSICS.update(game.DRIBBLING)
    a, b = ([Net.load(RUNS / folder / f"seed{s}" / "1000.pt", elo.DEV).sharp() for s in SEEDS] for folder in ("aims", "solo"))
    done = elo.batch([(x, x, y) for x in a for y in b], 1000, seed=5)
    total = [sum(d[k] for d in done) for k in range(3)]
    print(f"coached won {total[0] / 4000:.1%}, drew {total[1] / 4000:.1%}, lost {total[2] / 4000:.1%}; per pairing {done}")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["log", ("coached" | "solo") as run]:
            log(run)
        case ["measure", ("coached" | "solo") as run]:
            measure(run)
        case ["compare"]:
            compare()
        case ["final"]:
            final()
        case _:
            raise SystemExit(__doc__)
