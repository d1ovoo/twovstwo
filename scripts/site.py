"""Everything the website shows, taken from the runs: python scripts/site.py

Writes web/data/site.json (names, ratings, training history) and web/data/nets/*.bin (the networks). The website itself is only files, without a server,
so run this after scripts/release.py and scripts/elo.py ladder, then commit web/ and push: Vercel puts the new version online.
"""

import csv
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # keeps out of the way of training
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import elo  # noqa: E402
import football.game as game  # noqa: E402
import history  # noqa: E402
from football.players import Bot, Net, newborn  # noqa: E402

WEB, RUNS = ROOT / "web" / "data", ROOT / "runs"
KEYS = {"goals": "goals_both", "shots": "shots_per_match", "passes": "passes_per_match", "accuracy": "pass_success", "assists": "assists_per_match",
        "crowding": "team_at_ball", "apart": "teammate_distance", "out": "over_side_line", "bursts": "quick_without_ball"}  # fmt: skip
FINAL = ("aims", "long", "finish", "long-final")  # folders whose players trained under the rules on the site
# What was changed on the way, as share of the coached run: scripts/history.py COACHED and PLAN.md.
CHANGES = ((0.133, "Conceding counts half"), (0.359, "New places at kick-ins"), (0.5, "More varied opponents"), (0.515, "Quick move"), (0.56, "Hard first-time kicks"),
           (0.575, "Tackles only poke"), (0.675, "Slower turning"), (0.735, "Faster kicks"), (0.749, "Turning with the ball"), (0.772, "Balls out cost"),
           (0.8, "Quick move every 5 s"), (1.0, "Faster learning"))  # fmt: skip


def written(name: str, net: Net) -> dict:
    """Saves a network and says how it is built."""
    (WEB / "nets" / f"{name}.bin").write_bytes(b"".join(w[0].half().contiguous().numpy().tobytes() for w in net.weights))
    return {"file": f"{name}.bin", "shape": [net.weights[0].shape[1], net.weights[0].shape[2], net.weights[-1].shape[2]]}


def look(rows: list[dict]) -> dict[str, float]:
    return {short: round(sum(sum(r["style"][key]) / 2 for r in rows) / len(rows), 4) for short, key in KEYS.items()}


def measured(name: str, net: Net | Bot) -> dict:
    """The AIs that are not part of the long run, against themselves, counted like the others."""
    file = RUNS / "comparison" / "site_style.json"
    known = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    key = f"{elo.rules_code()}|{name}"
    if key not in known:
        elo.DEV = "cpu"
        torch.manual_seed(5)
        known[key] = history.style(net, 1, 400)[0]
        file.write_text(json.dumps(known), encoding="utf-8")
    return look([{"style": {k: [v, v] for k, v in known[key].items()}}])


def main() -> None:
    game.PHYSICS.update(game.DRIBBLING)
    (WEB / "nets").mkdir(parents=True, exist_ok=True)
    coach = ROOT / "coach"
    models, ratings = (json.loads((coach / f).read_text(encoding="utf-8")) for f in ("models.json", "elo.json"))
    hidden = [m["name"] for m in models if m.get("hidden")]  # still rated and kept, but no longer on the page
    models = [m for m in models if not m.get("hidden")]
    versions = json.loads((RUNS / "comparison" / "coached" / "versions.json").read_text(encoding="utf-8"))
    at = {(v["folder"], v["stage"]): v for v in versions}
    with (RUNS / "comparison" / "coached" / "log.csv").open(encoding="utf-8") as file:
        log = [(float(r["share_of_24_billion"]), float(r["seconds"]), float(r["entropy"])) for r in csv.DictReader(file)]
    hours = lambda share: round(min(log, key=lambda r: abs(r[0] - share))[1] / 3600, 2)  # noqa: E731
    # Shares are of the first 24 billion until here; the site shows them of everything up to the newest version.
    total = versions[-1]["share"]
    log = [r for r in log if r[0] <= total]
    first = json.loads((RUNS / "gen1" / "run.json").read_text(encoding="utf-8"))["fixed"]["decisions"]

    ais = []
    for m in models:
        file, stage = Path(m["file"]), Path(m["file"]).stem
        nets = [Net.load(ROOT / m["file"].format(seed=s)) for s in m["seeds"]]
        run = at.get((file.parts[1], stage))
        long = file.parts[1] != "gen1"
        ai = {"name": m["name"], "kind": "final" if file.parts[1] in FINAL else "earlier", "chance": 0.25 if long else 1.0,
              "nets": [written(f"{m['name'].lower()}-{n + 1}", net) for n, net in enumerate(nets)],
              "decisions": round((run["share"] * 24 if run else first / 1e9 * int(stage) / 1000), 3)}  # fmt: skip
        ai |= {"share": round(run["share"] / total, 4), "hours": hours(run["share"])} if run else {}
        ai["style"] = look([run]) if run else measured(m["name"], nets[0])
        ais.append(ai)
    untrained = Net(newborn(1, "cpu", [1]))
    ais.append({"name": "Turtle", "kind": "none", "nets": [], "decisions": 0, "style": measured("Turtle", Bot())})
    ais.append({"name": "Snail", "kind": "none", "chance": 1.0, "nets": [written("snail-1", untrained)], "decisions": 0, "style": measured("Snail", untrained)})

    files = {m["name"]: m["file"] for m in models} | {"Turtle": "bot", "Snail": "untrained"}
    played = json.loads((RUNS / "elo_games.json").read_text(encoding="utf-8"))
    names, code, games = [a["name"] for a in ais], elo.rules_code(), {}
    for a in names:
        for b in names:
            if row := played.get(f"{code}|{files[a]}|{files[b]}"):
                games[f"{a} {b}"] = row
    own = lambda name: ratings["own_share"]["by"].get(name, ratings["own_share"]["value"])  # noqa: E731
    for ai in ais:
        ai["elo"] = ratings["ratings"][ai["name"]]
        ai["draws"] = ratings["draws"].get(ai["name"], 0)
        ai["own"] = own(ai["name"])
    ais.sort(key=lambda a: -a["elo"])

    history.rate(versions)
    # 400 points of the log are enough for a line; each is the average around it.
    size = len(log) / 400
    curious = [round(sum(r[2] for r in log[int(n * size) : int((n + 1) * size)]) / len(log[int(n * size) : int((n + 1) * size)]), 3) for n in range(400)]
    data = {
        "code": code,
        "run": {"decisions": round(24 * total, 1), "hours": round(log[-1][1] / 3600, 1), "updates": len(log), "matches": 4096, "networks": 2,
                "weights": sum(w[0].numel() for w in Net.load(ROOT / models[0]["file"].format(seed=71)).weights), "versions": len(versions)},
        "human": json.loads((coach / "human.json").read_text(encoding="utf-8")),  # scripts/human_elo.sql
        "ais": ais, "hidden": [{"name": n, "elo": ratings["ratings"][n], "own": own(n)} for n in hidden], "games": games, "changes": [{"share": round(s / total, 4), "what": w} for s, w in CHANGES], "curiosity": curious,
        "history": [{"share": round(v["share"] / total, 4), "elo": v["elo"], **look([v])} for v in versions],
    }  # fmt: skip
    (WEB / "site.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    for old in (WEB / "nets").glob("*.bin"):
        if old.name not in {n["file"] for a in ais for n in a["nets"]}:
            old.unlink()
    print(f"{len(ais)} AIs, {len(games)} pairs, {len(versions)} versions, {(WEB / 'site.json').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
