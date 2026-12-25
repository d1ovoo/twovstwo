"""How the champion is doing, while it trains: python scripts/progress.py [matches] [older versions to test too]

Tests the newest saved versions on the processor, away from the training, and draws progress/champion_NN.png.
Results are kept in runs/champion/progress.json, so every version is tested once.
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # stays out of the way of training
import torch  # noqa: E402

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from football.arena import contest  # noqa: E402
from football.picture import line_chart, save  # noqa: E402
from football.players import Bot  # noqa: E402
from football.report import load, seeds_of  # noqa: E402

RUN, KEPT = ROOT / "runs" / "champion", ROOT / "runs" / "champion" / "progress.json"
PART1 = ROOT / "runs" / "champion_part1"
RULER = "0450"  # a version of the champion itself, at 45% of its training
matches = int(sys.argv[1]) if len(sys.argv) > 1 else 300
total = json.loads((RUN / "run.json").read_text(encoding="utf-8"))["fixed"]["decisions"]
rows = json.loads(KEPT.read_text(encoding="utf-8")) if KEPT.exists() else {}
started = time.time()


def share(result: dict) -> dict:
    gap = result["score"][..., 0] - result["score"][..., 1]
    return {"win": (gap > 0).float().mean().item(), "draw": (gap == 0).float().mean().item(), "rate": result["win"].mean().item()}


def test(stage: str) -> dict:
    net, first = load(RUN, "cpu", stage), load(ROOT / "runs" / "gen1", "cpu")
    g, k = len(net.weights[0]), len(first.weights[0])
    pairs = [(a, b) for a in range(g) for b in range(k)]
    return {"gen1": share(contest(net.pick([a for a, _ in pairs]), first.pick([b for _, b in pairs]), g * k, matches, "cpu", seed=61)),
            "bot": share(contest(net, Bot(), g, matches, "cpu", seed=62))}  # fmt: skip


# The last file may still be being written, so only stages that every seed has and that are 20 seconds old.
ready = [set(p.stem for p in s.glob("*.pt") if time.time() - p.stat().st_mtime > 20) for s in seeds_of(RUN)]
stages = sorted(set.intersection(*ready))
todo = [stages[-1], stages[len(stages) // 2], stages[0]] if not rows and not PART1.exists() else [stages[-1]]
for stage in dict.fromkeys(sys.argv[2:] + todo):
    if stage not in rows:
        rows[stage] = test(stage)
        KEPT.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(stage, f"{time.time() - started:.0f}s", json.dumps(rows[stage]), flush=True)

# Generation 1 and the bot are nearly always beaten by now, so a later version of itself is the harder ruler.
# After the first 12 billion decisions the older versions live in champion_part1.
HOME = PART1 if PART1.exists() else RUN
harder = load(HOME, "cpu", RULER) if all((s / f"{RULER}.pt").exists() for s in seeds_of(HOME)) else None
for stage in rows:
    if harder and "ruler" not in rows[stage]:
        g = len(harder.weights[0])
        pairs = [(a, b) for a in range(g) for b in range(g)]
        net = load(RUN, "cpu", stage)
        rows[stage]["ruler"] = share(contest(net.pick([a for a, _ in pairs]), harder.pick([b for _, b in pairs]), g * g, matches, "cpu", seed=63))
        print(stage, "against version", RULER, json.dumps(rows[stage]["ruler"]), flush=True)
KEPT.write_text(json.dumps(rows, indent=1), encoding="utf-8")

points = [(int(s) / 1000 * total / 1e9, r) for s, r in rows.items()]
if (PART1 / "progress.json").exists():
    before = json.loads((PART1 / "run.json").read_text(encoding="utf-8"))["fixed"]["decisions"]
    points += [(int(s) / 1000 * before / 1e9, r) for s, r in json.loads((PART1 / "progress.json").read_text(encoding="utf-8")).items() if "ruler" in r]
points.sort(key=lambda p: p[0])
x = [a for a, _ in points]
lines = {"Scripted bot": [r["bot"]["rate"] for _, r in points], "Generation 1": [r["gen1"]["rate"] for _, r in points]}
if harder:
    lines["Itself at 45%"] = [r["ruler"]["rate"] for _, r in points]
number = len(list((ROOT / "progress").glob("champion_*.png"))) + 1
out = ROOT / "progress" / f"champion_{number:02}.png"
save(line_chart("Champion win rate", "Against the scripted bot, generation 1 and its own version at 45%. A draw counts as half.", x, lines, ("billion decisions of training", ""), 1.0), out)
print(out)
