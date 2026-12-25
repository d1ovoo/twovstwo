"""The coach's steps. Every change is one JSON file in coach/ with a reason and a prediction written first.

  python scripts/coach.py first                 train and measure generation 1 from coach/gen1.json
  python scripts/coach.py try coach/a01.json    screen one change, and test it fully if it is promising
  python scripts/coach.py results               rebuild the dashboard's data
"""

import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from football.learn import Fixed, Recipe, Trainer  # noqa: E402
from football.report import judge, load, measure, milestones, screen, spread, versus, write  # noqa: E402

RUNS, COACH = ROOT / "runs", ROOT / "coach"
LOG = COACH / "log.json"
FIXED = Fixed(**json.loads((COACH / "fixed.json").read_text(encoding="utf-8")))


def say(text: str, **_: object) -> None:
    print(f"{datetime.now():%H:%M:%S} {text}", flush=True)


def log() -> list[dict]:
    return json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []


def generations() -> list[Path]:
    return sorted(RUNS.glob("gen*"), key=lambda p: int(p.name[3:]))


def others_on_gpu() -> int:
    """Load from other programs, looked at while this one does nothing."""
    loads = []
    for _ in range(5):
        answer = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        loads.append(int(answer.stdout.split()[0]))
        time.sleep(0.4)
    return sorted(loads)[2]


def train(recipe: dict, out: Path, seeds: list[int], stop_at: float = 1.0) -> float:
    if out.exists() and not (out / "state.pt").exists():
        raise SystemExit(f"{out} already exists")
    say(f"training {out.name}, seeds {seeds}, {stop_at:.0%} of the budget; other GPU load {others_on_gpu()}%")
    t = Trainer(Recipe(**recipe), FIXED, seeds, out)
    if not t.train(stop_at, report_every=30, say=say):
        raise SystemExit(0)
    say(f"trained in {t.seconds:.0f} s, {t.done_updates * t.per_update * t.g / t.seconds / 1e6:.2f}M decisions/s")
    return t.seconds


def finish(run: Path) -> None:
    a = time.perf_counter()
    write(run / "report.json", measure(run))
    write(run / "milestones.json", milestones(run))
    say(f"measured {run.name} in {time.perf_counter() - a:.0f} s")


def growth(names: list[str], won: dict[tuple[int, int], list[float]]) -> list[dict]:
    """How every generation does against the one before and against the first.

    `won[i, j]` holds the win rate of each player of generation i against generation j.
    """
    def against(i: int, j: int) -> dict:
        return {"name": names[j], **spread(won[i, j])}
    return [{"name": n, "previous": against(i, i - 1) if i else None, "first": against(i, 0) if i else None} for i, n in enumerate(names)]


def results() -> None:
    gens = []
    for run in generations():
        about = json.loads((run / "run.json").read_text(encoding="utf-8"))
        gens.append({"name": run.name, "recipe": about["recipe"], "fixed": about["fixed"],
                     "report": json.loads((run / "report.json").read_text(encoding="utf-8")),
                     "milestones": json.loads((run / "milestones.json").read_text(encoding="utf-8"))})  # fmt: skip
    nets = [load(run, "cuda:0") for run in generations()]
    table = [[0.5] * len(nets) for _ in nets]
    won = {}
    for i in range(len(nets)):
        for j in range(i):
            rows = versus(nets[i], nets[j], "cuda:0", seed=41)
            table[i][j] = round(sum(map(sum, rows)) / sum(map(len, rows)), 4)
            table[j][i] = round(1 - table[i][j], 4)
            won[i, j] = [sum(row) / len(row) for row in rows]
    steps = growth([g["name"] for g in gens], won)
    for step in steps[1:]:
        say(f"{step['name']} wins {step['previous']['mean']:.1%} against {step['previous']['name']} (the one before) and {step['first']['mean']:.1%} against {step['first']['name']} (the first)")
    write(RUNS / "results.json", {"generations": gens, "growth": steps, "table": table, "coach": log(), "made": f"{datetime.now():%Y-%m-%d %H:%M}"})
    say("results are ready")


def first() -> None:
    recipe = json.loads((COACH / "gen1.json").read_text(encoding="utf-8"))["recipe"]
    train(recipe, RUNS / "gen1", [11, 12, 13])
    finish(RUNS / "gen1")
    results()


def attempt(path: Path) -> None:
    plan = json.loads(path.read_text(encoding="utf-8"))
    for needed in ("why", "prediction", "change"):
        if not plan.get(needed):
            raise SystemExit(f"{path.name} needs '{needed}' before it may run")
    if len(plan["change"]) != 1 and not plan.get("one_idea"):
        raise SystemExit("One change per attempt")
    current = generations()[-1]
    recipe = json.loads((current / "run.json").read_text(encoding="utf-8"))["recipe"] | plan["change"]
    Recipe(**recipe)
    number = len(log()) + 1
    entry = {"attempt": number, "name": path.stem, "against": current.name, "when": f"{datetime.now():%Y-%m-%d %H:%M}",
             **{k: plan[k] for k in ("why", "prediction", "change")}}  # fmt: skip
    trial = RUNS / f"try{number:02d}_screen"
    seconds = train(recipe, trial, [100 + number], stop_at=0.5)
    entry["screen"] = screen(trial, current)
    say(f"screen: wins {entry['screen']['win']:.1%} against {current.name} at half training")
    outcome = "rejected at the screen"
    if entry["screen"]["promising"]:
        full = RUNS / f"try{number:02d}_full"
        seconds += train(recipe, full, [1000 + 10 * number + k for k in (1, 2, 3)])
        entry["full"] = judge(full, current, generations()[:-1])
        say(f"full test: wins {entry['full']['win']:.1%}, seeds {entry['full']['each_seed']}, others {entry['full']['others']}")
        outcome = "rejected in the full test"
        if entry["full"]["accepted"]:
            new = RUNS / f"gen{int(current.name[3:]) + 1}"
            shutil.move(full, new)
            entry["became"], outcome = new.name, "accepted"
            finish(new)
    entry |= {"outcome": outcome, "training_seconds": round(seconds)}
    write(LOG, log() + [entry])
    say(f"attempt {number} ({path.stem}): {outcome}")
    results()


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["first"]:
            first()
        case ["try", *files] if files:
            for file in files:
                attempt(Path(file))
        case ["results"]:
            results()
        case _:
            raise SystemExit(__doc__)
