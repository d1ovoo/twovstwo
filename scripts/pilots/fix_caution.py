"""Why does the champion play too safe, and what helps? Short trainings that all continue from the paused champion.

  python scripts/pilots/fix_caution.py train NAME       one of CHANGES, 2% of the champion's budget (about 10 minutes)
  python scripts/pilots/fix_caution.py compare NAME     tests it on the processor against fixed opponents

Never writes in runs/champion.
"""

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
if sys.argv[1] == "compare":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch  # noqa: E402

from football.learn import Fixed, Recipe, Trainer  # noqa: E402

CHAMPION = ROOT / "runs" / "champion"
CHANGES = {"same": {}, "concede": {"concede": 0.5}, "weaker": {"old_share": 0.5}}
LENGTH = 0.02


def rescale(state: dict, about: dict, recipe: dict) -> dict:
    """Matches against old versions give fewer decisions to learn from, so an update counts for less of the budget.

    The count of updates is changed to match, otherwise the run would jump back in its schedule.
    """
    def updates(r: dict) -> int:
        f = about["fixed"]
        n_old = int(f["matches"] * r["old_share"]) // 4 * 4
        return f["decisions"] // ((f["matches"] * 2 * f["per_team"] - n_old * f["per_team"]) * f["horizon"])

    state["done"] = round(state["done"] / updates(about["recipe"]) * updates(recipe))
    return state


def train(name: str) -> None:
    about = json.loads((CHAMPION / "run.json").read_text(encoding="utf-8"))
    recipe = about["recipe"] | CHANGES[name]
    out = ROOT / "runs" / f"fix_{name}"
    out.mkdir(parents=True)
    shutil.copy(CHAMPION / "state.pt", out / "state.pt")
    state = rescale(torch.load(out / "state.pt", weights_only=True), about, recipe)
    torch.save(state, out / "state.pt")
    t = Trainer(Recipe(**recipe), Fixed(**about["fixed"]), about["seeds"], out)
    start = state["done"] / t.updates
    say = lambda text, **_: print(f"{datetime.now():%H:%M:%S} {name:8} {text}", flush=True)  # noqa: E731
    say(f"from {start:.2%}, {t.updates} updates in the whole budget")
    t.train(stop_at=start + LENGTH, report_every=60, say=say, save_at=(start + LENGTH / 2, start + LENGTH), keep_going=True)
    say("done")


def compare(name: str) -> None:
    torch.set_num_threads(3)
    from football.arena import contest, summary
    from football.players import Bot
    from football.report import load

    run = CHAMPION if name in ("before", "0120") else ROOT / "runs" / f"fix_{name}"
    stage = "0120" if name == "0120" else max(p.stem for p in (run / "seed71").glob("*.pt"))
    mine = load(run, "cpu", stage).pick([0, 0, 0, 1, 1, 1])
    old = lambda s: load(CHAMPION, "cpu", s).pick([0, 1, 0, 1, 0, 1])  # noqa: E731
    rivals = {"gen1": load(ROOT / "runs" / "gen1", "cpu").pick([0, 1, 2] * 2), "0060": old("0060"), "0120": old("0120"), "bot": Bot()}
    for sharp in (True, False):
        me = mine.sharp() if sharp else mine
        for rival, them in rivals.items():
            r = contest(me, them, 6, 400, "cpu", seed=101)
            gap = r["score"][..., 0] - r["score"][..., 1]
            won, plays = (gap > 0).float().mean(1), [summary(s) for s in r["stats"]]
            print(json.dumps({"name": name, "stage": stage, "sharp": sharp, "rival": rival, "won": round(won.mean().item(), 3),
                              "by_seed": [round(won[:3].mean().item(), 3), round(won[3:].mean().item(), 3)], "lost": round((gap < 0).float().mean().item(), 3),
                              **{k: round(sum(p[f"{k}_per_match"] for p in plays) / 6, 2) for k in ("goals", "conceded", "shots", "passes")}}), flush=True)  # fmt: skip


{"train": train, "compare": compare}[sys.argv[1]](sys.argv[2])
