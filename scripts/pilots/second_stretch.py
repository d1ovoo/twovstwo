"""The champion's second 12 billion decisions: learning speed restored, and maybe more varied opponents.

  python scripts/pilots/second_stretch.py train NAME      a short test (one of CHANGES) from the end of the first stretch
  python scripts/pilots/second_stretch.py compare NAME    tests it on the processor; `start` is the end of the first stretch
  python scripts/pilots/second_stretch.py adopt NAME      makes it the champion; the first stretch moves to runs/champion_part1

Generation 1, the bot and runs/fix_weaker are never training opponents, so they show how it does against strangers.
"""

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
if sys.argv[1] == "compare" or os.environ.get("STRETCH_DEVICE") == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch  # noqa: E402

from football.learn import Fixed, Recipe, Trainer  # noqa: E402
from football.players import Net  # noqa: E402

RUNS = ROOT / "runs"
CHAMPION = Path(os.environ.get("STRETCH_FROM", RUNS / "champion"))
OUT = Path(os.environ.get("STRETCH_OUT", RUNS))
LENGTH = float(os.environ.get("STRETCH_LENGTH", 0.015))  # of 24 billion: 360 million decisions per player
DEVICE = os.environ.get("STRETCH_DEVICE", "cuda:0")  # "cpu" for a rehearsal
CHANGES = {"same": {}, "varied": {"old_share": 0.5}}
LONGER = {"decisions": 24_000_000_000, "versions": 480}  # twice the budget, old versions kept as often as before


def updates(recipe: dict, fixed: dict) -> int:
    n_old = int(fixed["matches"] * recipe["old_share"]) // 4 * 4
    return fixed["decisions"] // ((fixed["matches"] * 2 * fixed["per_team"] - n_old * fixed["per_team"]) * fixed["horizon"])


def widen(weights: list[torch.Tensor], width: int) -> list[torch.Tensor]:
    """The same player in a wider network. The extra units are always zero."""
    out = []
    for n, w in enumerate(weights):
        rows = w.shape[1] if n % 2 or n == 0 else width
        columns = w.shape[2] if n >= len(weights) - 2 else width
        big = torch.zeros(w.shape[0], rows, columns)
        big[:, : w.shape[1], : w.shape[2]] = w
        out.append(big)
    return out


def guests(width: int) -> list[list[torch.Tensor]]:
    """Players who learned separately, with other training settings but the same rules. Two at a time, one per champion."""
    files = [p for run in ("try01_full", "try02_full", "try03_full", "try04_full", "try05_full", "try01_screen", "try02_screen", "try03_screen", "try04_screen", "try05_screen", "fix_same")
             for s in sorted((RUNS / run).glob("seed*")) for p in [max(s.glob("*.pt"), default=None)] if p]  # fmt: skip
    found = [widen(Net.load(p).weights, width) for p in files]
    found = found[: len(found) // 2 * 2]
    print(f"{len(found)} guests: {[f'{p.parent.parent.name}/{p.parent.name}/{p.stem}' for p in files[: len(found)]]}", flush=True)
    return [[torch.cat([a, b]) for a, b in zip(found[n], found[n + 1])] for n in range(0, len(found), 2)]


def train(name: str) -> None:
    about = json.loads((CHAMPION / "run.json").read_text(encoding="utf-8"))
    recipe, fixed = about["recipe"] | CHANGES[name], about["fixed"] | LONGER
    out = OUT / f"stretch_{name}"
    out.mkdir(parents=True)
    state = torch.load(CHAMPION / "state.pt", weights_only=True, map_location="cpu")
    share = state["done"] / updates(about["recipe"], about["fixed"]) * about["fixed"]["decisions"] / fixed["decisions"]
    state["done"] = round(share * updates(recipe, fixed))
    if name == "varied":
        new, old = guests(fixed["width"]), state["old"]
        # Guests take the places of the first, weakest quarter, repeated so that they are met in a quarter of those matches.
        new = [new[k % len(new)] for k in range(len(old) // 4)]
        state["old"] = new + old[len(new) :]
    torch.save(state, out / "state.pt")
    t = Trainer(Recipe(**recipe), Fixed(**fixed), about["seeds"], out, DEVICE)
    assert t.updates == updates(recipe, fixed)
    say = lambda text, **_: print(f"{datetime.now():%H:%M:%S} {name:7} {text}", flush=True)  # noqa: E731
    start = state["done"] / t.updates
    say(f"from {start:.2%} of {fixed['decisions'] / 1e9:.0f} billion, {len(state['old'])} opponents, learning speed {recipe['lr'] + (recipe['lr_end'] - recipe['lr']) * start:.1e}")
    t.train(stop_at=start + LENGTH, report_every=60, say=say, save_at=(start + LENGTH,), keep_going=True)
    say("done")


def compare(name: str) -> None:
    torch.set_num_threads(3)
    from football.arena import contest, summary
    from football.players import Bot
    from football.report import load

    newest = lambda run: load(run, "cpu", max(p.stem for p in (run / "seed71").glob("*.pt")))  # noqa: E731
    mine = (newest(CHAMPION) if name == "start" else newest(OUT / f"stretch_{name}")).pick([0, 0, 0, 1, 1, 1])
    rivals = {"gen1": load(RUNS / "gen1", "cpu").pick([0, 1, 2] * 2), "fix_weaker": newest(RUNS / "fix_weaker").pick([0, 1, 0] * 2),
              "start": newest(CHAMPION).pick([0, 1, 0, 1, 0, 1]), "bot": Bot()}  # fmt: skip
    for sharp in (True, False):
        me = mine.sharp() if sharp else mine
        for rival, them in rivals.items():
            them = them.sharp() if sharp and rival == "start" else them
            r = contest(me, them, 6, 400, "cpu", seed=141)
            gap, plays = r["score"][..., 0] - r["score"][..., 1], [summary(s) for s in r["stats"]]
            won = (gap > 0).float().mean(1)
            print(json.dumps({"name": name, "sharp": sharp, "rival": rival, "won": round(won.mean().item(), 3), "by_seed": [round(won[:3].mean().item(), 3), round(won[3:].mean().item(), 3)],
                              "lost": round((gap < 0).float().mean().item(), 3), **{k: round(sum(p[f"{k}_per_match"] for p in plays) / 6, 2) for k in ("goals", "conceded", "shots", "passes")}}), flush=True)  # fmt: skip


def adopt(name: str) -> None:
    """Nothing is deleted: the first stretch keeps all its files in its own folder."""
    chosen, first = OUT / f"stretch_{name}", CHAMPION.with_name("champion_part1")
    assert (chosen / "state.pt").exists() and not first.exists()
    first.mkdir()
    for file in CHAMPION.glob("*.*"):
        shutil.copy(file, first / file.name)
    settings = ROOT / "coach" / "champion.json"
    if CHAMPION == RUNS / "champion":
        shutil.copy(settings, first / "champion_settings.json")
        about, new = json.loads(settings.read_text(encoding="utf-8")), json.loads((chosen / "run.json").read_text(encoding="utf-8"))
        about["recipe"], about["fixed"] = new["recipe"], new["fixed"]
        settings.write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")
    for old in [*CHAMPION.glob("seed*"), CHAMPION / "measured.json", CHAMPION / "progress.json"]:
        if old.exists():
            old.replace(first / old.name)
    for seed in chosen.glob("seed*"):
        shutil.copytree(seed, CHAMPION / seed.name)
    shutil.copy(chosen / "run.json", CHAMPION / "run.json")
    shutil.copy(chosen / "state.pt", CHAMPION / "state.tmp")
    (CHAMPION / "state.tmp").replace(CHAMPION / "state.pt")
    print(f"the champion continues from stretch_{name}")


{"train": train, "compare": compare, "adopt": adopt}[sys.argv[1]](sys.argv[2])
