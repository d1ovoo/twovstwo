"""One long training for the strongest player possible. It keeps improving and can always continue.

  python scripts/champion.py train 1.0      train until 1.0 more hour has passed (a STOP file in runs/champion ends it sooner)
  python scripts/champion.py measure        how strong about 25 of the saved versions are

It has far more practice than a generation, so it is never compared with the coach's changes.
"""

import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from football.arena import contest, summary  # noqa: E402
from football.learn import Fixed, Recipe, Trainer  # noqa: E402
from football.players import Bot  # noqa: E402
from football.report import load, seeds_of, write  # noqa: E402

OUT = ROOT / "runs" / "champion"
SETTINGS = ROOT / "coach" / "champion.json"
SAVE_AT = tuple(n / 200 for n in range(201))  # every half percent of the whole budget


def say(text: str, **_: object) -> None:
    print(f"{datetime.now():%H:%M:%S} {text}", flush=True)


def train(hours: float, out: Path = OUT) -> None:
    about = json.loads(SETTINGS.read_text(encoding="utf-8"))
    t = Trainer(Recipe(**about["recipe"]), Fixed(**about["fixed"]), about["seeds"], out)
    out.mkdir(parents=True, exist_ok=True)
    clock = threading.Timer(hours * 3600, lambda: (out / "STOP").touch())
    clock.daemon = True
    clock.start()
    t.train(report_every=60, say=say, save_at=SAVE_AT, keep_going=True)
    clock.cancel()
    say(f"{t.done_updates * t.per_update / 1e9:.2f} billion decisions per player so far, {t.done_updates * t.per_update * t.g / max(t.seconds, 1) / 1e6:.2f}M decisions/s together")


def won(result: dict) -> list[float]:
    """Share of matches really won, without counting draws as half."""
    return (result["score"][..., 0] > result["score"][..., 1]).float().mean(-1).tolist()


def measure(out: Path = OUT, matches: int = 600) -> None:
    fixed = json.loads((out / "run.json").read_text(encoding="utf-8"))["fixed"]
    stages = sorted(p.stem for p in seeds_of(out)[0].glob("*.pt"))
    stages = sorted({*stages[:: max(1, len(stages) // 25)], stages[-1]})
    first, dev = load(ROOT / "runs" / "gen1", "cuda:0"), "cuda:0"
    g, k = len(seeds_of(out)), len(first.weights[0])
    rows, before = [], None
    for stage in stages:
        net = load(out, dev, stage)
        pairs = [(a, b) for a in range(g) for b in range(k)]
        v_first = contest(net.pick([a for a, _ in pairs]), first.pick([b for _, b in pairs]), g * k, matches, dev, seed=51)
        v_bot = contest(net, Bot(), g, matches, dev, seed=52)
        v_sharp = contest(net.pick([a for a, _ in pairs]).sharp(), first.pick([b for _, b in pairs]), g * k, matches, dev, seed=51)
        own = contest(net, net.pick(list(range(g))), g, matches, dev, seed=53)
        play = [summary(s) for s in own["stats"]]
        mean = lambda v: sum(v) / len(v)  # noqa: E731
        row = {"stage": stage, "decisions": int(stage) / 1000 * fixed["decisions"],
               "gen1": mean(v_first["win"].tolist()), "gen1_won": mean(won(v_first)),
               "gen1_by_seed": v_first["win"].reshape(g, k).mean(1).tolist(),
               "sharp": mean(v_sharp["win"].tolist()), "sharp_won": mean(won(v_sharp)),  # as it plays against people
               "bot": mean(v_bot["win"].tolist()), "bot_won": mean(won(v_bot)),
               "before": mean(contest(net, before, g, matches, dev, seed=54)["win"].tolist()) if before else None,
               **{n: mean([p[f"{n}_per_match"] for p in play]) for n in ("goals", "passes", "restart_passes", "assists")}}  # fmt: skip
        rows.append(row)
        before = net
        old = "-" if row["before"] is None else f"{row['before']:.0%}"
        say(f"{row['decisions'] / 1e9:5.2f}B  v gen1 {row['gen1']:.0%} (won {row['gen1_won']:.0%}, sharp {row['sharp_won']:.0%})  v version before {old}  v bot {row['bot']:.0%} (won {row['bot_won']:.0%})  goals {row['goals']:.2f}  passes {row['passes']:.2f}")
    write(out / "measured.json", rows)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["train", hours]:
            train(float(hours))
        case ["measure"]:
            measure()
        case _:
            raise SystemExit(__doc__)
