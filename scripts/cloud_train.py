"""Continues the long training on somebody else's graphics card, such as Kaggle's. Started by the notebook that scripts/cloud_pack.py makes.

  python cloud_train.py INPUT OUTPUT [--hours 8.5] [--device cuda:0]

It looks through INPUT for the save (state.pt) that has trained the longest, goes on from there, and keeps everything new in OUTPUT. Before the
time is up it saves and ends by itself; the next run needs OUTPUT of this one among its inputs. At the end it plays Hydra and Griffin.
"""

import argparse
import json
import shutil
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "football").exists() else HERE.parent))
import torch  # noqa: E402


def say(text: str, **_) -> None:
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def newest(place: Path) -> Path:
    """The save with the most training. A file that cannot be read, from a run that was cut off, is passed over."""
    best = (-1, None)
    for file in place.rglob("state.pt"):
        if not (file.parent / "run.json").exists():
            continue
        try:
            done = torch.load(file, map_location="cpu", weights_only=True, mmap=True)["done"]
        except Exception as problem:  # noqa: BLE001
            say(f"passed over {file}: {problem}")
            continue
        best = max(best, (done, file), key=lambda b: b[0])
    if best[1] is None:
        raise SystemExit("No save found. Is the dataset added as an input of this notebook?")
    return best[1]


def quicker(trainer, tries: int = 4) -> bool:
    """Whether 16-bit numbers are the quicker way on this card; older ones only imitate them. What this learns is thrown away afterwards."""
    took = {}
    for fast in (True, False):
        trainer.fast = fast
        for n in range(tries + 1):
            if n == 1:
                torch.cuda.synchronize()
                begin = time.perf_counter()
            trainer.update(trainer.collect(0.0), 0.0, 0.0)
        torch.cuda.synchronize()
        took[fast] = (time.perf_counter() - begin) / tries
    say(f"one learning step: {took[True]:.2f} s with 16-bit numbers, {took[False]:.2f} s without")
    return took[True] < took[False]


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("input", type=Path)
    ask.add_argument("output", type=Path)
    ask.add_argument("--hours", type=float, default=8.5)
    ask.add_argument("--device", default="cuda:0")
    ask.add_argument("--matches", type=int, default=1000)
    a = ask.parse_args()
    begin = time.time()
    if a.device.startswith("cuda"):
        try:
            torch.ones(8, device=a.device).sum().item()
        except Exception as problem:  # noqa: BLE001
            raise SystemExit(f"This graphics card can't be used ({problem}). In the notebook's settings, choose the accelerator GPU T4 x2.")
        say(f"card: {torch.cuda.get_device_name(a.device)}")

    import football.game as game
    from football.arena import contest
    from football.learn import Fixed, Recipe, Trainer
    from football.players import Net

    start = newest(a.input)
    a.output.mkdir(parents=True, exist_ok=True)
    for name in ("state.pt", "run.json", "rules.json"):
        shutil.copyfile(start.parent / name, a.output / name)
    # Versions saved by earlier runs come along, so the last output always holds all of them.
    for file in start.parent.glob("seed*/*.pt"):
        (a.output / file.parent.name).mkdir(exist_ok=True)
        shutil.copyfile(file, a.output / file.parent.name / file.name)
    game.PHYSICS.update(json.loads((a.output / "rules.json").read_text(encoding="utf-8")))
    about = json.loads((a.output / "run.json").read_text(encoding="utf-8"))
    t = Trainer(Recipe(**about["recipe"]), Fixed(**about["fixed"]), about["seeds"], a.output, a.device)
    t.resume()
    went_in, total = t.done_updates / t.updates, about["fixed"]["decisions"]
    say(f"going on from {start}: {went_in:.2%} of {total / 1e9:.1f} billion decisions")
    if went_in < 1:
        if a.device.startswith("cuda"):
            t.fast = quicker(t)  # `train` reads the save again, so nothing of the test stays
        stop, over = a.output / "STOP", threading.Event()

        def clock() -> None:
            while not over.wait(5):
                if time.time() - begin > a.hours * 3600:
                    stop.touch()  # again each time, because a training that is just starting clears old STOP files

        threading.Thread(target=clock, daemon=True).start()
        each = 600_000_000 / total
        done = t.train(report_every=120, say=say, save_at=tuple(1 - each * k for k in range(30, 0, -1)) + (1.0,), keep_going=True)
        over.set()
        stop.unlink(missing_ok=True)
        now = t.done_updates / t.updates
        speed = (now - went_in) / (time.time() - begin) * 3600
        say(f"now at {now:.2%}. " + ("The long training is finished." if done else f"About {(1 - now) / speed:.1f} more hours on this card: run it again with this output as input."))

    torch.manual_seed(1)
    net = t.snapshot().sharp()
    twice = lambda n: Net([w.repeat_interleave(2, 0) for w in n.weights], chance=n.chance)  # noqa: E731
    crossed = lambda n: Net([w.repeat(2, 1, 1) for w in n.weights], chance=n.chance)  # noqa: E731
    for name in ("hydra", "griffin"):
        files = sorted((HERE / "rivals").glob(f"{name}-*.pt"))
        if len(files) == 2:
            rival = Net.join([Net.load(f, a.device) for f in files]).sharp()
            gap = contest(twice(net), crossed(rival), 4, a.matches, a.device, seed=7)["score"].diff(dim=-1)
            say(f"against {name.title()}: won {(gap < 0).float().mean():.0%}, drew {(gap == 0).float().mean():.0%}, lost {(gap > 0).float().mean():.0%}")


if __name__ == "__main__":
    main()
