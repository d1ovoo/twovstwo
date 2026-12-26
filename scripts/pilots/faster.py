"""Does Rhino get better if its weights change more per update? Three copies, equally long trainings, different learning speeds.

  python scripts/pilots/faster.py train         every copy that isn't finished yet, one after the other
  python scripts/pilots/faster.py measure       all finished copies against Rhino, Lion and Tiger

Rhino ended at a learning speed of 1e-4. `same` stays there; the others start faster and come back down to 1e-4 at the end, because
fast changes leave a player rough. Everything else is as in Rhino's own training. runs/aims is only read.
A STOP file in the folder of the copy that is training ends it cleanly; the same command continues.
"""

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import elo  # noqa: E402
import football.game as game  # noqa: E402
from football.learn import Fixed, Recipe, Trainer  # noqa: E402
from football.players import Net  # noqa: E402

FROM, OUT = ROOT / "runs" / "aims", ROOT / "runs" / "faster"
SPEEDS = {"same": 1e-4, "faster": 4e-4, "fastest": 1e-3}
END, EXTRA = 1e-4, 600_000_000
MATCHES = 5000


def trainer(name: str, out: Path = OUT, extra: int = EXTRA) -> Trainer:
    about, run = json.loads((FROM / "run.json").read_text(encoding="utf-8")), out / name
    game.PHYSICS.update(json.loads((FROM / "rules.json").read_text(encoding="utf-8")))
    run.mkdir(parents=True, exist_ok=True)
    if not (run / "state.pt").exists():
        shutil.copyfile(FROM / "state.pt", run / "start.tmp")
        (run / "start.tmp").replace(run / "state.pt")
        shutil.copyfile(FROM / "rules.json", run / "rules.json")
    before = about["fixed"]["decisions"]
    begun = before / (before + extra)
    # The trainer moves in a straight line from `lr` at 0% to `lr_end` at 100%; this line passes through the wanted speed where Rhino ended.
    recipe = about["recipe"] | {"lr": (SPEEDS[name] - END * begun) / (1 - begun), "lr_end": END, "entropy": about["recipe"]["entropy_end"]}
    versions = round(about["fixed"]["versions"] / begun)  # older versions join the opponents as often as before
    return Trainer(Recipe(**recipe), Fixed(**about["fixed"] | {"decisions": before + extra, "versions": versions}), about["seeds"], run, "cuda:0")


def train() -> None:
    say = lambda text, **_: print(f"{datetime.now():%H:%M:%S} {text}", flush=True)  # noqa: E731
    for name in SPEEDS:
        if (OUT / name / "seed71" / "1000.pt").exists():
            continue
        say(f"--- {name}: learning speed {SPEEDS[name]:g} down to {END:g}")
        if not trainer(name).train(report_every=60, say=say, save_at=(1.0,), keep_going=True):
            return say("stopped")
    say("all done")


def measure() -> None:
    game.PHYSICS.update(game.DRIBBLING)
    torch.manual_seed(21)
    everybody, found = elo.ais(), {}
    fixed = {n: float(v) for n, v in json.loads(elo.OUT.read_text(encoding="utf-8"))["ratings"].items()}
    rivals = ["Rhino", "Lion", "Tiger"]
    for name in SPEEDS:
        files = [OUT / name / f"seed{s}" / "1000.pt" for s in (71, 72)]
        if not all(f.exists() for f in files):
            continue
        nets = [Net.load(f, elo.DEV).sharp() for f in files]
        sides = [(net, net, everybody[r][1][k]) for r in rivals for net in nets for k in (0, 1)]
        done, against = elo.batch(sides, MATCHES // 2, seed=4100), {}
        for n, r in enumerate(rivals):
            against[r] = [[a + b for a, b in zip(done[4 * n + 2 * s], done[4 * n + 2 * s + 1])] for s in (0, 1)]
            text = ", ".join(f"won {w / (w + d + l):.1%} lost {l / (w + d + l):.1%}" for w, d, l in against[r])
            print(f"{name:8} against {r:6} per network: {text}", flush=True)
        ratings = [round(elo.fit(["me"], [("me", r, g[s]) for r, g in against.items()], {r: fixed[r] for r in rivals})["me"]) for s in (0, 1)]
        print(f"{name:8} Elo {ratings}, Rhino {fixed['Rhino']:.0f}", flush=True)
        found[name] = {"speed": SPEEDS[name], "against": against, "elo_by_seed": ratings}
    (OUT / "measured.json").write_text(json.dumps(found, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"train": train, "measure": measure}.get(sys.argv[1] if len(sys.argv) == 2 else "", lambda: sys.exit(__doc__))()
