"""Pilot with other rules: python variant.py runs/x million "1,2" key=value ...  Saves the rules next to the run."""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
import football.game as game
from football.learn import Fixed, Recipe, Trainer
out, million, seeds = Path(sys.argv[1]), float(sys.argv[2]), [int(v) for v in sys.argv[3].split(",")]
pairs = dict(a.split("=") for a in sys.argv[4:])
rules = {k: float(v) for k, v in pairs.items() if k in game.PHYSICS}
recipe = {k: float(v) for k, v in pairs.items() if k not in game.PHYSICS}
game.PHYSICS.update(rules)
out.mkdir(parents=True, exist_ok=True)
(out / "rules.json").write_text(json.dumps(rules))
t = Trainer(Recipe(**recipe), Fixed(2, 2048, decisions=int(million * 1e6)), seeds, out)
t.train(report_every=30)
print(f"done in {t.seconds:.0f} s", flush=True)
