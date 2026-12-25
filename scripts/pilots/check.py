"""Quick look at every saved stage of a run: python check.py runs/pilotC [matches]"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, ".")
import torch
import json, football.game as rules_of
if (Path(sys.argv[1]) / "rules.json").exists(): rules_of.PHYSICS.update(json.loads((Path(sys.argv[1]) / "rules.json").read_text()))
from football.arena import contest, summary
from football.players import Bot, Net
from football.report import load, seeds_of
run = Path(sys.argv[1]); matches = int(sys.argv[2]) if len(sys.argv) > 2 else 300
a = time.perf_counter()
stages = sorted(p.stem for p in seeds_of(run)[0].glob("*.pt")); g = len(seeds_of(run))
nets = Net.join([load(run, "cuda:0", s) for s in stages]); n = len(stages) * g
own = contest(nets, nets.pick(list(range(n))), n, matches, "cuda:0", seed=21)["stats"]
bot = contest(nets, Bot(), n, matches, "cuda:0", seed=23)["win"].reshape(len(stages), g)
keys = "goals_per_match shots_per_match pass_attempts_per_match passes_per_match intercepted_per_match assists_per_match both_chase_share teammate_distance attack_cover_per_match restarts_per_match restart_passes_per_match".split()
print("stage  bot " + " ".join(k.replace("_per_match","").replace("_share","")[:11].rjust(11) for k in keys) + "  passes by seed / matches with a pass, assist")
rows = {}
for i, s in enumerate(stages):
    r = [summary(own[i * g + k]) for k in range(g)]
    m = {k: sum(x[k] for x in r) / g for k in keys}; rows[s] = m
    w = lambda e: sum(x["matches_with"][e] for x in r) / g
    m |= {"bot": bot[i].mean().item(), "with_pass": w("completed"), "with_assist": w("assists")}
    print(s, f"{bot[i].mean().item():.2f}", " ".join(f"{m[k]:11.3f}" for k in keys), [round(x["passes_per_match"], 2) for x in r], f"{w('completed'):.2f} {w('assists'):.3f}")
print(f"{time.perf_counter() - a:.0f} s")
Path(sys.argv[0]).with_name(run.name + ".json").write_text(json.dumps(rows))
