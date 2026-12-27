"""The finished player (runs/finish/1000) next to Griffin and Rhino, all in the same matches: Elo, results and style, in about a minute.

  python scripts/pilots/finish_check.py [SEED]
"""

import sys

from edit_weights import ROOT, SEEDS, Net, elo, original, rate, rivals, torch, weights  # also sets the rules

from football.arena import contest, summary  # noqa: E402

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 61
new, old, ai = [weights(ROOT / f"runs/finish/seed{s}/1000.pt") for s in SEEDS], list(original().values()), rivals(("Rhino", "Lion", "Tiger", "Cheetah", "Panther", "Rabbit"))
near = {n: ai[n] for n in ("Lion", "Tiger", "Cheetah")}  # neither Griffin nor Rhino, so that all three are rated by the same rivals
who = {"new": new, "Griffin": old, "Rhino": [n.weights for n in ai["Rhino"]]}
found = rate([w for nets in who.values() for w in nets], near, 1500, seed=seed)
for k, name in enumerate(who):
    a, b = found[2 * k : 2 * k + 2]
    print(f"{name:8} Elo of its two networks {a['elo']:.0f} {b['elo']:.0f}, mean {(a['elo'] + b['elo']) / 2:.0f}")
rows = {"Griffin": [Net(w).sharp() for w in old], "Rhino": ai["Rhino"], "Panther": ai["Panther"], "Rabbit": ai["Rabbit"]}
done = elo.batch([(Net(w).sharp(),) * 2 + (r[k],) for r in rows.values() for w in new for k in (0, 1)], 1500, seed=seed + 7)
for n, name in enumerate(rows):
    four = done[4 * n : 4 * n + 4]
    t = [sum(c) for c in zip(*four)]
    print(f"new v {name:8} won {t[0] / sum(t):.1%} drew {t[1] / sum(t):.1%} lost {t[2] / sum(t):.1%} | points by pairing {[round((r[0] + r[1] / 2) / sum(r), 2) for r in four]}")
torch.manual_seed(seed)
for name, nets in who.items():
    team = elo.stack([Net(w).sharp() for w in nets])
    x = summary(contest(team, team, 2, 2000, elo.DEV, seed=seed + 9)["stats"].flatten(0, 1))
    print(f"{name:8} against itself, per team:", {k: round(x[k], 2) for k in ("goals_per_match", "shots_per_match", "passes_per_match", "pass_success", "restarts_per_match", "both_chase_share", "teammate_distance")})
