"""The dribbling rules (DRIBBLING in football/game.py): training from the newest players, and what came of it.

  python scripts/pilots/dribble.py train SHARE      up to SHARE of 24 billion decisions beyond the end of runs/stretch_varied; 0.015 is 15 minutes
  python scripts/pilots/dribble.py measure PART     PART is tight, matches, duels, rivals or stages; run them side by side

  python scripts/pilots/dribble.py begin RUN       starts DRIBBLE_OUT from the newest state of RUN, for rules with a wait between quick moves

DRIBBLE_OUT names another run folder; a rules.json in it sets that run's rules.
A STOP file in the run folder ends the training cleanly. The same command continues it, and a larger SHARE makes it longer.
"""

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import football.game as game  # noqa: E402
from football.arena import Slots, contest, exam_scene, summary  # noqa: E402
from football.learn import Fixed, Recipe, Trainer  # noqa: E402
from football.players import MOVES, Bot, Net, has_aims, with_aims, with_quick_move, with_waits  # noqa: E402

RUNS = ROOT / "runs"
FROM, OUT = RUNS / "stretch_varied", Path(os.environ.get("DRIBBLE_OUT", RUNS / "aims"))
DEV = "cuda:0"
ORIGINAL = dict(game.PHYSICS)
# Half of the random training starts: crowded on the ball, teammate free. No reward for passing or standing free.
# A ball played over a side line costs 0.05 goals (taught). Without that it is the safest way out: scripts/pilots/kicked_out.py.
PRACTICE = {"crowd": 0.5, "side_out": 0.05}
NEW = json.loads((OUT / "rules.json").read_text(encoding="utf-8")) if (OUT / "rules.json").exists() else dict(game.DRIBBLING)  # a run keeps its rules


def rules(new: bool) -> None:
    game.PHYSICS.update(ORIGINAL | (NEW if new else {}))


def fourth_choice(state: dict) -> dict:
    """The saved training with a fourth kick choice for every player. Learners try it now and then, old opponents never do."""
    actor = len(state["weights"]) // 2
    state["weights"] = with_quick_move(state["weights"][:actor], 0.05) + state["weights"][actor:]
    state["old"] = [with_quick_move(net, 1e-9) for net in state["old"]]
    for n in (actor - 2, actor - 1):
        for name in ("exp_avg", "exp_avg_sq"):
            known = state["optimizer"]["state"][n][name]
            state["optimizer"]["state"][n][name] = torch.cat([known, torch.zeros_like(known[..., :1])], -1)
    return state


def seeing_waits(state: dict) -> dict:
    """The saved training for players who also see everybody's wait for the next quick move. They start out playing exactly as before."""
    actor = len(state["weights"]) // 2
    state["weights"] = with_waits(state["weights"][:actor]) + with_waits(state["weights"][actor:])
    state["old"] = [with_waits(net) for net in state["old"]]
    for n in (0, actor):
        for name in ("exp_avg", "exp_avg_sq"):
            known = state["optimizer"]["state"][n][name]
            state["optimizer"]["state"][n][name] = torch.cat([known, torch.zeros_like(known[:, : game.WAITS])], 1)
    return state


def aiming(state: dict) -> dict:
    """The saved training for players with a direction of their own for kicking and for the quick move. scripts/pilots/boxed_in.py shows why."""
    actor = len(state["weights"]) // 2
    state["weights"] = with_aims(state["weights"][:actor], 0.5) + state["weights"][actor:]
    state["old"] = [with_aims(net) for net in state["old"]]
    for n in (actor - 2, actor - 1):
        for name in ("exp_avg", "exp_avg_sq"):
            known = state["optimizer"]["state"][n][name]
            state["optimizer"]["state"][n][name] = torch.cat([known, torch.zeros_like(known[..., :MOVES]), torch.zeros_like(known[..., :MOVES])], -1)
    return state


def begin(run: Path) -> None:
    assert not (OUT / "state.pt").exists(), f"{OUT} has already begun"
    assert NEW.get("quick_wait", 0) > 0, "put the rules into rules.json first"
    torch.save(aiming(seeing_waits(torch.load(run / "state.pt", weights_only=True, map_location="cpu"))), OUT / "state.pt")
    print(f"{OUT} starts from {run}")


def train(length: float) -> None:
    about = json.loads((FROM / "run.json").read_text(encoding="utf-8"))
    rules(True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rules.json").write_text(json.dumps(NEW), encoding="utf-8")
    first = torch.load(FROM / "state.pt", weights_only=True, map_location="cpu")
    start = first["done"]
    if not (OUT / "state.pt").exists():
        torch.save(fourth_choice(first), OUT / "state.pt")
    weights = torch.load(OUT / "state.pt", weights_only=True, map_location="cpu")["weights"]
    aims = has_aims(weights[len(weights) // 2 - 1])
    t = Trainer(Recipe(**about["recipe"] | PRACTICE), Fixed(**about["fixed"] | {"aims": aims}), about["seeds"], OUT, DEV)
    assert all(abs(getattr(t.game.world, name) - value) < 1e-6 for name, value in NEW.items())
    start /= t.updates
    say = lambda text, **_: print(f"{datetime.now():%H:%M:%S} {text}", flush=True)  # noqa: E731
    say(f"up to {start + length:.2%} of the budget, rules {NEW}")
    t.train(stop_at=start + length, report_every=60, say=say, save_at=tuple(start + 0.005 * k for k in range(1, round(length / 0.005) + 1)) or (start + length,), keep_going=True)
    say("done")


def newest(run: Path) -> Net:
    return Net.join([Net.load(max(s.glob("*.pt")), DEV) for s in sorted(run.glob("seed*"))]).sharp()


def past(now: dict, timer: torch.Tensor) -> torch.Tensor:
    """Dribbles past an opponent in this decision, per match and player.

    It counts if the player had the ball under control with that opponent within 2.5 m between them and the goal, and within
    1.5 s has it in reach with the opponent behind the ball, while nobody else controlled it. `timer` is match x player x opponent.
    """
    pos, ball, dev = now["pos"], now["ball"], now["pos"].device
    side = torch.tensor([1.0, 1.0, -1.0, -1.0], device=dev)
    foes = pos[:, [[2, 3], [2, 3], [0, 1], [0, 1]]]
    ahead = (foes[..., 0] - ball[:, None, None, 0]) * side[None, :, None]
    has = ((pos - ball[:, None]).norm(dim=-1) <= game.PHYSICS["reach"])[..., None]
    mine = (now["holder"][:, None] == torch.arange(4, device=dev))[..., None]
    fresh = ((now["over"] == 0) & (now["out"] == 0) & (now["piece"] == 0))[:, None, None]
    timer.copy_(torch.where(mine & fresh, (timer - 1).clamp(min=0), 0))
    done = (timer > 0) & has & (ahead < -0.3)
    timer.masked_fill_(done, 0)
    facing = mine & fresh & has & (ahead > 0.3) & ((foes - pos[:, :, None]).norm(dim=-1) < 2.5)
    timer.masked_fill_(facing, 15)
    return done.sum(-1)


def quick_moves(now: dict, kick: torch.Tensor) -> torch.Tensor:
    return ((now["used"][:, None] >> torch.arange(4, device=kick.device)) & 1).bool() & (kick == game.QUICK)


def watch(a, b, matches: int = 1000, seed: int = 31) -> dict[str, float]:
    """Full matches of a against b. How lively they are, and how often a's team dribbles past somebody or makes a quick move."""
    n = 2 * matches
    g = game.Game(n, 2, DEV, seed=seed)
    act = Slots([a, a, b, b], 2)
    timer = torch.zeros(n, 4, 2, dtype=torch.long, device=DEV)
    dribbles, quick, turns, running = (torch.zeros((), device=DEV) for _ in range(4))
    before = torch.full((n,), -1, device=DEV)
    for _ in range(game.MATCH):
        move, kick = act(g.see())
        g.step(move, kick)
        now = g.now
        dribbles += past(now, timer)[:, :2].sum()
        quick += quick_moves(now, kick)[:, :2].sum()
        team = torch.where(now["holder"] >= 0, now["holder"] // 2, before)
        turns += ((team != before) & (before >= 0)).sum()
        running += (now["piece"] == 0).sum()
        before = team.clone()
    s, score = summary(g.now["stats"]), g.now["score"]
    return {"won": (score[:, 0] > score[:, 1]).float().mean().item(), "lost": (score[:, 0] < score[:, 1]).float().mean().item(),
            "dribbles_past": dribbles.item() / n, "quick_moves": quick.item() / n, "ball_changes_team": turns.item() / n, "open_play": running.item() / n / game.MATCH,
            **{k: s[f"{k}_per_match"] for k in ("goals", "conceded", "shots", "passes", "restarts")}}  # fmt: skip


def duel(a, b, n: int = 1500) -> dict[str, float]:
    """Player 0 of a with the ball against one defender of b; the others are parked."""
    pos, ball = exam_scene("beat one defender", n, torch.Generator().manual_seed(7))
    g = game.Game(2 * n, 2, DEV, seed=3)
    g.place(pos.repeat(2, 1, 1), ball.repeat(2, 1))
    act, parked = Slots([a, a, b, b], 2), torch.tensor([False, True, False, True], device=DEV)
    timer = torch.zeros(2 * n, 4, 2, dtype=torch.long, device=DEV)
    goal, beat, end = (torch.zeros(2 * n, dtype=torch.bool, device=DEV) for _ in range(3))
    for _ in range(100):
        move, kick = act(g.see())
        g.step(move.masked_fill(parked, 0), kick.masked_fill(parked, 0), tick=False)
        now = g.now
        timer[:, :, 1] = 0  # the parked opponent
        beat |= ~end & (past(now, timer)[:, 0] > 0)
        goal |= ~end & (now["goal"] == 1)
        end |= (now["over"] > 0) | (now["out"] > 0) | (now["holder"] == 2)
    return {"dribbles_past": beat.float().mean().item(), "scores": goal.float().mean().item()}


ENDS = ("dribbled past", "teammate has it", "shot", "won a restart", "still has it", "lost it")


def tight(now: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Per match and player: has the ball in open play with an opponent within 2 m, and whether the pass is then blocked.

    Blocked: an opponent within 1.2 m of the straight line to the teammate, or the teammate closer than 3 m.
    """
    pos, ball, dev = now["pos"], now["ball"], now["pos"].device
    foes, mate = pos[:, [[2, 3], [2, 3], [0, 1], [0, 1]]], pos[:, [1, 0, 3, 2]]
    has = ((pos - ball[:, None]).norm(dim=-1) <= game.PHYSICS["reach"]) & (now["holder"][:, None] == torch.arange(4, device=dev))
    close = has & ((now["over"] == 0) & (now["out"] == 0) & (now["piece"] == 0))[:, None] & ((foes - pos[:, :, None]).norm(dim=-1).amin(-1) < 2.0)
    line = mate - ball[:, None]
    along = (((foes - ball[:, None, None]) * line[:, :, None]).sum(-1) / (line**2).sum(-1, keepdim=True).clamp(min=1e-6)).clamp(0, 1)
    off = (foes - ball[:, None, None] - along[..., None] * line[:, :, None]).norm(dim=-1).amin(-1)
    return close, close & ((off < 1.2) | (line.norm(dim=-1) < 3.0))


def pressed(a, b, matches: int = 1500, seed: int = 57) -> dict[str, float]:
    """What a's players make of tight moments without a pass, in full matches: how each one ends, within 2 s."""
    n = 2 * matches
    g = game.Game(n, 2, DEV, seed=seed)
    act = Slots([a, a, b, b], 2)
    timer, left = torch.zeros(n, 4, 2, dtype=torch.long, device=DEV), torch.zeros(n, 2, dtype=torch.long, device=DEV)
    counts = torch.zeros(len(ENDS), device=DEV)
    tried, tried_kept = torch.zeros((), device=DEV), torch.zeros((), device=DEV)
    used = torch.zeros(n, 2, dtype=torch.bool, device=DEV)
    me = torch.arange(2, device=DEV)
    for _ in range(game.MATCH):
        shots = g.now["stats"][:, 0, game.SHOTS].clone()
        move, kick = act(g.see())
        g.step(move, kick)
        now = g.now
        beat = past(now, timer)[:, :2] > 0
        holder, out = now["holder"][:, None], (now["out"] > 0)[:, None]
        ours = (now["taker"] < 2)[:, None]
        shot = (now["stats"][:, 0, game.SHOTS] > shots)[:, None]
        on = left > 0
        left -= on.long()
        used |= on & quick_moves(now, kick)[:, :2]
        ends = [beat, holder == 1 - me, shot, out & ours, left == 0, (holder >= 2) | (out & ~ours) | (now["over"] > 0)[:, None]]
        ends[4] = ends[4] & ~ends[5]
        for k, hit in enumerate(ends):
            hit = on & hit
            counts[k] += hit.sum()
            tried += (hit & used).sum()
            tried_kept += (hit & used).sum() * (k < 5)
            used &= ~hit
            on = on & ~hit
        left = torch.where(on, left, 0)
        _, blocked = tight(now)
        left = torch.where(blocked[:, :2] & (left == 0), 20, left)
    return {"moments": counts.sum().item() / n, **{k: v for k, v in zip(ENDS, (counts / counts.sum()).tolist())},
            "with a quick move": (tried / counts.sum()).item(), "and then not lost": (tried_kept / tried.clamp(min=1)).item()}


def measure(part: str) -> None:
    before, after = newest(FROM), newest(OUT)
    show = lambda name, r: print(f"{name:52}" + "  ".join(f"{k} {v:.2f}" for k, v in r.items()), flush=True)  # noqa: E731
    if part in ("duels", "matches", "tight"):
        play = {"duels": duel, "matches": watch, "tight": pressed}[part]
        rules(False)
        show("old rules, before v before", play(before, before))
        rules(True)
        show("new rules, before v before", play(before, before))
        show("new rules, trained v trained", play(after, after))
        show("new rules, trained v before", play(after, before))
        show("new rules, before v trained", play(before, after))
    elif part == "stages":
        rules(True)
        for stage in sorted(p.stem for p in (OUT / "seed71").glob("*.pt")):
            me = Net.join([Net.load(s / f"{stage}.pt", DEV) for s in sorted(OUT.glob("seed*"))]).sharp()
            show(f"stage {stage} v before", {k: v for k, v in watch(me, before, 500).items() if k in ("won", "lost", "quick_moves", "dribbles_past")})
            show(f"stage {stage} v itself", {k: v for k, v in pressed(me, me, 500).items() if k in ("lost it", "with a quick move", "and then not lost")})
    elif part == "rivals":
        rules(True)
        first = Net.join([Net.load(s / "1000.pt", DEV) for s in sorted((RUNS / "gen1").glob("seed*"))][:2])
        for name, me in (("before", before), ("trained", after)):
            for rival, them in (("generation 1", first), ("bot", Bot())):
                r = contest(me, them, 2, 1500, DEV, seed=77)
                gap = r["score"][..., 0] - r["score"][..., 1]
                show(f"new rules, {name} v {rival}", {"won": (gap > 0).float().mean().item(), "lost": (gap < 0).float().mean().item()})


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["train", share]:
            train(float(share))
        case ["begin", run]:
            begin(ROOT / run)
        case ["measure", part]:
            measure(part)
        case _:
            raise SystemExit(__doc__)
