"""The best goals from many matches, as a video and a GIF.

  python scripts/highlights.py OUT YELLOW [BLUE] [--matches 2000] [--clips 4] [--rules dribbling|original] [--device cuda:0] [--only yellow]

YELLOW and BLUE are run folders, such as runs/quick (its newest players); without BLUE they play themselves. OUT has no ending.
Each goal is judged by what the team did since it won the ball: passes, dribbles past an opponent and quick moves.
Every quick move gets a white ring and a trail, also those without the ball and those of the other team.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import torch
from PIL import ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "pilots")]
import football.game as game  # noqa: E402
from football.arena import Slots  # noqa: E402
from football.picture import INK, TEAMS, Pitch, font  # noqa: E402
from football.players import Net  # noqa: E402

PIECES, FPS, SCALE = 5, 50, 26
LONGEST = 160  # decisions; longer build-ups are cut to this


def players(run: str, device: str) -> Net:
    return Net.join([Net.load(max(s.glob("*.pt")), device) for s in sorted((ROOT / run).glob("seed*"))[:2]]).sharp()


def watch(a: Net, b: Net, n: int, device: str, seed: int) -> tuple[torch.Tensor, list[dict]]:
    """Plays 2 x n matches. Returns every decision, and every goal with what led to it."""
    from dribble import past, quick_moves

    g = game.Game(2 * n, 2, device, seed=seed)
    act = Slots([a, a, b, b], 2)
    timer = torch.zeros(2 * n, 4, 2, dtype=torch.long, device=device)
    actions, log = [], {k: [] for k in ("holder", "goal", "out", "pass", "restart_pass", "past", "quick", "burst", "own")}
    for _ in range(game.MATCH):
        before, waits = g.now["stats"].clone(), g.now["quick"].clone()
        move, kick = act(g.see())
        g.step(move, kick)
        now, new = g.now, g.now["stats"] - before
        actions.append(torch.stack([move, kick], -1).to(torch.int8).cpu())
        for name, value in (("holder", now["holder"]), ("goal", now["goal"]), ("out", now["out"]), ("pass", new[..., game.COMPLETED]),
                            ("restart_pass", new[..., game.RESTART_PASSES]), ("past", past(now, timer)), ("quick", quick_moves(now, kick)), ("burst", (quick_moves(now, kick) > 0) | (now["quick"] > waits)), ("own", new[..., game.OWN])):  # fmt: skip
            log[name].append(value.clone().to(torch.int8).cpu())
    log = {k: torch.stack(v) for k, v in log.items()}  # decision x match x ...
    goals = []
    for t, m in log["goal"].nonzero().tolist():
        team = 0 if log["goal"][t, m] > 0 else 1
        if log["own"][t, m].any():
            continue
        # Back to when the other team last had the ball, or the ball last went out.
        begin = t
        while begin > max(0, t - LONGEST):
            h = int(log["holder"][begin - 1, m])
            if (h >= 0 and h // 2 != team) or log["goal"][begin - 1, m] != 0:
                break
            begin -= 1
            if log["out"][begin, m] != 0:
                break
        # The clip starts a little earlier, but never before a goal or a restart.
        start = begin + 1 if log["out"][begin, m] != 0 else begin
        while start <= begin:
            if start == 0 or begin - start >= 8 or log["goal"][start - 1, m] != 0 or log["out"][start - 1, m] != 0:
                break
            start -= 1
        span, mine = slice(begin, t + 1), slice(2 * team, 2 * team + 2)
        count = {"passes": int(log["pass"][span, m, team].sum() + log["restart_pass"][span, m, team].sum()),
                 "dribbles": int(log["past"][span, m, mine].sum()), "quick": int((log["quick"][span, m, mine] > 0).sum()), "moves": int(log["burst"][span, m, mine].sum())}  # fmt: skip
        bursts = [(min(start, t) + s, who) for s, who in log["burst"][min(start, t) : t + 1, m].nonzero().tolist()]
        events = [(s, name) for s in range(begin, t + 1) for name, hit in (
            ("Pass", log["pass"][s, m, team] + log["restart_pass"][s, m, team]), ("Past a defender", log["past"][s, m, mine].sum()), ("Quick move", log["quick"][s, m, mine].sum())) if hit > 0]  # fmt: skip
        goals.append({"match": m, "begin": begin, "start": min(start, t), "end": t, "team": team, "events": events, "bursts": bursts, **count,
                      "worth": 2 * count["passes"] + 3 * count["dribbles"] + 1.5 * min(count["quick"], 3)})  # fmt: skip
    return torch.stack(actions), goals


def choose(goals: list[dict], clips: int) -> list[dict]:
    """The best overall, but not all of one kind: also the one with most dribbles, the one with most passes and the best mix."""
    order = sorted(goals, key=lambda c: (-c["worth"], c["end"] - c["begin"]))
    first = [max(goals, key=lambda c: (c["dribbles"] + 0.5 * c["quick"], c["worth"])), max(goals, key=lambda c: (c["passes"], c["worth"])),
             max(goals, key=lambda c: (min(c["passes"], c["dribbles"]), min(c["passes"], c["quick"]), c["worth"]))]
    picked: list[dict] = []
    for c in first + order:
        if all(c["match"] != p["match"] for p in picked) and len(picked) < clips:
            picked.append(c)
    return sorted(picked, key=lambda c: c["worth"])  # the best one last


def replay(actions: torch.Tensor, picked: list[dict], device: str, seed: int) -> list[list[dict]]:
    """The same decisions again, which give the same matches. Each decision of a chosen match is also played in small steps, in a copy, for the pictures."""
    g, small = game.Game(actions.shape[1], 2, device, seed=seed), game.Game(len(picked), 2, device)
    rows = torch.tensor([c["match"] for c in picked], device=device)
    film: list[list[dict]] = [[] for _ in picked]
    for t in range(max(c["end"] for c in picked) + 1):
        move, kick = actions[t, ..., 0].long().to(device), actions[t, ..., 1].long().to(device)
        for name, value in small.now.items():
            value.copy_(g.now[name][rows])
        g.step(move, kick)
        for piece in range(PIECES):
            small.step(move[rows], kick[rows], game.SUBSTEPS // PIECES, tick=False, begin=piece == 0)
            pos, ball, score, goal = (small.now[k].cpu().clone() for k in ("pos", "ball", "score", "goal"))
            for k, c in enumerate(picked):
                if c["start"] <= t <= c["end"] and not (film[k] and film[k][-1]["goal"]):
                    film[k].append({"t": t, "pos": pos[k], "ball": ball[k], "score": score[k].tolist(), "goal": int(goal[k])})
    for c, frames in zip(picked, film):
        assert frames[-1]["goal"] == (1 if c["team"] == 0 else -1), "the replay went differently"
    return film


def draw(c: dict, frames: list[dict], number: int, total: int):
    """Pictures of one goal. Everything restarts at the goal, so the last picture before it is held."""
    last, colour = frames[-2], TEAMS[c["team"]]
    parts = [f"{c[k]} {word if c[k] == 1 else many}" for k, word, many in (("passes", "pass", "passes"), ("dribbles", "dribble", "dribbles"), ("moves", "quick move", "quick moves")) if c[k]]
    drift = frames[-2]["ball"] - frames[-3]["ball"]
    shown = frames[:-1] + [{**last, "ball": last["ball"] + drift * min(k, 6), "score": frames[-1]["score"], "goal": 1} for k in range(1, 71)]
    for k, f in enumerate(shown):
        pitch = Pitch(scale=SCALE)
        back = [tuple(o["ball"].tolist()) for o in shown[max(0, k - 28) : k + 1]]
        pitch.trail(back, "#cfe5d8", 0.12)
        ringed: list[int] = []
        for who in range(4):
            since = min((f["t"] - s for s, one in c["bursts"] if one == who and s <= f["t"]), default=99)
            if since <= 4 and not f["goal"]:
                path = [tuple(o["pos"][who].tolist()) for o in shown[max(0, k - 12) : k + 1] if o["t"] >= f["t"] - since]
                if len(path) > 1:
                    pitch.trail(path, TEAMS[who // 2], 0.5)
                ringed.append(who)
        pitch.players(f["pos"], f["ball"])
        d: ImageDraw.ImageDraw = pitch.draw
        w, h = pitch.size
        for who in ringed:
            pitch.ring(*f["pos"][who].tolist(), 0.72, "white", round(0.12 * pitch.s))
        d.text((w / 2, 4), f"{f['score'][0]} : {f['score'][1]}", fill="white", font=font(54, True), anchor="mt")
        d.text((24, 8), f"Goal {number} of {total}: {', '.join(parts)}", fill="#dcebe2", font=font(34), anchor="lt")
        said = [(s, name) for s, name in c["events"] if 0 <= f["t"] - s < 9]
        label = "Goal!" if f["goal"] else said[-1][1] if said else ""
        if label:
            size = font(48, True)
            box = d.textbbox((w / 2, h - 44), label, font=size, anchor="mm")
            d.rounded_rectangle([box[0] - 26, box[1] - 12, box[2] + 26, box[3] + 12], 18, fill=colour)
            d.text((w / 2, h - 44), label, fill=INK, font=size, anchor="mm")
        image = pitch.done()
        yield image.crop((0, 0, image.width // 2 * 2, image.height // 2 * 2))


def film(out: Path, picked: list[dict], reels: list[list[dict]]) -> list[Path]:
    out.parent.mkdir(parents=True, exist_ok=True)
    video, gif, pipe = out.with_suffix(".mp4"), out.with_suffix(".gif"), None
    for n, (c, frames) in enumerate(zip(picked, reels), 1):
        for image in draw(c, frames, n, len(picked)):
            if pipe is None:
                pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{image.width}x{image.height}", "-r", str(FPS), "-i", "-",
                                         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(video)], stdin=subprocess.PIPE)  # fmt: skip
            pipe.stdin.write(image.tobytes())
    pipe.stdin.close()
    assert pipe.wait() == 0
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf", "fps=25,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=64[p];[b][p]paletteuse=dither=none", str(gif)], check=True)
    return [video, gif]


if __name__ == "__main__":
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("out", type=Path)
    ask.add_argument("yellow")
    ask.add_argument("blue", nargs="?")
    ask.add_argument("--matches", type=int, default=2000)
    ask.add_argument("--clips", type=int, default=4)
    ask.add_argument("--rules", choices=("dribbling", "original"), default="dribbling")
    ask.add_argument("--device", default="cuda:0")
    ask.add_argument("--seed", type=int, default=2025)
    ask.add_argument("--only", choices=("yellow", "blue"), help="only goals of this team")
    a = ask.parse_args()
    game.PHYSICS.update(game.DRIBBLING if a.rules == "dribbling" else {})
    torch.manual_seed(a.seed)
    yellow = players(a.yellow, a.device)
    actions, goals = watch(yellow, players(a.blue, a.device) if a.blue else yellow, a.matches // 2, a.device, a.seed)
    print(f"{len(goals)} goals in {a.matches} matches; with 2 or more passes {sum(c['passes'] > 1 for c in goals)}, with a dribble {sum(c['dribbles'] > 0 for c in goals)}, with a quick move on the ball {sum(c['quick'] > 0 for c in goals)}, with any quick move {sum(c['moves'] > 0 for c in goals)}", flush=True)
    if a.only:
        goals = [c for c in goals if c["team"] == ("yellow", "blue").index(a.only)]
    picked = choose(goals, a.clips)
    for c in picked:
        print({k: c[k] for k in ("match", "begin", "end", "team", "passes", "dribbles", "quick", "moves")})
    print(*film(a.out, picked, replay(actions, picked, a.device, a.seed)), sep="\n")
