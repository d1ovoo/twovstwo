"""Draws the same kick-offs played by different stages of a run: python scripts/picture_match.py out.png title label=file.pt ..."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from football.arena import Slots  # noqa: E402
from football.game import Game  # noqa: E402
from football.picture import TEAMS, Pitch, record, save, titled  # noqa: E402
from football.players import Net  # noqa: E402

out, title, *stages = sys.argv[1:]
SECONDS = 8
panels = []
for item in stages:
    label, file = item.split("=")
    torch.manual_seed(3)
    net = Net.load(Path(file))
    game = Game(1, 2, "cpu", seed=5)
    act = Slots([net] * 4, 1)
    frames = record(game, SECONDS * 10, lambda t: act(game.see()))
    ended = next((n for n, f in enumerate(frames) if f["goal"][0] != 0), len(frames))
    shown = frames[: max(ended, 2)]
    pitch = Pitch()
    for k in range(4):
        pitch.trail([tuple(f["pos"][0, k].tolist()) for f in shown], TEAMS[k // 2], 0.12)
    path = [tuple(f["ball"][0].tolist()) for f in shown]
    if ended < len(frames):
        path.append((15.0 if frames[ended]["goal"][0] > 0 else -15.0, path[-1][1]))
    pitch.trail(path, "white", 0.14)
    pitch.players(shown[-1]["pos"][0], torch.tensor(path[-1]))
    note = "no goal in 8 seconds" if ended == len(frames) else f"{'yellow' if frames[ended]['goal'][0] > 0 else 'blue'} scores after {ended / 50:.1f} s"
    panels.append((label, note, pitch.done()))
save(titled(panels, 2, title), out)
