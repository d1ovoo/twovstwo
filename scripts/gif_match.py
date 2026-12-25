"""A short animated match: python scripts/gif_match.py out.gif yellow.pt|bot blue.pt|bot [seed] [seconds]"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from football.arena import Slots  # noqa: E402
from football.game import Game  # noqa: E402
from football.picture import Pitch, font, record  # noqa: E402
from football.players import Bot, Net  # noqa: E402

out, yellow, blue, *rest = sys.argv[1:]
seed, seconds = int(rest[0]) if rest else 1, int(rest[1]) if len(rest) > 1 else 12
who = [Bot() if name == "bot" else Net.load(Path(name)) for name in (yellow, blue)]
torch.manual_seed(seed)
game = Game(1, 2, "cpu", seed=seed)
act = Slots([who[0], who[0], who[1], who[1]], 1)
frames = record(game, seconds * 10, lambda t: act(game.see()), substeps=5)
images = []
for n, f in enumerate(frames):
    pitch = Pitch(scale=13)
    pitch.trail([tuple(g["ball"][0].tolist()) for g in frames[max(0, n - 8) : n + 1] if torch.equal(g["score"], f["score"])], "#cfe5d8", 0.12)
    pitch.players(f["pos"][0], f["ball"][0])
    a, b = f["score"][0].tolist()
    pitch.draw.text((pitch.size[0] / 2, 4), f"{a} : {b}", fill="white", font=font(32, True), anchor="mt")
    images.append(pitch.done().quantize(48))
Path(out).parent.mkdir(parents=True, exist_ok=True)
images[0].save(out, save_all=True, append_images=images[1:], duration=50, loop=0)
print(f"{out}: {Path(out).stat().st_size / 1e6:.1f} MB, score {frames[-1]['score'][0].tolist()}")
