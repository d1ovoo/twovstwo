"""Simple pictures of real simulator play, used for progress updates."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from football.game import PHYSICS, PITCH, Game

GRASS, LINE, INK, PAPER = "#2f6b4f", "#8fbfa6", "#1d2521", "#f6f4ee"
TEAMS = ("#f2b134", "#5aa9e6")
SMOOTH = 2  # drawn larger, then shrunk, for smooth edges


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if bold else "segoeui.ttf"), size)


class Pitch:
    """One pitch, drawn at `scale` pixels per metre."""

    def __init__(self, per_team: int = 2, scale: float = 14.0) -> None:
        self.hl, self.hw = PITCH[per_team]
        self.s = scale * SMOOTH
        self.pad = 1.8 * self.s
        self.size = (int(2 * self.hl * self.s + 2 * self.pad), int(2 * self.hw * self.s + 2 * self.pad))
        self.image = Image.new("RGB", self.size, GRASS)
        self.draw = ImageDraw.Draw(self.image)
        w = int(0.12 * self.s)
        self.draw.rectangle([*self.at(-self.hl, self.hw), *self.at(self.hl, -self.hw)], outline=LINE, width=w)
        self.draw.line([self.at(0, self.hw), self.at(0, -self.hw)], fill=LINE, width=w)
        self.ring(0, 0, 2.5, LINE, w)
        for x in (-self.hl, self.hl):
            self.draw.line([self.at(x, PHYSICS["goal_half"]), self.at(x, -PHYSICS["goal_half"])], fill="white", width=int(0.4 * self.s))

    def at(self, x: float, y: float) -> tuple[float, float]:
        return self.pad + (x + self.hl) * self.s, self.pad + (self.hw - y) * self.s

    def ring(self, x: float, y: float, r: float, colour: str, width: int) -> None:
        a, b = self.at(x, y)
        self.draw.ellipse([a - r * self.s, b - r * self.s, a + r * self.s, b + r * self.s], outline=colour, width=width)

    def dot(self, x: float, y: float, r: float, fill: str) -> None:
        a, b = self.at(x, y)
        self.draw.ellipse([a - r * self.s, b - r * self.s, a + r * self.s, b + r * self.s], fill=fill, outline=INK, width=2)

    def trail(self, points: list[tuple[float, float]], colour: str, width: float = 0.16) -> None:
        if len(points) > 1:
            self.draw.line([self.at(*p) for p in points], fill=colour, width=int(width * self.s), joint="curve")

    def players(self, pos: torch.Tensor, ball: torch.Tensor) -> None:
        for k, p in enumerate(pos.tolist()):
            self.dot(*p, 0.5, TEAMS[k * 2 // len(pos)])
        self.dot(*ball.tolist(), 0.28, "white")

    def done(self) -> Image.Image:
        return self.image.resize((self.size[0] // SMOOTH, self.size[1] // SMOOTH), Image.LANCZOS)


def titled(panels: list[tuple[str, str, Image.Image]], columns: int, title: str) -> Image.Image:
    """Panels with a heading and a line of text each."""
    w, h = panels[0][2].size
    gap, head, top = 24, 62, 72
    rows = -(-len(panels) // columns)
    sheet = Image.new("RGB", (columns * (w + gap) + gap, top + rows * (h + head + gap)), PAPER)
    d = ImageDraw.Draw(sheet)
    d.text((gap, 18), title, fill=INK, font=font(28, True))
    for n, (name, note, image) in enumerate(panels):
        x, y = gap + (n % columns) * (w + gap), top + (n // columns) * (h + head + gap)
        d.text((x, y), name, fill=INK, font=font(20, True))
        d.text((x, y + 27), note, fill="#56635c", font=font(17))
        sheet.paste(image, (x, y + head))
    return sheet


def record(game: Game, steps: int, act, substeps: int = 2) -> list[dict[str, torch.Tensor]]:
    """Plays decisions in small pieces, so trails are smooth. `act(step)` gives move and kick."""
    frames = []
    for t in range(steps):
        move, kick = act(t)
        for piece in range(10 // substeps):
            game.step(move, kick, substeps, tick=False, begin=piece == 0)
            frames.append({n: game.now[n].cpu().clone() for n in ("pos", "ball", "score", "goal")})
    return frames


def save(image: Image.Image, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def line_chart(title: str, note: str, x: list[float], lines: dict[str, list[float]], labels: tuple[str, str], top: float,
               percent: bool = True, size: tuple[int, int] = (940, 460), marks: tuple[float, ...] = ()) -> Image.Image:  # fmt: skip
    """Lines named at their right ends. Up to three."""
    k = SMOOTH
    colours = ("#257de0", "#f47230", "#00b894")
    image = Image.new("RGB", (size[0] * k, size[1] * k), "white")
    d = ImageDraw.Draw(image)
    left, right, above, below = 74 * k, (size[0] - 190) * k, 96 * k, (size[1] - 62) * k
    X = lambda v: left + (right - left) * (v - x[0]) / (x[-1] - x[0])  # noqa: E731
    Y = lambda v: below - (below - above) * v / top  # noqa: E731
    d.text((24 * k, 14 * k), title, fill=INK, font=font(25 * k, True))
    d.text((24 * k, 50 * k), note, fill="#56635c", font=font(17 * k))
    show = (lambda v: f"{v:.0%}") if percent else (lambda v: f"{v:g}")
    for n in range(5):
        v = top * n / 4
        d.line([left, Y(v), right, Y(v)], fill="#dde3e0", width=k)
        d.text((left - 12 * k, Y(v)), show(v), fill="#56635c", font=font(15 * k), anchor="rm")
    for v in marks or [x[0] + (x[-1] - x[0]) * n / 4 for n in range(5)]:
        d.text((X(v), below + 10 * k), f"{v:g}", fill="#56635c", font=font(15 * k), anchor="mt")
    d.text(((left + right) / 2, below + 32 * k), labels[0], fill="#56635c", font=font(16 * k), anchor="mt")
    # Names at the ends keep a line's height between them, in the order of the lines.
    ends, free = {}, float("inf")
    for name in sorted(lines, key=lambda name: lines[name][-1]):
        ends[name] = free = min(Y(lines[name][-1]), free - 22 * k)
    for (name, ys), colour in zip(lines.items(), colours):
        points = [(X(a), Y(b)) for a, b in zip(x, ys)]
        d.line(points, fill=colour, width=3 * k, joint="curve")
        for a, b in points:
            d.ellipse([a - 5 * k, b - 5 * k, a + 5 * k, b + 5 * k], fill=colour, outline="white", width=2 * k)
        text = f"{name}  {ys[-1]:.0%}" if percent else f"{name}  {ys[-1]:.0f}" if abs(ys[-1]) >= 100 else f"{name}  {ys[-1]:.2g}"
        d.text((right + 14 * k, ends[name]), text, fill=INK, font=font(16 * k, True), anchor="lm")
    return image.resize(size, Image.LANCZOS)
