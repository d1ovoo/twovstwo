"""Who can play: trained networks, a scripted bot, and a teammate who stands still.

Every controller gets what its players see, as groups x players x OBS, and returns a move and a kick for each.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import torch

from football.game import KICKS, MOVES, OBS, PHYSICS, PITCH, QUICK, WAITS

WIDTH, LAYERS = 128, 2


def fresh(groups: int, outputs: int, device: str, seeds: list[int], last_gain: float, width: int = WIDTH, sees: int = OBS) -> list[torch.Tensor]:
    """Weights for `groups` separate networks, stacked so the GPU can run them together."""
    sizes = [sees] + [width] * LAYERS + [outputs]
    weights = []
    for n, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layer = []
        for seed in seeds[:groups]:
            rng = torch.Generator().manual_seed(seed * 1000 + n + 100 * outputs)
            w = torch.empty(a, b)
            torch.nn.init.orthogonal_(w, last_gain if n == len(sizes) - 2 else math.sqrt(2), generator=rng)
            layer.append(w)
        weights += [torch.stack(layer).to(device), torch.zeros(groups, 1, b, device=device)]
    return weights


def newborn(groups: int, device: str, seeds: list[int], width: int = WIDTH, kicks: int = KICKS, sees: int = OBS, aims: bool = False) -> list[torch.Tensor]:
    """Untrained players. They run at random but kick in only 1 of 10 decisions, so they get to feel what holding the ball is like."""
    weights = fresh(groups, MOVES + kicks + AIMS * aims, device, seeds, 0.01, width, sees)
    weights[-1][..., MOVES] = math.log(2 * 9)
    return weights


def with_quick_move(weights: list[torch.Tensor], chance: float) -> list[torch.Tensor]:
    """The same players with a fourth kick choice, tried `chance` times as often as not kicking."""
    out = [w.clone() for w in weights]
    for n in (-2, -1):
        extra = out[n][..., MOVES : MOVES + 1] + (math.log(chance) if n == -1 else 0.0)
        out[n] = torch.cat([out[n], extra], -1)
    return out


def with_waits(weights: list[torch.Tensor]) -> list[torch.Tensor]:
    """The same players, able to learn from everybody's wait for the next quick move. Until they do, they play exactly as before."""
    first = weights[0]
    return [torch.cat([first, torch.zeros_like(first[:, :WAITS])], 1)] + [w.clone() for w in weights[1:]]


def with_aims(weights: list[torch.Tensor], flat: float = 1.0) -> list[torch.Tensor]:
    """The same players, able to learn a direction of their own for kicking and one for the quick move, instead of the one they run in.

    Until they do, they play exactly as before. `flat` below 1 lets them try more directions for the quick move at first.
    """
    out = [w.clone() for w in weights]
    for n in (-2, -1):
        ways = out[n][..., :MOVES]
        out[n] = torch.cat([out[n], ways, ways * flat], -1)
    return out


def run(weights: list[torch.Tensor], x: torch.Tensor, fast: bool = False) -> torch.Tensor:
    """groups x batch x OBS in, groups x batch x outputs out. Group g only ever uses network g.

    `fast` is for training on the GPU: hidden layers use 16-bit numbers, the last layer full precision.
    """
    last = len(weights) - 2
    need = weights[0].shape[1]  # players who never learned about the wait between quick moves do not see it
    x = x[..., :need] if x.shape[-1] >= need else torch.nn.functional.pad(x, (0, need - x.shape[-1]))
    with torch.autocast("cuda", torch.bfloat16, enabled=fast):
        for n in range(0, last, 2):
            x = torch.tanh(torch.baddbmm(weights[n + 1], x, weights[n]))
    return torch.baddbmm(weights[last + 1], x.float(), weights[last])


def split(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return logits[..., :MOVES].log_softmax(-1), logits[..., MOVES : MOVES + KICKS + 1].log_softmax(-1)  # 3 kick choices, or 4 with the quick move


AIMS = 2 * MOVES  # extra outputs of players with a direction of their own for kicking and for the quick move
AIM_NEAR = 1.5  # metres; with the ball further away a kick does nothing, so they just run


def has_aims(logits: torch.Tensor) -> bool:
    return logits.shape[-1] == MOVES + KICKS + 1 + AIMS


def move_with(logits: torch.Tensor, kick: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
    """Chances of each direction, given the kick choice. Players without separate aims have the same ones for every choice."""
    if not has_aims(logits):
        return logits[..., :MOVES].log_softmax(-1)
    near = seen[..., 12] < AIM_NEAR / 3.0
    ready = seen[..., OBS] < 1e-4 if seen.shape[-1] > OBS else near
    part = torch.where((kick == QUICK) & ready, 2, torch.where((kick > 0) & (kick < QUICK) & near, 1, 0))
    ways = torch.cat([logits[..., :MOVES], logits[..., -AIMS:]], -1).unflatten(-1, (3, MOVES))
    return ways.gather(-2, part[..., None, None].expand(*part.shape, 1, MOVES))[..., 0, :].log_softmax(-1)


def decide(logits: torch.Tensor, seen: torch.Tensor, rng: torch.Generator | None = None, chance: torch.Tensor | float = 1.0) -> tuple[torch.Tensor, ...]:
    """Draws a move and a kick. Also returns the chances of the moves, given that kick, and of the kicks."""
    move, kick = split(logits)
    if not has_aims(logits):
        return draw(move / chance, rng), draw(kick / chance, rng), move, kick
    choice = draw(kick / chance, rng)
    move = move_with(logits, choice, seen)
    return draw(move / chance, rng), choice, move, kick


def draw(logp: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
    noise = torch.rand(logp.shape, device=logp.device, generator=rng).clamp_(1e-9, 1 - 1e-7)
    return (logp - torch.log(-torch.log(noise))).argmax(-1)


def taking(seen: torch.Tensor) -> torch.Tensor:
    """Who is about to take a restart: ball and player both still, exactly as far apart as at a restart (0.75 m)."""
    still = (seen[..., 8:10].norm(dim=-1) < 1e-3) & (seen[..., 4:6].norm(dim=-1) < 1e-3)
    return still & ((seen[..., 12] * 3.0 - 0.75).abs() < 0.02)


def write_safely(what: object, path: Path) -> None:
    """Saves next to the file first, and swaps it in once it is really on the disk, so a power cut leaves the old file or the new one."""
    draft = path.with_suffix(".tmp")
    with open(draft, "wb") as file:
        torch.save(what, file)
        file.flush()
        os.fsync(file.fileno())
    for patience in range(60):
        try:
            draft.replace(path)
            return
        except PermissionError:  # Windows refuses while another program is reading the old file, which ended a training once
            if patience == 59:
                raise
            time.sleep(1)


class Net:
    """One or more trained players. They act by drawing from their probabilities, exactly as in training.

    `chance` below 1 makes them pick their favourite actions more often than in training.
    """

    def __init__(self, weights: list[torch.Tensor], rng: torch.Generator | None = None, chance: float = 1.0) -> None:
        self.weights, self.rng, self.chance = weights, rng, chance

    @torch.no_grad()
    def __call__(self, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = run(self.weights, seen)
        # Someone taking a restart acts as in training. With less chance, "wait a little" could win every time until time is up.
        chance = torch.where(taking(seen), 1.0, self.chance)[..., None]
        return decide(logits, seen, self.rng, chance)[:2]

    def sharp(self, chance: float = 0.25) -> Net:
        """The same players with less left to chance. Tested on the champion: it wins far more often this way."""
        return Net(self.weights, self.rng, chance)

    @staticmethod
    def join(nets: list[Net]) -> Net:
        return Net([torch.cat(parts) for parts in zip(*(n.weights for n in nets))])

    def pick(self, groups: list[int]) -> Net:
        return Net([w[groups] for w in self.weights], self.rng, self.chance)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_safely([w.detach().cpu().half() for w in self.weights], path)

    @staticmethod
    def load(path: Path, device: str = "cpu") -> Net:
        return Net([w.float().to(device) for w in torch.load(path, map_location=device, weights_only=True)])


class Still:
    """The teammate of the solo test."""

    def __call__(self, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        none = torch.zeros(seen.shape[:-1], dtype=torch.long, device=seen.device)
        return none, none


def steer(line: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The move to press during a kick so that it goes as nearly as possible towards `target`. Same rule as `kick_way`."""
    turn = torch.arange(8, device=line.device) * (math.pi / 4)
    pressed = torch.cat([torch.zeros(1, 2, device=line.device), torch.stack([turn.cos(), turn.sin()], 1)])
    line = line[..., None, :]
    way = line + PHYSICS["aim"] * pressed
    way = way - line * (way * line).sum(-1, keepdim=True).clamp(max=0.0)
    way = torch.where(way.norm(dim=-1, keepdim=True) < 1e-3, line, torch.nn.functional.normalize(way, dim=-1))
    return (way * target[..., None, :]).sum(-1).argmax(-1)


class Bot:
    """Simple scripted player: the nearest one attacks the ball and shoots, the other covers the goal."""

    def __init__(self, per_team: int = 2) -> None:
        self.per_team = per_team
        self.half = PITCH[per_team]

    def __call__(self, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = torch.tensor(self.half, device=seen.device)
        me, ball = seen[..., 0:2] * scale, seen[..., 2:4] * scale
        rolling = seen[..., 8:10] * 9.0
        mate = me + seen[..., 17:19] * 10.0
        goal = torch.tensor([self.half[0], 0.0], device=seen.device)

        soon = ball + rolling * 0.25
        way = torch.nn.functional.normalize(goal - soon, dim=-1)
        behind = soon - way * 0.75
        # Coming from the wrong side, walk around the ball instead of pushing it home.
        ahead = ((me - soon) * way).sum(-1) > -0.2
        across = torch.stack([-way[..., 1], way[..., 0]], dim=-1)
        side = torch.where(((me - soon) * across).sum(-1, keepdim=True) >= 0, 1.0, -1.0)
        target = torch.where(ahead[..., None], soon - way * 0.6 + across * side * 1.3, behind)
        # Right behind the ball: run through it towards the goal.
        ready = (((me - soon) * across).sum(-1).abs() < 0.35) & ~ahead
        target = torch.where(ready[..., None], soon + way * 2.0, target)
        if self.per_team == 2:
            mine = (me - ball).norm(dim=-1) <= (mate - ball).norm(dim=-1)
            target = torch.where(mine[..., None], target, ball + (-goal - ball) * 0.45)

        step = target - me
        angle = torch.atan2(step[..., 1], step[..., 0])
        move = (torch.round(angle / (math.pi / 4)).long() % 8) + 1
        move = torch.where(step.norm(dim=-1) < 0.15, 0, move)

        to_ball = ball - me
        gap = to_ball.norm(dim=-1)
        line, at_goal = torch.nn.functional.normalize(to_ball, dim=-1), torch.nn.functional.normalize(goal - ball, dim=-1)
        lined_up = (line * at_goal).sum(-1)
        near_goal = (goal - ball).norm(dim=-1) < 11.0
        opponent = me + seen[..., 21:23] * 10.0
        pressed = (opponent - ball).norm(dim=-1) < 1.6
        shoot = (lined_up > 0.97) & near_goal
        clear = pressed & (lined_up > 0.5)
        kick = torch.where((gap <= PHYSICS["reach"] + 0.1) & (shoot | clear), 2, 0)
        move = torch.where(kick == 2, steer(line, at_goal), move)
        if self.per_team == 1:
            return move, kick

        # Ball and player both still, exactly as far apart as at a restart (0.75 m; the exam uses 0.8): pass to the teammate.
        dead = (rolling.norm(dim=-1) < 1e-3) & (seen[..., 4:6].norm(dim=-1) < 1e-3) & ((gap - 0.75).abs() < 0.02)
        far = (mate - ball).norm(dim=-1) > 10.0
        pass_way = steer(line, torch.nn.functional.normalize(mate - ball, dim=-1))
        return torch.where(dead, pass_way, move), torch.where(dead, torch.where(far, 2, 1), kick)
