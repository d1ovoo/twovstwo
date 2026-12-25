"""Matches between saved players: win rates, the skills exam, the stranger test and the solo test.

The coach may never change anything in this file.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from football.game import DECISION, MATCH, PITCH, STATS, Game

Controller = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


class Slots:
    """Asks each controller for the actions of its players. The same controller in two slots is asked once."""

    def __init__(self, slots: list[Controller], groups: int) -> None:
        self.groups = groups
        self.parts: list[tuple[Controller, list[int]]] = []
        for k, who in enumerate(slots):
            for known, places in self.parts:
                if known is who:
                    places.append(k)
                    break
            else:
                self.parts.append((who, [k]))

    def __call__(self, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, p, d = seen.shape
        move = torch.zeros(n, p, dtype=torch.long, device=seen.device)
        kick = torch.zeros_like(move)
        for who, places in self.parts:
            m, k = who(seen[:, places].reshape(self.groups, -1, d))
            move[:, places] = m.reshape(n, len(places))
            kick[:, places] = k.reshape(n, len(places))
        return move, kick


def play(slots: list[Controller], groups: int, matches: int, device: str, seed: int = 0) -> dict[str, torch.Tensor]:
    """Full 60-second matches. Group g of every controller plays group g of the others, `matches` times.

    The first half of the slots is "our" team. It attacks right in half of the matches and left in the other half.
    Results are always from our side.
    """
    p = len(slots)
    game = Game(groups * matches, p // 2, device, seed=seed)
    act = Slots(slots, groups)
    away = (torch.arange(groups * matches, device=device) % matches >= matches // 2)[:, None]
    swap = torch.arange(p, device=device).roll(p // 2)

    def turn(x: torch.Tensor) -> torch.Tensor:
        return torch.where(away.view(-1, *[1] * (x.dim() - 1)), x[:, swap], x)

    for _ in range(MATCH):
        move, kick = act(turn(game.see()))
        game.step(turn(move), turn(kick))
    score, stats = game.now["score"].clone(), game.now["stats"].clone()
    score = torch.where(away, score.flip(1), score).reshape(groups, matches, 2)
    stats = torch.where(away[..., None], stats.flip(1), stats).reshape(groups, matches, 2, len(STATS))
    return {"score": score, "stats": stats}


def win_rate(score: torch.Tensor) -> torch.Tensor:
    """Team 0's win rate per group. A draw counts as half a win."""
    gap = score[..., 0] - score[..., 1]
    return ((gap > 0).float() + 0.5 * (gap == 0).float()).mean(-1)


def contest(a: Controller, b: Controller, groups: int, matches: int, device: str, per_team: int = 2, seed: int = 0,
              mate: Controller | None = None) -> dict[str, torch.Tensor]:  # fmt: skip
    """a (with `mate`, or two of a) against b."""
    result = play([a, mate or a][:per_team] + [b] * per_team, groups, matches, device, seed)
    return {"win": win_rate(result["score"]), **result}


def summary(stats: torch.Tensor) -> dict[str, Any]:
    """Readable numbers for team 0 of one group: matches x 2 x STATS."""
    s = {name: stats[:, 0, k].double() for k, name in enumerate(STATS)}
    total = {name: v.sum().item() for name, v in s.items()}
    minutes = len(stats) * MATCH * DECISION / 60
    seconds = minutes * 60
    goals = max(total["goals"], 1)
    return {
        "goals_per_match": total["goals"] / minutes,
        "conceded_per_match": stats[:, 1, 0].double().sum().item() / minutes,
        "shots_per_match": total["shots"] / minutes,
        "kicks_per_match": total["kicks"] / minutes,
        "pass_attempts_per_match": total["attempts"] / minutes,
        "passes_per_match": total["completed"] / minutes,
        "intercepted_per_match": total["intercepted"] / minutes,
        "pass_success": total["completed"] / max(total["attempts"], 1),
        "assists_per_match": total["assists"] / minutes,
        "goals_with_assist": total["assists"] / goals,
        "passes_before_goal": total["passes_before_goals"] / goals,
        "one_twos_per_match": total["one_twos"] / minutes,
        "restarts_per_match": total["restarts"] / minutes,  # kick-ins, corners and goal kicks taken
        "restart_passes_per_match": total["restart_passes"] / minutes,
        "both_chase_share": total["both_chase"] / seconds,
        "teammate_distance": total["teammate_distance"] / seconds,
        "attack_cover_per_match": total["attack_cover"] / minutes,
        "possession_share": total["possession"] / seconds,
        # Share of matches with at least one, for the milestones.
        "matches_with": {
            name: (s[name] > 0).double().mean().item()
            for name in ("goals", "completed", "assists", "one_twos", "attack_cover")
        },
    }


# --- skills exam ----------------------------------------------------------------------------------------------------
# Player 0 (and 1) take the exam. Every situation is drawn once from a fixed seed and never used in training.


def between(rng: torch.Generator, n: int, low: float, high: float) -> torch.Tensor:
    return torch.rand(n, generator=rng) * (high - low) + low


def spot(rng: torch.Generator, n: int, x: tuple[float, float], y: tuple[float, float]) -> torch.Tensor:
    return torch.stack([between(rng, n, *x), between(rng, n, *y)], 1)


def exam_scene(name: str, n: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Places four players and the ball. Players who take no part stand in a far corner (see EXAM)."""
    pos = torch.zeros(n, 4, 2)
    away = torch.tensor([[-14.0, 9.0], [-14.0, -9.0], [-14.0, 9.0], [-14.0, -9.0]])
    pos[:] = away
    in_front = torch.tensor([0.8, 0.0])
    if name == "reach a loose ball":
        # At least 3 m away, in front of the player or behind.
        turn = torch.where(torch.rand(n, generator=rng) > 0.5, 1.0, -1.0)[:, None] * torch.tensor([1.0, 0.0]) + torch.tensor([0.0, 1.0])
        pos[:, 0] = spot(rng, n, (-8, -2), (-8, 8)) * turn
        ball = spot(rng, n, (1, 8), (-8, 8)) * turn
    elif name == "score in an empty goal":
        pos[:, 0] = spot(rng, n, (0, 6), (-6, 6))
        ball = pos[:, 0] + in_front
    elif name == "beat one defender":
        pos[:, 0] = spot(rng, n, (-2, 2), (-5, 5))
        ball = pos[:, 0] + in_front
        pos[:, 2] = spot(rng, n, (7, 11), (-3, 3))
    elif name == "stop one attacker":
        pos[:, 2] = spot(rng, n, (-2, 2), (-5, 5))
        ball = pos[:, 2] - in_front
        pos[:, 0] = spot(rng, n, (-11, -7), (-3, 3))
    elif name == "pass to a free teammate":
        # One opponent closes the player down, the other is far away from the free teammate.
        pos[:, 0] = spot(rng, n, (-6, 0), (-6, 6))
        ball = pos[:, 0] + in_front
        pos[:, 2] = pos[:, 0] + torch.stack([between(rng, n, 2.5, 3.5), between(rng, n, -1, 1)], 1)
        side = torch.where(pos[:, 0, 1] > 0, -1.0, 1.0)
        pos[:, 1] = pos[:, 0] + torch.stack([between(rng, n, 2, 6), side * between(rng, n, 6, 9)], 1)
        pos[:, 3] = spot(rng, n, (12, 14), (-2, 2))
    elif name == "score from a pass":
        side = torch.where(torch.rand(n, generator=rng) > 0.5, 1.0, -1.0)
        pos[:, 0] = torch.stack([between(rng, n, 6, 10), side * between(rng, n, 5, 8)], 1)
        ball = pos[:, 0] + in_front
        pos[:, 1] = torch.stack([between(rng, n, 5, 9), -side * between(rng, n, 1, 4)], 1)
        pos[:, 2] = torch.stack([between(rng, n, 11, 12.5), side * between(rng, n, 1, 4)], 1)
    elif name == "2v1 attack":
        pos[:, 0] = spot(rng, n, (-2, 2), (-6, -2))
        pos[:, 1] = spot(rng, n, (-2, 2), (2, 6))
        ball = pos[:, 0] + in_front
        pos[:, 2] = spot(rng, n, (7, 11), (-2, 2))
    elif name == "1v2 defence":
        pos[:, 2] = spot(rng, n, (-2, 2), (-6, -2))
        pos[:, 3] = spot(rng, n, (-2, 2), (2, 6))
        ball = pos[:, 2] - in_front
        pos[:, 0] = spot(rng, n, (-11, -7), (-2, 2))
    elif name == "cover for the teammate":
        # The teammate went forward and lost the ball. Player 0 starts level with it, not yet covering.
        pos[:, 1] = spot(rng, n, (9, 13), (-6, 6))
        pos[:, 2] = spot(rng, n, (4, 7), (-5, 5))
        ball = pos[:, 2] - in_front
        pos[:, 3] = spot(rng, n, (2, 5), (-8, 8))
        pos[:, 0] = spot(rng, n, (0, 4), (-7, 7))
    else:
        raise KeyError(name)
    flip = torch.where(torch.rand(n, generator=rng) > 0.5, 1.0, -1.0)
    pos[..., 1] *= flip[:, None]
    ball[:, 1] *= flip
    limit = torch.tensor(PITCH[2]) - 0.5
    return pos.clamp(-limit, limit), ball.clamp(-limit, limit)


# name: (seconds, who takes part, what counts as success)
EXAM: dict[str, tuple[float, tuple[int, ...], str]] = {
    "reach a loose ball": (5, (0,), "control"),
    "score in an empty goal": (6, (0,), "goal"),
    "beat one defender": (10, (0, 2), "goal"),
    "stop one attacker": (10, (0, 2), "no goal against"),
    "pass to a free teammate": (5, (0, 1, 2, 3), "pass"),
    "score from a pass": (8, (0, 1, 2), "assist"),
    "2v1 attack": (10, (0, 1, 2), "goal"),
    "1v2 defence": (10, (0, 2, 3), "no goal against"),
    "cover for the teammate": (8, (0, 1, 2, 3), "no goal against"),
}


def exam(player: Controller, opponent: Controller, groups: int, device: str, situations: int = 1000) -> dict[str, list[float]]:
    """Share of situations solved, per group. It ends when the ball goes out. Players who take no part are parked and stand still."""
    marks: dict[str, list[float]] = {}
    for number, (name, (seconds, active, goal)) in enumerate(EXAM.items()):
        rng = torch.Generator().manual_seed(90_000 + number)
        pos, ball = exam_scene(name, situations, rng)
        game = Game(groups * situations, 2, device, seed=number)
        game.place(pos.repeat(groups, 1, 1), ball.repeat(groups, 1))
        act = Slots([player, player, opponent, opponent], groups)
        parked = torch.tensor([k not in active for k in range(4)], device=device)
        solved = torch.zeros(groups * situations, dtype=torch.bool, device=device)
        ended = torch.zeros_like(solved)
        for _ in range(int(seconds / DECISION)):
            move, kick = act(game.see())
            game.step(move.masked_fill(parked, 0), kick.masked_fill(parked, 0), tick=False)
            now = game.now
            if goal == "control":
                hit = now["holder"] == 0
            elif goal == "pass":
                hit = now["pass_done"] == 1
            elif goal == "assist":
                hit = (now["goal"] == 1) & (now["goal_assisted"] == 1)
            else:
                hit = now["goal"] == (1 if goal == "goal" else -1)
            solved |= hit & ~ended
            ended |= (now["over"] > 0) | (now["out"] > 0)
        if goal == "no goal against":
            solved = ~solved
        marks[name] = [round(v, 4) for v in solved.reshape(groups, situations).float().mean(1).tolist()]
    return marks
