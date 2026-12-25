"""Every tracked event has cases that must count and cases that must not."""

import pytest
import torch

from football.game import STATS, Game

OUT = [[13.0, 8.5], [13.0, -8.5]]  # opponents out of the way


class Scene:
    def __init__(self, us, ball, them=OUT, ball_vel=(0.0, 0.0)):
        self.g = Game(1, 2)
        self.g.place([*us, *them], list(ball), 0.0, list(ball_vel))
        self.goals = 0

    def play(self, steps=1, move=(0, 0, 0, 0), kick=(0, 0, 0, 0)):
        """Kicks only happen in the first of the steps."""
        for t in range(steps):
            self.g.step(torch.tensor([move]), torch.tensor([kick if t == 0 else (0, 0, 0, 0)]))
            self.goals += self.g.now["goal"][0].item()
        return self

    def __getitem__(self, name):
        return self.g.now["stats"][0, 0, STATS.index(name)].item()

    def them(self, name):
        return self.g.now["stats"][0, 1, STATS.index(name)].item()


A = [-5.0, 0.0]
BALL = [-4.2, 0.0]


def test_pass_to_teammate_counts():
    s = Scene([A, [3.0, 0.0]], BALL).play(25, kick=(1, 0, 0, 0))
    assert (s["attempts"], s["completed"], s["intercepted"]) == (1, 1, 0)


def test_pass_event_records_where_it_went():
    s = Scene([A, [3.0, 0.0]], BALL)
    seen = []
    for t in range(25):
        s.play(1, kick=(1, 0, 0, 0) if t == 0 else (0, 0, 0, 0))
        if s.g.now["pass_done"][0]:
            seen.append((s.g.now["pass_done"][0].item(), s.g.now["pass_from_at"][0, 0].item(), s.g.now["pass_to_at"][0, 0].item()))
    assert len(seen) == 1 and seen[0][0] == 1 and seen[0][1] < -3 and seen[0][2] > 1.5


def test_too_short_is_not_a_pass():
    s = Scene([A, [-2.4, 0.0]], BALL).play(25, kick=(1, 0, 0, 0))
    assert s["completed"] == 0


def test_kicking_past_a_teammate_next_to_you_is_not_an_attempt():
    s = Scene([A, [-3.2, 1.2]], BALL).play(25, kick=(1, 0, 0, 0))
    assert s["attempts"] == 0 and s["completed"] == 0 and s["kicks"] == 1


def test_bounce_off_a_body_is_not_a_pass():
    s = Scene([[0.0, 0.0], [-7.0, 0.0]], [4.0, 0.0], ball_vel=(-14.0, 0.0)).play(30)
    assert s["attempts"] == 0 and s["completed"] == 0


def test_kick_the_other_way_is_not_a_pass_even_if_it_arrives():
    s = Scene([[-13.0, 0.0], [-5.0, 0.0]], [-13.8, 0.0]).play(30, kick=(2, 0, 0, 0))
    assert s["attempts"] == 0 and s["completed"] == 0


def test_pass_from_a_kick_in_is_counted_separately():
    # An opponent puts the ball out. The nearest of us takes the kick-in, and plays it back to the teammate.
    s = Scene([[0.0, 6.0], [0.0, 2.0]], [0.0, 9.0], ball_vel=(0.0, 8.0))
    s.g.now["touch"][0] = 2
    while not s.g.now["out"][0]:
        s.play()
    assert s["restarts"] == 1 and s.them("restarts") == 0
    s.play(1).play(1, move=(6, 0, 0, 0), kick=(1, 0, 0, 0)).play(24)
    assert (s["attempts"], s["completed"], s["restart_passes"], s["intercepted"]) == (0, 0, 1, 0)
    # The next pass is open play again.
    b, p = s.g.now["ball"][0], s.g.now["pos"][0]
    p[0] = b + torch.tensor([-7.0, 0.0])
    p[1] = b + torch.tensor([0.8, 0.0])
    s.play(25, kick=(0, 1, 0, 0))
    assert (s["attempts"], s["completed"], s["restart_passes"]) == (1, 1, 1)


def test_a_kick_in_at_the_goal_becomes_a_pass_and_never_a_shot():
    for mate in ([13.0, 2.0], [-9.0, 0.0]):
        s = Scene([[12.0, 8.0], mate], [13.0, 9.0], ball_vel=(0.0, 8.0))
        s.g.now["touch"][0] = 2
        while not s.g.now["out"][0]:
            s.play()
        s.play(1).play(15, move=(8, 0, 0, 0), kick=(1, 0, 0, 0))
        assert s["shots"] == 0 and s["restart_passes"] <= 1 and s["kicks"] == 1


def test_shot_on_target_is_not_a_pass():
    s = Scene([[5.0, 0.0], [10.0, 0.5]], [5.8, 0.0]).play(1, kick=(2, 0, 0, 0))
    assert (s["shots"], s["attempts"]) == (1, 0)


def test_opponent_gets_it_first():
    s = Scene([A, [4.0, 0.0]], BALL, [[0.5, 0.0], [13.0, 8.5]]).play(25, kick=(1, 0, 0, 0))
    assert (s["attempts"], s["completed"], s["intercepted"]) == (1, 0, 1)


@pytest.mark.parametrize("opponent_y, counts", [(0.62, 0), (8.5, 1)])
def test_touched_by_an_opponent_on_the_way_is_not_completed(opponent_y, counts):
    s = Scene([A, [4.0, 0.0]], BALL, [[0.0, opponent_y], [13.0, 8.5]]).play(8, kick=(1, 0, 0, 0))
    assert s["attempts"] == 1 and s.g.now["pass_spoiled"][0] == 1 - counts
    # Put the ball at the teammate's feet, so that only the touch on the way makes a difference.
    s.g.now["ball"][0] = torch.tensor([3.2, 0.0])
    s.g.now["ball_vel"][0] = 0.0
    s.play(5)
    assert s.g.now["holder"][0] == 1 and s["completed"] == counts


def test_running_past_the_ball_is_not_control():
    s = Scene([A, [3.0, 1.45]], [-4.2, 0.0]).play(20, move=(0, 3, 0, 0), kick=(1, 0, 0, 0))
    assert s["completed"] == 0


def give_and_score(wait=0):
    s = Scene([[2.0, 0.0], [9.0, 0.0]], [2.8, 0.0])
    s.play(18 + wait, kick=(1, 0, 0, 0))
    return s


def test_goal_from_a_pass_is_an_assist():
    s = give_and_score()
    assert s["completed"] == 1
    s.play(20, move=(0, 1, 0, 0))  # settle behind the ball
    kick_until_goal(s)
    assert s["goals"] == 1 and s["assists"] == 1 and s["passes_before_goals"] == 1


def kick_until_goal(s):
    b, p = s.g.now["ball"][0], s.g.now["pos"][0]
    p[1] = b - torch.tensor([0.8, 0.0])
    b[1] = p[1, 1] = 0.0
    s.play(10, kick=(0, 2, 0, 0))


def test_goal_long_after_the_pass_is_no_assist():
    s = give_and_score(wait=60)
    kick_until_goal(s)
    assert s["goals"] == 1 and s["assists"] == 0


def test_solo_goal_is_no_assist():
    s = Scene([[8.0, 0.0], [0.0, 5.0]], [8.8, 0.0]).play(10, kick=(2, 0, 0, 0))
    assert s["goals"] == 1 and s["assists"] == 0 and s["passes_before_goals"] == 0


def test_own_goal():
    s = Scene([[-12.0, 0.0], [0.0, 5.0]], [-12.8, 0.0]).play(10, kick=(2, 0, 0, 0))
    assert s.goals == -1 and s["own_goals"] == 1 and s["goals"] == 0 and s.them("goals") == 1 and s.them("assists") == 0


def return_pass(wait):
    s = Scene([A, [3.0, 0.0]], BALL).play(17 + wait, kick=(1, 0, 0, 0))
    b, p = s.g.now["ball"][0], s.g.now["pos"][0]
    p[1] = b + torch.tensor([0.8, 0.0])
    return s.play(25, kick=(0, 1, 0, 0))


def test_one_two():
    s = return_pass(0)
    assert s["completed"] == 2 and s["one_twos"] == 1


def test_slow_return_is_not_a_one_two():
    s = return_pass(40)
    assert s["completed"] == 2 and s["one_twos"] == 0


def test_losing_the_ball_ends_the_move():
    s = give_and_score()
    s.g.now["pos"][0, 2] = s.g.now["ball"][0] + torch.tensor([0.0, 0.8])
    s.play(1, kick=(0, 0, 1, 0))
    assert s.g.now["chain"][0] == 0 and s.g.now["last_to"][0] == -1


@pytest.mark.parametrize("mate, both", [([0.0, 2.0], True), ([0.0, 8.0], False)])
def test_both_chase(mate, both):
    s = Scene([[-2.0, 0.0], mate], [0.0, 0.0]).play(3, move=(1, 7, 0, 0))
    assert (s["both_chase"] > 0) == both


@pytest.mark.parametrize("mate, covers", [([-5.0, 0.0], True), ([12.0, 0.0], False), ([-5.0, 9.0], False)])
def test_attack_and_cover(mate, covers):
    s = Scene([[5.0, 0.0], mate], [5.8, 0.0]).play(20)
    assert s["attack_cover"] == (1 if covers else 0)
    assert s["possession"] > 1.5


def test_distance_between_teammates():
    s = Scene([[0.0, -4.0], [0.0, 4.0]], [10.0, 0.0]).play(10)
    assert s["teammate_distance"] == pytest.approx(8.0, rel=0.01)
