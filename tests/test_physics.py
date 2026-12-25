"""Ball, players, lines, goals, restarts and fairness."""

import math

import pytest
import torch

from football.game import CORNER, FREE_KICK, GOAL_KICK, KICK_IN, MATCH, OBS, PHYSICS, Game

FAR = [[-14.0, -9.0], [-14.0, 9.0], [14.0, 9.0], [14.0, -9.0]]


def alone(ball, vel, matches=1, per_team=2, **kw):
    g = Game(matches, per_team, **kw)
    g.place(FAR if per_team == 2 else [[-9.0, -6.0], [9.0, 6.0]], ball, 0.0, vel)
    return g


def test_ball_rolls_as_far_as_the_formula():
    g = alone([-10.0, 5.0], [9.0, 0.0])
    for _ in range(10):
        g.step(0, 0)
    expected = 9.0 * (1 - math.exp(-0.6)) / 0.6
    assert g.now["ball"][0, 0].item() + 10 == pytest.approx(expected, rel=0.01)


def test_ball_never_gains_speed_and_never_stays_out():
    n = 20000
    torch.manual_seed(0)
    ball = (torch.rand(n, 2) * 2 - 1) * torch.tensor([14.0, 9.0])
    vel = torch.nn.functional.normalize(torch.randn(n, 2), dim=1) * 25
    g = Game(n, 2)
    g.place(FAR, ball, 0.0, vel)
    last = vel.norm(dim=1)
    ended, outs = torch.zeros(n, dtype=torch.bool), torch.zeros(5, dtype=torch.long)
    for _ in range(60):
        g.step(0, 0)
        ended |= g.now["over"] > 0
        b, speed = g.now["ball"], g.now["ball_vel"].norm(dim=1)
        assert (b[:, 0].abs() <= 15.2 + 1e-4).all() and (b[:, 1].abs() <= 10.2 + 1e-4).all()
        assert (speed <= last + 1e-3)[~ended].all()
        last = speed.clone()
        outs += torch.bincount(g.now["out"], minlength=5)
    assert 0 < ended.sum() < n and (outs[1:4] > 100).all()


@pytest.mark.parametrize("y, scored", [(0.0, True), (2.7, True), (3.3, False), (-2.7, True), (-6.0, False)])
@pytest.mark.parametrize("side", [1, -1])
def test_goal_only_between_the_posts(y, scored, side):
    g = alone([12.0 * side, y], [15.0 * side, 0.0])
    goals = 0
    for _ in range(5):
        g.step(0, 0)
        goals += g.now["goal"][0].item()
    assert goals == (side if scored else 0)
    assert g.now["score"][0].tolist() == ([1, 0] if goals > 0 else [0, 1] if goals < 0 else [0, 0])


def test_top_speed_is_lower_with_the_ball():
    free = alone([0.0, 0.0], [0.0, 0.0])
    for _ in range(15):
        free.step(1, 0)
    assert free.now["vel"][0, 0, 0].item() == pytest.approx(6.0, rel=0.01)
    assert free.now["vel"][0, 2, 0].item() == pytest.approx(-6.0, rel=0.01)  # own right is the other way
    dribble = Game(1, 2)
    dribble.place([[-10.0, 0.0], *FAR[1:]], [-9.2, 0.0])
    for _ in range(20):
        dribble.step(torch.tensor([[1, 0, 0, 0]]), 0)
    assert dribble.now["vel"][0, 0, 0].item() == pytest.approx(4.8, rel=0.05)
    assert (dribble.now["ball"][0] - dribble.now["pos"][0, 0]).norm() < 1.1, "running straight keeps the ball"


@pytest.mark.parametrize("kind, speed", [(1, 9.0), (2, 14.0)])
def test_kick_goes_from_player_through_ball(kind, speed):
    g = Game(1, 2)
    g.place([[0.0, 0.0], *FAR[1:]], [0.6, 0.6])
    g.step(0, torch.tensor([[kind, 0, 0, 0]]), substeps=1)
    v = g.now["ball_vel"][0]
    assert v.norm().item() == pytest.approx(speed, rel=0.02)
    assert v[0].item() == pytest.approx(v[1].item(), rel=1e-4)


@pytest.mark.parametrize("move, angle", [(0, 0), (1, 0), (2, 27.2), (3, 56.3), (4, 90), (5, 0), (7, -56.3)])
@pytest.mark.parametrize("player", [0, 2])
def test_pressing_a_direction_turns_the_kick_but_never_backwards(move, angle, player):
    # The ball is straight ahead, as the kicker's own team sees it.
    side = 1 if player == 0 else -1
    g = Game(1, 2, physics={"aim": 1.5})
    spots = [list(p) for p in FAR]
    spots[player] = [0.0, 0.0]
    g.place(spots, [0.8 * side, 0.0])
    moves, kicks = torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long)
    moves[0, player], kicks[0, player] = move, 1
    g.step(moves, kicks, substeps=1)
    v = g.now["ball_vel"][0] * side
    assert v.norm().item() == pytest.approx(9.0, rel=0.03)
    assert math.degrees(math.atan2(v[1], v[0])) == pytest.approx(angle, abs=2)


def test_a_player_cannot_hammer_the_ball():
    # The ball is held in front of the player, who asks to kick all the time.
    g = Game(1, 2)
    g.place([[0.0, 0.0], *FAR[1:]], [0.8, 0.0])
    for _ in range(20):
        g.now["ball"][0], g.now["ball_vel"][0] = torch.tensor([0.8, 0.0]), 0.0
        g.now["pos"][0, 0] = 0.0
        g.step(0, torch.tensor([[1, 0, 0, 0]]))
    assert 4 <= g.now["stats"][0, 0, 13] <= 5, "2 seconds allow a kick every half second"


def test_kick_needs_reach():
    g = Game(1, 2)
    g.place([[0.0, 0.0], *FAR[1:]], [0.95, 0.0])
    g.step(0, 2)
    assert g.now["ball_vel"][0].norm() == 0


def test_a_receiver_can_stop_a_pass():
    g = Game(1, 2)
    g.place([[0.0, 0.0], *FAR[1:]], [-6.0, 0.0], 0.0, [9.0, 0.0])
    for _ in range(20):
        g.step(0, 0)
    assert (g.now["ball"][0] - g.now["pos"][0, 0]).norm() < 1.0


def test_players_stay_apart_and_inside():
    n = 2000
    g = Game(n, 2, seed=3)
    torch.manual_seed(1)
    for _ in range(100):
        g.step(torch.randint(0, 9, (n, 4)), torch.randint(0, 3, (n, 4)))
        p = g.now["pos"]
        assert (p[..., 0].abs() <= 16 + 1e-4).all() and (p[..., 1].abs() <= 11 + 1e-4).all()
    gaps = torch.cdist(p, p) + torch.eye(4) * 9
    assert gaps.min() > 0.8


def mirror_run(flip, device="cpu", swap=False, steps=80, n=500):
    """Plays random actions from random places, then the same thing mirrored."""
    torch.manual_seed(5)
    scale = torch.tensor([14.0, 9.0])
    pos, ball = (torch.rand(n, 4, 2) * 2 - 1) * scale, (torch.rand(n, 2) * 2 - 1) * scale
    ball_vel = torch.randn(n, 2) * 5
    moves = [torch.randint(0, 9, (n, 4)) for _ in range(steps)]
    kicks = [torch.randint(0, 3, (n, 4)) for _ in range(steps)]
    order = [2, 3, 0, 1] if swap else [0, 1, 2, 3]
    a, b = Game(n, 2, device), Game(n, 2, device)
    a.place(pos, ball, 0.0, ball_vel)
    b.place(pos[:, order] * flip, ball * flip, 0.0, ball_vel * flip)
    same = torch.ones(n, dtype=torch.bool, device=a.move.device)
    for m, k in zip(moves, kicks):
        a.step(m, k)
        if not swap:  # mirrored up-down: directions 2..8 become 8..2
            m = torch.where(m > 1, 10 - m, m)
        b.step(m[:, order], k[:, order])
        same &= (a.now["over"] == 0) & (b.now["over"] == 0)
    return a, b, same, order


def test_swapping_teams_changes_nothing():
    a, b, same, order = mirror_run(torch.tensor([-1.0, -1.0]), swap=True)
    gap = (a.now["ball"] + b.now["ball"]).norm(dim=1)[same]
    assert same.sum() > 200 and (gap < 0.01).float().mean() > 0.99
    assert torch.allclose(a.now["stats"][same][:, 0].sum(0), b.now["stats"][same][:, 1].sum(0), rtol=0.01, atol=1)


def test_mirroring_up_down_changes_nothing():
    a, b, same, _ = mirror_run(torch.tensor([1.0, -1.0]))
    gap = (a.now["ball"] - b.now["ball"] * torch.tensor([1.0, -1.0])).norm(dim=1)[same]
    assert same.sum() > 200 and (gap < 0.01).float().mean() > 0.99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_cpu_and_gpu_agree():
    a, _, sa, _ = mirror_run(torch.tensor([1.0, -1.0]), steps=30)
    b, sb = gpu_run()
    gap = (a.now["ball"] - b.now["ball"].cpu()).norm(dim=1)[sa & sb.cpu()]
    assert (gap < 0.01).float().mean() > 0.98


def gpu_run():
    torch.manual_seed(5)
    n, steps, scale = 500, 30, torch.tensor([14.0, 9.0])
    pos, ball = (torch.rand(n, 4, 2) * 2 - 1) * scale, (torch.rand(n, 2) * 2 - 1) * scale
    ball_vel = torch.randn(n, 2) * 5
    moves = [torch.randint(0, 9, (n, 4)) for _ in range(steps)]
    kicks = [torch.randint(0, 3, (n, 4)) for _ in range(steps)]
    g = Game(n, 2, "cuda:0")
    g.place(pos, ball, 0.0, ball_vel)
    same = torch.ones(n, dtype=torch.bool, device="cuda:0")
    for m, k in zip(moves, kicks):
        g.step(m, k)
        same &= g.now["over"] == 0
    return g, same


def test_smaller_physics_steps_barely_matter():
    ends = []
    for dt, substeps in ((0.01, 10), (0.005, 20)):
        g = Game(1, 2, physics={"dt": dt})
        g.place([[-10.0, 0.0], [0.0, 3.0], *FAR[2:]], [-9.2, 0.0])
        for t in range(30):
            g.step(torch.tensor([[1, 0, 0, 0]]), torch.tensor([[1 if t == 10 else 0, 0, 0, 0]]), substeps)
        ends.append(g.now["ball"][0].clone())
    assert (ends[0] - ends[1]).norm() < 0.15


def test_a_decision_in_pieces_is_the_same_decision():
    torch.manual_seed(7)
    whole, pieces = Game(200, 2, seed=9), Game(200, 2, seed=9)
    for _ in range(100):
        m, k = torch.randint(0, 9, (200, 4)), torch.randint(0, 3, (200, 4))
        whole.step(m, k)
        for n in range(5):
            pieces.step(m, k, 2, tick=n == 4, begin=n == 0)
        going = whole.now["score"].sum(1) == 0
    assert going.sum() > 150 and torch.allclose(whole.now["ball"][going], pieces.now["ball"][going], atol=1e-3)


def test_match_lasts_sixty_seconds_and_restarts():
    g = Game(3, 2)
    for t in range(MATCH):
        g.step(0, 0)
        assert (g.now["over"] == (2 if t == MATCH - 1 else 0)).all()


def test_kick_off_is_fair():
    g = Game(1000, 2, seed=2)
    p = g.now["pos"]
    assert torch.allclose(p[:, :2], -p[:, 2:]) and (p[:, :2, 0] < 0).all() and (g.now["ball"] == 0).all()


def test_view_holds_only_positions_and_speeds_from_the_own_side():
    g = Game(200, 2, seed=4)
    torch.manual_seed(2)
    for _ in range(20):
        g.step(torch.randint(0, 9, (200, 4)), 0)
    a = g.see().clone()
    keep = {n: g.now[n].clone() for n in ("pos", "vel", "ball", "ball_vel")}
    # Everything the players must not know: score, clock, who touched it, passes in flight.
    for name in ("score", "clock", "touch", "holder", "near", "passer", "last_from", "chain", "stats"):
        g.now[name].fill_(1)
    assert torch.equal(a, g.see())
    # The other team sees the same scene from its own side.
    order = [2, 3, 0, 1]
    for name in ("pos", "vel"):
        g.now[name].copy_(-keep[name][:, order])
    for name in ("ball", "ball_vel"):
        g.now[name].copy_(-keep[name])
    assert torch.allclose(a, g.see()[:, order], atol=1e-5)
    # Swapping the two opponents' numbers changes nothing.
    for name in ("pos", "vel"):
        g.now[name].copy_(keep[name][:, [0, 1, 3, 2]])
    for name in ("ball", "ball_vel"):
        g.now[name].copy_(keep[name])
    assert torch.allclose(a[:, :2], g.see()[:, :2])
    assert a.shape == (200, 4, OBS)


def test_one_against_one_works():
    g = Game(100, 1, seed=1)
    for _ in range(50):
        g.step(torch.randint(0, 9, (100, 2)), torch.randint(0, 3, (100, 2)))
    assert (g.see()[..., 17:21] == 0).all() and (g.see()[..., 25:] == 0).all()
    assert (PHYSICS["goal_half"], PHYSICS["hard"], PHYSICS["aim"]) == (3.0, 14.0, 1.5)


def send_out(ball, vel, toucher, spots=((-3.0, -3.0), (-6.0, 4.0), (3.0, 3.0), (6.0, -4.0))):
    """Rolls the ball over a line, last touched by the given player, and returns the game right after the restart."""
    g = Game(1, 2)
    g.place([list(p) for p in spots], ball, 0.0, vel)
    g.now["touch"][0] = toucher
    for _ in range(20):
        g.step(0, 0)
        if g.now["out"][0] or g.now["goal"][0]:
            return g
    raise AssertionError("the ball never went out")


@pytest.mark.parametrize("ball, vel, toucher, kind, team, spot", [
    ([2.0, 9.0], [0.0, 8.0], 0, KICK_IN, 1, [2.0, 10.0]),
    ([2.0, -9.0], [0.0, -8.0], 3, KICK_IN, 0, [2.0, -10.0]),
    ([14.0, 6.0], [8.0, 0.0], 1, GOAL_KICK, 1, [12.0, None]),  # shot wide by the attackers
    ([14.0, -6.0], [8.0, 0.0], 2, CORNER, 0, [15.0, -10.0]),  # put behind by the defenders
    ([-14.0, 6.0], [-8.0, 0.0], 2, GOAL_KICK, 0, [-12.0, None]),
    ([-14.0, 6.0], [-8.0, 0.0], 0, CORNER, 1, [-15.0, 10.0]),
])  # fmt: skip
def test_the_other_team_restarts_after_the_ball_goes_out(ball, vel, toucher, kind, team, spot):
    g = send_out(ball, vel, toucher)
    now = g.now
    taker = now["taker"][0].item()
    assert now["out"][0] == kind and taker // 2 == team and now["holder"][0] == taker
    assert now["ball"][0, 0].item() == pytest.approx(spot[0], abs=0.05)
    assert now["ball"][0, 1].item() == pytest.approx(spot[1] if spot[1] is not None else math.copysign(PHYSICS["goal_half"], ball[1]), abs=0.05)
    gaps = (now["pos"][0] - now["ball"][0]).norm(dim=1)
    assert gaps[taker] < PHYSICS["reach"] and gaps.argmin() == taker
    foes = [2, 3] if team == 0 else [0, 1]
    assert (gaps[foes] > 4.5).all()
    # The taker stands behind the ball, so kicking straight ahead sends it into play.
    kick = torch.zeros(1, 4, dtype=torch.long)
    kick[0, taker] = 1
    g.step(0, kick), g.step(0, kick)
    assert g.now["ball_vel"][0].norm() > 6
    for _ in range(5):
        g.step(0, 0)
    assert g.now["out"][0] == 0 and g.now["ball"][0, 0].abs() < 15 and g.now["ball"][0, 1].abs() < 10


def test_opponents_stand_back_wherever_the_ball_goes_out():
    n = 5000
    torch.manual_seed(3)
    ends = torch.rand(n) < 0.5
    ball = torch.stack([torch.rand(n) * 28 - 14, torch.rand(n) * 18 - 9], 1)
    ball = torch.where(ends[:, None], torch.stack([torch.full((n,), 14.9), ball[:, 1]], 1), torch.stack([ball[:, 0], torch.full((n,), 9.9)], 1))
    vel = torch.where(ends[:, None], torch.tensor([9.0, 0.0]), torch.tensor([0.0, 9.0]))
    pos = ball[:, None] + torch.randn(n, 4, 2) * 2 - vel[:, None] * 0.25
    g = Game(n, 2)
    g.place(pos.clamp(torch.tensor([-15.0, -10.0]), torch.tensor([15.0, 10.0])), ball, 0.0, vel)
    g.step(0, 0)
    out = g.now["out"] > 0
    team = g.now["taker"] // 2
    gaps = (g.now["pos"] - g.now["ball"][:, None]).norm(dim=-1)
    foes = torch.where(team[:, None] == 0, gaps[:, 2:], gaps[:, :2])
    assert out.sum() > 1000 and (foes[out] > 4.9).all() and (gaps.gather(1, g.now["taker"].long()[:, None])[out] < 0.9).all()


def kick_in(spots=((0.0, 5.0), (4.0, 0.0), (-9.0, -5.0), (12.0, -8.0)), x=2.0):
    """A kick-in for team 0, taken by player 0, who attacks the goal at (15, 0)."""
    g = send_out([x, 9.0], [0.0, 8.0], 2, spots)
    assert g.now["taker"][0] == 0 and g.now["piece"][0] == KICK_IN
    return g


def test_everyone_has_a_place_at_a_kick_in():
    now = kick_in().now
    ball, mate, goal = now["ball"][0], now["pos"][0, 1], torch.tensor([15.0, 0.0])
    foes = now["pos"][0, 2:]
    guard, mark = (foes[0], foes[1]) if (foes[0] - ball).norm() < (foes[1] - ball).norm() else (foes[1], foes[0])
    assert torch.allclose(guard, ball + torch.nn.functional.normalize(goal - ball, dim=0) * 5, atol=1e-3)
    assert torch.allclose(mate, ball + torch.tensor([-2.285, -4.445]), atol=1e-3), "close, towards their own half"
    assert torch.allclose(mark, mate + torch.nn.functional.normalize(goal - mate, dim=0) * 5, atol=1e-3)
    assert (now["vel"][0, 1:] == 0).all()


@pytest.mark.parametrize("move", range(9))
@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("x", [-14.0, 2.0, 14.0])
def test_a_kick_in_never_goes_straight_out(move, power, x):
    g = kick_in(x=x, spots=((x, 5.0), (4.0, 0.0), (-9.0, -5.0), (12.0, -8.0)))
    g.now["pos"][0, 2:] = torch.tensor([[-14.0, -9.0], [14.0, -9.0]])  # nobody of the other team in the way
    g.step(0, 0)
    g.step(torch.tensor([[move, 0, 0, 0]]), torch.tensor([[power, 0, 0, 0]]))
    assert g.now["ball_vel"][0].norm() > 6
    for _ in range(60):
        g.step(0, 0)
        assert g.now["out"][0] == 0 and g.now["goal"][0] == 0


@pytest.mark.parametrize("corner", [False, True])
def test_a_short_pass_from_a_kick_in_or_corner_reaches_the_teammate(corner):
    g = send_out([14.0, 6.0], [8.0, 0.0], 2, ((13.0, 5.0), (4.0, 0.0), (-9.0, -5.0), (12.0, -8.0))) if corner else kick_in()
    assert g.now["piece"][0] == (CORNER if corner else KICK_IN) and g.now["taker"][0] == 0
    kick, move = torch.tensor([[1, 0, 0, 0]]), torch.tensor([[0 if corner else 6, 0, 0, 0]])
    g.step(0, 0)
    g.step(move, kick)
    for _ in range(15):
        g.step(0, 0)
    assert g.now["holder"][0] == 1 and g.now["out"][0] == 0


@pytest.mark.parametrize("line", ["side", "end"])
def test_everyone_is_in_order_wherever_they_were(line):
    n = 4000
    torch.manual_seed(4)
    pos = (torch.rand(n, 4, 2) * 2 - 1) * torch.tensor([15.0, 10.0])
    ball = torch.stack([torch.rand(n) * 29 - 14.5, torch.full((n,), 10.15)], 1) if line == "side" else torch.stack([torch.full((n,), 15.15), torch.full((n,), 9.0)], 1)
    g = Game(n, 2)
    g.place(pos, ball, 0.0, torch.tensor([0.0, 9.0]) if line == "side" else torch.tensor([9.0, 0.0]))
    g.now["touch"].fill_(2)
    g.step(0, 0, substeps=1)
    now = g.now
    ok = (now["out"] == (KICK_IN if line == "side" else CORNER)) & (now["taker"] < 2)
    assert ok.sum() > 3000
    b, p = now["ball"][ok], now["pos"][ok]
    foes, mate = p[:, 2:], p[torch.arange(len(p)), 1 - now["taker"][ok].long()]
    goal = torch.tensor([15.0, 0.0])
    assert ((foes - b[:, None]).norm(dim=-1) > 4.99).all() and ((foes[:, 0] - foes[:, 1]).norm(dim=-1) > 1.0).float().mean() > 0.99
    to_guard = (foes - (b + torch.nn.functional.normalize(goal - b, dim=1) * 5)[:, None]).norm(dim=-1)
    assert (to_guard.amin(1) < 1e-3).all()
    marker = foes[torch.arange(len(p)), to_guard.argmax(1)]
    assert ((mate - b).norm(dim=1) > 3.9).all() and ((mate - b).norm(dim=1) < 5.1).all() and (mate[:, 0] <= b[:, 0].clamp(min=-14) + 1e-3).all()
    normal = b[:, 0] > -11
    way = torch.nn.functional.normalize(goal - mate, dim=1)
    ahead = ((marker - mate) * way).sum(1)
    assert normal.sum() > 1000 and (ahead[normal] > 4.99).all() and (ahead[normal] < 7.0).all()
    assert ((marker - mate - way * ahead[:, None]).norm(dim=1)[normal] < 0.01).all(), "on the line from the teammate to the goal"


def test_a_kick_in_cannot_be_dribbled():
    g = kick_in()
    ball, taker = g.now["ball"][0].clone(), g.now["pos"][0, 0].clone()
    for _ in range(15):  # the taker and the teammate run at the ball, the teammate also tries to kick it
        g.now["pos"][0, 1] = ball + torch.tensor([0.0, -0.8])
        g.step(torch.tensor([[7, 3, 1, 1]]), torch.tensor([[0, 2, 0, 0]]))
        assert torch.equal(g.now["ball"][0], ball) and torch.equal(g.now["pos"][0, 0], taker) and g.now["piece"][0] == KICK_IN
    g.now["pos"][0, 1] = torch.tensor([-9.0, 0.0])
    g.step(torch.tensor([[7, 0, 0, 0]]), torch.tensor([[1, 0, 0, 0]]))
    assert g.now["piece"][0] > KICK_IN and g.now["ball_vel"][0, 1] < -5
    g.step(torch.tensor([[1, 0, 0, 0]]), 0)
    assert g.now["vel"][0, 0, 0] > 1, "after the kick the taker may run"


def test_opponents_keep_their_distance_until_the_kick():
    g = kick_in()
    for _ in range(30):
        way = g.now["ball"][0] - g.now["pos"][0]
        moves = (torch.round(torch.atan2(-way[:, 1], -way[:, 0]) / (math.pi / 4)).long() % 8 + 1)[None]  # as team 1 sees it
        moves[0, :2] = 0
        g.step(moves, 0)
        assert ((g.now["pos"][0, 2:] - g.now["ball"][0]).norm(dim=1) > 4.9).all()


def test_the_taker_may_not_touch_the_ball_twice():
    for other in (False, True):
        g = kick_in()
        g.step(0, 0), g.step(0, torch.tensor([[1, 0, 0, 0]])), g.step(0, 0)
        if other:  # the teammate plays it in between
            g.now["ball_vel"][0] = 0.0
            g.now["pos"][0, 1] = g.now["ball"][0] + torch.tensor([0.65, 0.0])
            g.step(0, 0)
            g.now["pos"][0, 1] = torch.tensor([-12.0, -8.0])
        g.now["ball_vel"][0] = 0.0
        g.now["pos"][0, 0] = g.now["ball"][0] + torch.tensor([0.0, 0.6])
        g.step(0, 0)
        assert g.now["out"][0] == (0 if other else FREE_KICK)
        assert g.now["taker"][0].item() // 2 == (0 if other else 1)


@pytest.mark.parametrize("ball, vel, toucher, first, then", [
    ([2.0, 9.0], [0.0, 8.0], 2, KICK_IN, KICK_IN), ([14.0, 8.0], [8.0, 0.0], 2, CORNER, GOAL_KICK), ([-14.0, 6.0], [-8.0, 0.0], 2, GOAL_KICK, FREE_KICK),
])  # fmt: skip
def test_a_restart_must_be_taken_within_four_seconds(ball, vel, toucher, first, then):
    g = send_out(ball, vel, toucher)
    assert g.now["piece"][0] == first and g.now["taker"][0] < 2
    kinds = [(g.step(0, 0), g.now["out"][0].item())[1] for _ in range(41)]
    assert not any(kinds[:38]) and [k for k in kinds if k] == [then] and g.now["taker"][0] >= 2
    assert (g.now["ball"][0] - torch.tensor([-15.0, 0.0])).norm() > 5.9


def test_a_kick_in_may_not_go_straight_into_the_goal():
    for touched, expected in ((False, 0), (True, 1)):
        g = send_out([13.0, 9.0], [0.0, 8.0], 2)
        taker = g.now["taker"][0].item()
        assert taker < 2
        kick = torch.zeros(1, 4, dtype=torch.long)
        kick[0, taker] = 1
        g.step(0, 0), g.step(0, kick)
        g.now["ball"][0], g.now["ball_vel"][0] = torch.tensor([14.0, 0.0]), torch.tensor([9.0, 0.0])
        if touched:  # the teammate plays it first
            g.now["pos"][0, 1 - taker] = torch.tensor([13.5, 0.0])
        goals = kind = 0
        for _ in range(5):
            g.step(0, 0)
            goals += g.now["goal"][0].item()
            kind = kind or g.now["out"][0].item()
        assert goals == expected and kind == (0 if touched else GOAL_KICK)


def test_no_line_is_better_for_one_team():
    n = 4000
    g = Game(n, 2, seed=8)
    torch.manual_seed(6)
    for _ in range(300):
        g.step(torch.randint(0, 9, (n, 4)), torch.randint(0, 3, (n, 4)))
    ours, theirs = g.now["stats"][:, :, 15].sum(0).tolist()
    assert ours + theirs > 1000 and abs(ours / (ours + theirs) - 0.5) < 0.04


def test_only_training_restarts_early():
    normal, training = Game(500, 2, seed=1), Game(500, 2, seed=1, restart=0.1)
    count = 0
    for _ in range(50):
        normal.step(0, 0), training.step(0, 0)
        assert (normal.now["over"] == 0).all()
        count += int((training.now["over"] == 2).sum())
    assert 2200 < count < 2800
