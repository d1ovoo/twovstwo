"""The dribbling rules: an option that leaves the original game exactly as it was."""

import pytest
import torch

from football.game import DRIBBLING, KICK_IN, KICKS, MOVES, OBS, PHYSICS, QUICK, WAITS, S, Game
from football.learn import Fixed, Recipe, Trainer, kick_counts, sent_out, standing_free
from football.players import Bot, Net, decide, move_with, newborn, run, split, with_aims, with_quick_move, with_waits, write_safely

PARKED = [[-14.0, 9.0], [14.0, 9.0]]
ORIGINAL = dict(PHYSICS)
NEAR = DRIBBLING | dict(quick_near=1.7, quick_wait=0.0, quick_dash=0.0)  # until Dribbler 6: a quick move only with the ball and an opponent close


def scene(opponent, physics=DRIBBLING, me=(0.0, 0.0), ball=(0.75, 0.0), **kw):
    """Player 0 with the ball and opponent 2, the other two far away."""
    g = Game(1, 2, physics=physics)
    g.place([list(me), PARKED[0], opponent, PARKED[1]], list(ball), **kw)
    g.now["holder"].fill_(0)
    return g


def test_the_original_rules_are_still_the_default():
    assert (PHYSICS["trap"], PHYSICS["with_ball"], PHYSICS["quick_burst"]) == (5.0, 0.8, 0.0)


@pytest.mark.parametrize("physics, opponent", [(None, [1.8, 0.0]), (NEAR, [2.3, 0.0])])
def test_no_quick_move_with_the_original_rules_or_nobody_close(physics, opponent):
    ends = []
    for kick in (0, QUICK):
        g = scene(opponent, physics)
        g.step([[3, 0, 0, 0]], [[kick, 0, 0, 0]])
        ends.append(torch.cat([g.now["pos"][0].flatten(), g.now["ball"][0], g.now["ball_vel"][0], g.now["rest"][0]]).clone())
    assert torch.equal(*ends)


@pytest.mark.parametrize("move, way", [(1, (1, 0)), (3, (0, 1)), (5, (-1, 0)), (7, (0, -1))])
@pytest.mark.parametrize("team", [0, 1])
def test_a_quick_move_takes_player_and_ball_the_pressed_way(move, way, team):
    side = 1 if team == 0 else -1
    way = torch.tensor(way, dtype=torch.float) * side
    g = Game(1, 2, physics=DRIBBLING)
    me, foe = [0.0, 0.0], (way * -1.6).tolist()  # on the other side, so not in the way
    g.place([me, PARKED[0], foe, PARKED[1]] if team == 0 else [foe, PARKED[0], me, PARKED[1]], (way * 0.75).tolist())
    k = 2 * team
    g.now["holder"].fill_(k)
    kick, press = torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long)
    kick[0, k], press[0, k] = QUICK, move
    g.step(press, kick)
    assert g.now["vel"][0, k] @ way > 0.9 * DRIBBLING["quick_top"] and g.now["pos"][0, k] @ way > 0.08 * DRIBBLING["quick_top"]
    assert g.now["ball"][0] @ way > 1.1 and g.now["holder"][0] == k


def test_no_pass_or_shot_right_after_a_quick_move():
    g = scene([1.6, 0.0], ball=(0.0, 0.75))
    g.step([[3, 0, 0, 0]], [[QUICK, 0, 0, 0]])
    assert g.now["rest"][0, 0].item() == pytest.approx(DRIBBLING["quick_rest"] - 0.1, abs=0.02)
    for _ in range(round(DRIBBLING["quick_rest"] * 10) - 2):
        g.step([[3, 0, 0, 0]], [[2, 0, 0, 0]])
        assert g.now["ball_vel"][0].norm() < 12
    assert g.now["stats"][0, 0, S["kicks"]] == 0
    kicked = 0
    for _ in range(5):
        g.step([[3, 0, 0, 0]], [[2, 0, 0, 0]])
        kicked += g.now["stats"][0, 0, S["kicks"]].item()
    assert kicked > 0


def test_a_quick_move_is_no_pass_and_no_shot():
    g = Game(1, 2, physics=DRIBBLING)
    g.place([[9.0, 0.0], [13.0, 0.5], [7.4, 0.0], PARKED[0]], [9.75, 0.0])  # towards both the teammate and the goal
    g.now["holder"].fill_(0)
    g.step([[1, 0, 0, 0]], [[QUICK, 0, 0, 0]])
    stats = g.now["stats"][0, 0]
    assert g.now["vel"][0, 0, 0] > 0.9 * DRIBBLING["quick_top"] and [stats[S[n]].item() for n in ("shots", "attempts", "kicks")] == [0, 0, 0]


def test_a_restart_can_not_be_taken_with_a_quick_move():
    g = Game(1, 2, physics=DRIBBLING)
    g.place([[0.0, 9.0], PARKED[0], [3.0, 5.0], PARKED[1]], [0.0, 9.6], 0.0, [0.0, 9.0])
    while g.now["out"][0] == 0:
        g.step(0, 0)
    assert g.now["out"][0] == KICK_IN
    before = g.now["ball"].clone()
    for _ in range(10):
        g.step(0, QUICK)
    assert torch.equal(before, g.now["ball"]) and g.now["piece"][0] == KICK_IN


@pytest.mark.parametrize("rules", [NEAR, DRIBBLING])
def test_random_play_stays_sound(rules):
    g = Game(512, 2, seed=3, physics=rules, scatter=1.0)
    torch.manual_seed(1)
    quick, chase, fastest = 0, Bot(), 1.3 * (DRIBBLING["hard"] + PHYSICS["carry"] * PHYSICS["top_speed"])  # a bounce off a body can add a little
    for _ in range(300):
        run_there = chase(g.see())[0]
        kick, waits = torch.randint(0, 4, (512, 4)), g.now["quick"].clone()
        g.step(torch.where(torch.rand(512, 4) < 0.3, torch.randint(0, 9, (512, 4)), run_there), kick)
        now = g.now
        assert torch.isfinite(now["pos"]).all() and now["vel"].norm(dim=-1).max() < 14 and now["ball_vel"].norm(dim=-1).max() < fastest
        assert (now["rest"] <= DRIBBLING["quick_rest"] + 1e-5).all()
        quick += int((((now["used"][:, None] >> torch.arange(4)) & 1).bool() & (kick == QUICK) | (now["quick"] > waits)).sum())
        assert (now["quick"] >= 0).all() and (now["quick"] <= rules["quick_wait"]).all()
    assert quick > 50  # so the quick move is really part of this test


def test_players_learn_the_new_choice_without_forgetting_the_old_ones():
    old = newborn(2, "cpu", [1, 2])
    new = with_quick_move(old, 0.05)
    seen = torch.randn(2, 50, OBS)
    (m0, k0), (m1, k1) = split(run(old, seen)), split(run(new, seen))
    assert k0.shape[-1] == KICKS and k1.shape[-1] == KICKS + 1 and new[-1].shape[-1] == MOVES + KICKS + 1
    assert torch.allclose(m0, m1) and torch.allclose(k0[..., 1] - k0[..., 0], k1[..., 1] - k1[..., 0], atol=1e-5)
    assert torch.allclose((k1[..., QUICK] - k1[..., 0]).exp(), torch.tensor(0.05), atol=1e-4)


FIRST_TIME, CLEAN = DRIBBLING, DRIBBLING | {"first_time": 0.0}


def strike(ball_vel, physics, kick=2):
    """The ball just after player 0 strikes it to the right."""
    g = scene([14.0, -9.0], physics, ball_vel=ball_vel)
    g.step([[1, 0, 0, 0]], [[kick, 0, 0, 0]], substeps=1)
    return g.now["ball_vel"][0].tolist()


@pytest.mark.parametrize("kick", [1, 2])
@pytest.mark.parametrize("ball_vel", [[0.0, 0.0], [5.0, 0.0], [-4.0, 4.0]])
def test_a_ball_no_faster_than_a_player_is_struck_cleanly(ball_vel, kick):
    assert strike(ball_vel, FIRST_TIME, kick) == strike(ball_vel, CLEAN, kick)


def test_a_fast_ball_keeps_its_extra_speed_when_struck():
    clean = strike([-12.0, 0.0], CLEAN)
    assert strike([-12.0, 0.0], FIRST_TIME)[0] == pytest.approx(clean[0] - 6, abs=0.1)
    crossed = strike([0.0, 12.0], FIRST_TIME)
    assert crossed[0] == pytest.approx(clean[0], abs=0.1) and crossed[1] == pytest.approx(6, abs=0.1)


def test_controlling_a_fast_ball_first_gives_a_clean_strike():
    g = scene([14.0, -9.0], FIRST_TIME, ball=(0.85, 0.0), ball_vel=[-12.0, 0.0])
    for _ in range(4):
        g.step([[0, 0, 0, 0]], [[0, 0, 0, 0]])
    g.step([[1, 0, 0, 0]], [[2, 0, 0, 0]], substeps=1)
    assert g.now["ball_vel"][0, 0] > 13


POKE, FREE = DRIBBLING, DRIBBLING | {"poke": 0.0}


@pytest.mark.parametrize("opponent, poked", [([1.3, 0.0], True), ([1.7, 0.0], False), ([1.75, 0.0], False)])
def test_a_ball_closer_to_an_opponent_can_only_be_poked(opponent, poked):
    speeds = []
    for physics in (FREE, POKE):
        g = scene(opponent, physics, ball=(0.8, 0.0))
        g.step([[1, 0, 0, 0]], [[2, 0, 0, 0]], substeps=1)
        speeds.append(g.now["ball_vel"][0].norm().item())
    assert (speeds[1] < 4) if poked else (speeds[0] == speeds[1])


def test_the_player_who_has_the_ball_closest_kicks_as_always():
    ends = []
    for physics in (FREE, POKE):
        g = scene([1.4, 0.0], physics, ball=(0.6, 0.0))
        g.step([[3, 0, 0, 0]], [[2, 0, 0, 0]], substeps=1)
        ends.append(g.now["ball_vel"][0].tolist())
    assert ends[0] == ends[1]


def test_a_kick_in_is_never_only_a_poke():
    g = scene([1.3, 0.0], POKE, ball=(0.8, 0.0))
    g.now["piece"][0], g.now["taker"][0] = KICK_IN, 0
    g.now["pos"][0, 1] = torch.tensor([8.0, 3.0])  # a kick that would roll out goes to the teammate, so not through the taker
    g.step([[1, 0, 0, 0]], [[1, 0, 0, 0]], substeps=1)
    assert g.now["ball_vel"][0].norm() > 6


def test_a_save_that_is_cut_off_leaves_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "state.pt"
    write_safely({"done": 1}, path)

    def cut_off(what, file):
        file.write(b"half")
        raise OSError("power cut")

    monkeypatch.setattr(torch, "save", cut_off)
    with pytest.raises(OSError):
        write_safely({"done": 2}, path)
    assert torch.load(path, weights_only=True) == {"done": 1}


@pytest.mark.parametrize("ball, works", [((0.5, 0.0), True), ((0.8, 0.0), False)])
def test_a_quick_move_is_for_the_player_with_the_ball_not_for_stealing_it(ball, works):
    for rules, bursts in ((NEAR, works), (DRIBBLING, True)):  # now he can burst away without it, but the opponent keeps the ball
        g = scene([1.2, 0.0], rules, ball=ball)
        g.now["holder"].fill_(0 if works else 2)
        g.step([[3, 0, 0, 0]], [[QUICK, 0, 0, 0]], substeps=1)
        assert bool(g.now["used"][0] & 1) == works and bool(g.now["vel"][0, 0, 1] > 3) == bursts
        for _ in range(4):
            g.step([[3, 0, 0, 0]], 0)
        assert g.now["holder"][0] == (0 if works else 2)


@pytest.mark.parametrize("holder", [-1, 1, 2])
def test_no_quick_move_before_the_ball_is_under_control(holder):
    g = scene([1.8, 0.0])
    g.now["holder"].fill_(holder)
    g.step([[3, 0, 0, 0]], [[QUICK, 0, 0, 0]], substeps=1)
    assert g.now["used"][0] == 0


@pytest.mark.parametrize("speed", [0.0, 5.5])
def test_a_quick_move_turns_a_player_but_is_no_sprint(speed):
    g = scene([1.6, 0.0], vel=[[[speed, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]])
    g.step([[3, 0, 0, 0]], [[QUICK, 0, 0, 0]], substeps=1)
    vel = g.now["vel"][0, 0]
    assert vel.norm() == pytest.approx(DRIBBLING["quick_top"], abs=0.2) and vel[1] > 0.7 * DRIBBLING["quick_top"]


def test_a_poke_gives_no_control_so_the_dribbler_can_still_get_away():
    g = scene([1.5, 0.0], ball=(0.7, 0.0))
    g.step([[0, 0, 0, 0]], [[0, 0, 2, 0]], substeps=1)
    assert g.now["used"][0] == 4 and g.now["ball_vel"][0].norm() < 4  # the opponent poked it
    assert g.now["holder"][0] == 0 and g.now["stats"][0, 1, S["kicks"]] == 0
    g.step([[3, 0, 0, 0]], [[QUICK, 0, 0, 0]], substeps=1)
    assert g.now["used"][0] & 1


def test_a_real_kick_still_gives_control():
    g = scene([1.4, 0.0], ball=(0.8, 0.0))
    g.step([[0, 0, 0, 0]], [[0, 0, 2, 0]], substeps=1)
    assert g.now["holder"][0] == 2 and g.now["stats"][0, 1, S["kicks"]] == 1


def test_crowded_practice_starts_have_a_player_under_pressure_and_a_free_teammate():
    g = Game(2000, 2, seed=5, physics=DRIBBLING, scatter=1.0, crowd=1.0)
    now, rows = g.now, torch.arange(2000)
    k = now["holder"].long()
    assert (k >= 0).all() and len(k.unique()) == 4
    far = (now["pos"] - now["ball"][:, None]).norm(dim=-1)
    foes = torch.where((k < 2)[:, None], torch.tensor([2, 3]), torch.tensor([0, 1]))
    mate = torch.tensor([1, 0, 3, 2])[k]
    assert (far[rows, k] < 0.9).all() and (far.gather(1, foes) < 3.01).all() and (far.gather(1, foes) > 0.9).float().mean() > 0.95
    assert (far[rows, mate] > 4).float().mean() > 0.95 and far[rows, mate].max() < 11.01
    assert (now["pos"][..., 0].abs() <= 15).all() and (now["pos"][..., 1].abs() <= 10).all()


def test_matches_that_count_never_start_crowded():
    assert (Game(500, 2, seed=5, physics=DRIBBLING).now["holder"] == -1).all()
    assert (Game(500, 2, seed=5, physics=DRIBBLING, crowd=1.0).now["holder"] == -1).all()  # only random starts can be crowded


@pytest.mark.parametrize("mate, foe, holder, free", [
    ([8.0, 0.0], [0.0, 2.0], 0, 1), ([8.0, 0.0], [4.0, 0.5], 0, 0), ([3.0, 0.0], [0.0, 2.0], 0, 0),
    ([14.9, 0.0], [0.0, 2.0], 0, 0), ([8.0, 0.0], [0.0, 2.0], -1, 0), ([8.0, 0.0], [0.0, 2.0], 1, 0),
])  # fmt: skip
def test_the_nudge_is_only_for_a_teammate_who_stands_free(mate, foe, holder, free):
    for team in (0, 1):
        g = Game(3, 2, physics=DRIBBLING)
        ours, theirs = [[0.0, 0.0], mate], [foe, [-12.0, 8.0]]
        g.place(ours + theirs if team == 0 else theirs + ours, [0.7, 0.0])
        g.now["holder"].fill_(holder if holder < 0 else holder + 2 * team)
        assert standing_free(g.now).tolist() == [free * (1 - 2 * team)] * 3


def test_players_need_a_moment_to_start_and_turn():
    """Slower than in the original game, so that a pass can beat a crowd; and never faster than a quick move."""
    speed = {}
    for name, rules in (("original", {}), ("dribbling", DRIBBLING)):
        g = Game(1, 2, physics=rules)
        g.place([[0.0, 0.0], PARKED[0], [0.0, 9.0], PARKED[1]], [12.0, -8.0], [[6.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        for _ in range(3):  # at full speed to the right, and now to the left
            g.step([[5, 0, 0, 0]], 0)
        speed[name] = g.now["vel"][0, 0, 0].item()
    assert speed["original"] < -2.0 and abs(speed["dribbling"]) < 1.5


def test_kicks_in_a_row_do_not_add_up():
    """A ball already flying away from the player at top speed leaves no faster than a hard kick at full speed."""
    limit = DRIBBLING["hard"] + PHYSICS["carry"] * PHYSICS["top_speed"]
    for coming in (limit, -limit):
        g = Game(1, 2, physics=DRIBBLING)
        g.place([[0.0, 0.0], PARKED[0], [-9.0, 5.0], PARKED[1]], [0.8, 0.0], [[6.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], [coming, 0.0])
        g.step([[1, 0, 0, 0]], [[2, 0, 0, 0]], substeps=1)
        speed = g.now["ball_vel"][0].norm().item()
        assert g.now["used"][0] == 1 and speed < limit + 0.01 and (coming < 0 or speed > limit - 0.3)


def turn_with_ball(rules, foe, team=0, start=(0.0, -0.8)):
    """Presses "up" with the ball at `start`. Returns how far in front of the player it lies after 1.5 s, and its distance to him."""
    side = 1 - 2 * team
    g = Game(1, 2, physics=rules)
    ours, theirs = [[0.0, 0.0], [-14.0 * side, 9.0]], [[c * side for c in foe], [14.0 * side, 9.0]]
    g.place(ours + theirs if team == 0 else theirs + ours, [c * side for c in start])
    g.now["holder"].fill_(2 * team)
    press = torch.zeros(1, 4, dtype=torch.long)
    press[0, 2 * team] = 3
    for _ in range(15):
        g.step(press, 0)
    d = (g.now["ball"][0] - g.now["pos"][0, 2 * team]) * side
    return d[1].item(), d.norm().item()


@pytest.mark.parametrize("team", [0, 1])
@pytest.mark.parametrize("start", [(0.0, -0.8), (0.8, 0.0), (-0.8, 0.0), (0.55, -0.55)])
def test_a_player_with_time_drags_the_ball_around_to_the_side_he_runs_to(team, start):
    ahead, far = turn_with_ball(DRIBBLING, [9.0, -8.0], team, start)
    assert ahead > 0.6 and far < 0.9
    ahead, far = turn_with_ball(DRIBBLING | dict(steer=0.0), [9.0, -8.0], team, start)
    assert far > 2.0  # without it, he runs away from the ball


def test_dragging_the_ball_around_takes_time_and_space():
    ahead, far = turn_with_ball(DRIBBLING, [2.3, 0.0])  # an opponent is close: a pass or a quick move is needed
    assert far > 2.0 or ahead < 0.0
    g = Game(1, 2, physics=DRIBBLING)
    g.place([[0.0, 0.0], [-14.0, 9.0], [9.0, -8.0], [14.0, 9.0]], [0.0, -0.8])
    g.now["holder"].fill_(0)
    for _ in range(4):
        g.step([[3, 0, 0, 0]], 0)
    assert g.now["ball"][0, 1] < g.now["pos"][0, 0, 1]  # still not in front after 0.4 s


def test_the_ball_only_follows_the_player_who_is_closest_to_it():
    g = Game(1, 2, physics=DRIBBLING)
    g.place([[0.0, 0.0], [1.5, 0.0], [-9.0, -8.0], [-14.0, 9.0]], [0.8, 0.0])
    g.now["holder"].fill_(0)
    for _ in range(3):
        g.step([[3, 0, 0, 0]], 0)
    assert g.now["ball"][0, 1] < 0.5


@pytest.mark.parametrize("team", [0, 1])
@pytest.mark.parametrize("line", ["side", "end"])
def test_only_the_team_that_plays_the_ball_over_a_side_line_pays_for_it(team, line):
    side = 1 - 2 * team
    g = Game(1, 2, physics=DRIBBLING)
    ours, theirs = [[8.0 * side, 0.0], [-9.0 * side, -5.0]], [[4.0 * side, -8.0], [-12.0 * side, -8.0]]
    ball, speed = ([8.0 * side, 0.8], [0.0, 25.0]) if line == "side" else ([8.8 * side, 6.0], [25.0 * side, 0.0])
    g.place(ours + theirs if team == 0 else theirs + ours, ball, ball_vel=speed)
    g.now["touch"].fill_(2 * team)
    paid = torch.zeros(1, 2)
    for _ in range(20):
        g.step(0, 0)
        paid += sent_out(g.now, 2)
        if g.now["out"][0] != 0:
            break
    assert g.now["out"][0] != 0
    assert paid[0].tolist() == [float(line == "side" and t == team) for t in (0, 1)]


# The quick move without the need for an opponent, but with a wait before the next one, for players with and without the ball.
WAIT = DRIBBLING


def test_with_a_wait_the_quick_move_works_anywhere_but_only_every_five_seconds():
    g = Game(1, 2, physics=WAIT)
    made = []
    for t in range(120):
        if t % 10 == 0:  # nobody near, the ball at his feet again
            wait = g.now["quick"].clone()
            g.place([[0.0, 0.0], PARKED[0], [9.0, -8.0], PARKED[1]], [0.0, 0.75])
            g.now["quick"].copy_(wait)
            g.now["holder"].fill_(0)
        before = g.now["quick"][0, 0].item()
        g.step([[3, 0, 0, 0]], [[QUICK, 0, 0, 0]])
        if g.now["quick"][0, 0] > before:
            made.append(t)
    assert made[0] == 0 and len(made) == 3 and all(50 <= b - a <= 60 for a, b in zip(made, made[1:]))


def test_the_ball_comes_along_only_for_the_player_who_has_it():
    for holder in (0, 2):
        g = Game(1, 2, physics=WAIT)
        g.place([[0.0, 0.0], PARKED[0], [0.0, 1.4], PARKED[1]], [0.0, 0.8 if holder == 2 else 0.6])
        g.now["holder"].fill_(holder)
        g.step([[1, 0, 0, 0]], [[QUICK, 0, 0, 0]], substeps=1)
        assert g.now["vel"][0, 0, 0] > 3.5 and g.now["quick"][0, 0] > 4.9  # he bursts away either way
        assert (g.now["ball_vel"][0].norm() > 3) == (holder == 0)
        assert bool(g.now["used"][0] & 1) == (holder == 0)


@pytest.mark.parametrize("team", [0, 1])
def test_a_defender_can_burst_the_other_way_at_running_speed(team):
    side, k = 1 - 2 * team, 2 * team
    speeds = []
    for kick in (0, QUICK):
        g = Game(1, 2, physics=WAIT)
        spots = [[0.0, 0.0], PARKED[0], [9.0, -8.0], PARKED[1]]
        g.place(spots if team == 0 else spots[2:] + spots[:2], [5.0, 5.0], 0.0)
        g.now["vel"][0, k, 0] = -5.0 * side
        press, kicks = torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long)
        press[0, k], kicks[0, k] = 1, kick
        g.step(press, kicks)
        speeds.append(g.now["vel"][0, k, 0].item() * side)
    assert speeds[0] < -2 and 0 < speeds[1] <= PHYSICS["top_speed"] + 0.01
    g.now["vel"][0, k, 0] = 6.0 * side  # and it is no sprint for somebody who is already running
    g.now["quick"].zero_()
    g.now["rest"].zero_()
    g.step(press, kicks)
    assert g.now["quick"][0, k] > 4.8 and g.now["vel"][0, k].norm() <= PHYSICS["top_speed"] + 0.01


def test_players_see_who_has_to_wait_and_older_players_play_on_unchanged():
    g = Game(1, 2, physics=WAIT)
    g.place([[0.0, 0.0], [-3.0, 0.0], [6.0, 0.0], [3.0, 0.0]], [1.0, 0.0])
    g.now["quick"][0] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    seen = g.see()
    assert g.sees == OBS + WAITS and seen.shape == (1, 4, OBS + WAITS)
    assert seen[0, 0, OBS:].tolist() == pytest.approx([0.2, 0.4, 0.8, 0.6])  # own, teammate, the opponent nearer the ball, the other
    assert seen[0, 2, OBS:].tolist() == pytest.approx([0.6, 0.8, 0.2, 0.4])
    assert Game(1, 2, physics=NEAR).see().shape[-1] == Game(1, 2).see().shape[-1] == OBS
    old = with_quick_move(newborn(2, "cpu", [1, 2]), 0.05)
    wide = with_waits(old)
    x = torch.randn(2, 50, OBS + WAITS)
    assert torch.allclose(run(old, x), run(old, x[..., :OBS])) and torch.allclose(run(wide, x), run(old, x), atol=1e-6)


def test_the_kick_choice_counts_far_from_the_ball_only_while_a_quick_move_is_possible():
    seen = torch.zeros(3, OBS + WAITS)
    seen[:, 12] = torch.tensor([1.0, 1.0, 0.1])  # far, far, near the ball
    seen[:, OBS] = torch.tensor([0.0, 0.5, 0.5])
    assert kick_counts(seen).tolist() == [1.0, 0.0, 1.0]
    assert kick_counts(seen[:, :OBS]).tolist() == [0.0, 0.0, 1.0]


# A direction of its own for each button.


def test_players_given_separate_aims_play_exactly_as_before():
    old = with_waits(with_quick_move(newborn(2, "cpu", [1, 2]), 0.05))
    new, x = with_aims(old), torch.randn(2, 400, OBS + WAITS)
    a, b = run(old, x), run(new, x)
    assert torch.equal(split(a)[1], split(b)[1])
    for kick in range(KICKS + 1):
        k = torch.full((2, 400), kick)
        assert torch.allclose(move_with(a, k, x), move_with(b, k, x), atol=1e-6)


def test_each_button_uses_its_own_direction_only_when_it_can_do_something():
    logits = torch.zeros(1, 6, MOVES + KICKS + 1 + 2 * MOVES)
    logits[..., 1] = 9.0  # runs to the right
    logits[..., MOVES + KICKS + 1 + 3] = 9.0  # kicks up
    logits[..., MOVES + KICKS + 1 + MOVES + 5] = 9.0  # bursts to the left
    seen = torch.zeros(1, 6, OBS + WAITS)
    kick = torch.tensor([[0, 2, 2, QUICK, QUICK, 1]])
    seen[0, :, 12] = torch.tensor([0.1, 0.1, 1.0, 1.0, 1.0, 0.1])  # the ball near or far
    seen[0, 4, OBS] = 0.6  # still has to wait
    assert move_with(logits, kick, seen).argmax(-1).tolist() == [[1, 3, 1, 5, 1, 3]]
    assert decide(logits, seen)[0].shape == (1, 6)


def test_training_with_separate_aims_learns_from_the_direction_that_was_used():
    PHYSICS.update(DRIBBLING)
    try:
        t = Trainer(Recipe(), Fixed(matches=16, horizon=8, decisions=60_000, aims=True), [1, 2], device="cpu")
        data = t.collect(0.0)
        logits = run(t.actor, data["obs"])
        move = move_with(logits, data["kick"], data["obs"]).gather(-1, data["move"][..., None])[..., 0]
        kick = split(logits)[1].gather(-1, data["kick"][..., None])[..., 0]
        assert torch.allclose(move + kick_counts(data["obs"]) * kick, data["logp"], atol=1e-4)
        before = t.actor[-1].detach().clone()
        t.update(data, 1e-3, 0.01)
        assert (t.actor[-1][..., -2 * MOVES :] != before[..., -2 * MOVES :]).any()
    finally:
        PHYSICS.clear()
        PHYSICS.update(ORIGINAL)


def test_players_with_all_the_new_inputs_can_still_play_under_the_older_rules():
    new = Net(with_aims(with_waits(with_quick_move(newborn(1, "cpu", [1]), 0.05))))
    for rules in ({}, NEAR, DRIBBLING):
        g = Game(3, 2, physics=rules)
        move, kick = new(g.see().reshape(1, 12, g.sees))
        g.step(move.reshape(3, 4), kick.reshape(3, 4))
        assert torch.isfinite(g.now["pos"]).all()
