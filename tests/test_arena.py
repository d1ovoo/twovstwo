"""Judging, the exam and training bookkeeping. Mistakes here would quietly spoil every comparison."""

import json

import pytest
import torch

from football.arena import EXAM, Slots, contest, exam, exam_scene, summary, win_rate
from football.game import OBS, STATS, Game
from football.learn import FLIP, FLIP_MOVE, Fixed, Recipe, Trainer, ball_within
from football.players import Bot, Net, Still, fresh, newborn, run, split, taking
from scripts.coach import growth


def random_net(groups=1, seed=1):
    return Net(fresh(groups, 12, "cpu", list(range(seed, seed + groups)), 0.01))


class Always:
    def __init__(self, move):
        self.move = move

    def __call__(self, seen):
        full = torch.full(seen.shape[:-1], self.move)
        return full, torch.zeros_like(full)


def test_beginners_kick_in_one_of_ten_decisions():
    kick = split(run(newborn(3, "cpu", [1, 2, 3]), torch.randn(3, 500, OBS)))[1].exp()
    assert kick[..., 1:].sum(-1).mean().item() == pytest.approx(0.10, abs=0.01)
    assert kick[..., 1].mean().item() == pytest.approx(kick[..., 2].mean().item(), abs=0.01)


def test_kick_choices_count_only_near_the_ball():
    g = Game(1, 2)
    g.place([[0.0, 0.0], [2.9, 0.0], [3.1, 0.0], [-9.0, 0.0]], [0.0, 0.0])
    assert ball_within(g.see(), 3.0).tolist() == [[1.0, 1.0, 0.0, 0.0]]
    assert ball_within(g.see(), 1.2).tolist() == [[1.0, 0.0, 0.0, 0.0]]
    # Changing only a far-away player's kick choice must not change what is learned.
    t = Trainer(Recipe(), Fixed(matches=32, horizon=8, decisions=10**5), [1], device="cpu")
    data = t.collect(0.0)
    far = ball_within(data["obs"], 3.0) == 0
    assert 0.2 < far.float().mean() < 1
    before = [w.detach().clone() for w in t.weights]
    results = []
    for shift in (0, 1):
        with torch.no_grad():
            for w, old in zip(t.weights, before):
                w.copy_(old)
        t.optimizer.state.clear()
        torch.manual_seed(4)
        t.update(data | {"kick": torch.where(far, (data["kick"] + shift) % 3, data["kick"])}, 1e-3, 0.01)
        results.append([w.detach().clone() for w in t.weights])
    assert all(torch.equal(a, b) for a, b in zip(*results)) and not torch.equal(results[0][0], before[0])


def test_draw_counts_as_half():
    score = torch.tensor([[[2, 1], [0, 0], [0, 3], [1, 0]]])
    assert win_rate(score).tolist() == [0.625]


def test_each_controller_moves_its_own_players():
    one, two = Always(1), Always(2)
    move, _ = Slots([one, two, two, Always(3)], 5)(torch.zeros(10, 4, OBS))
    assert (move == torch.tensor([1, 2, 2, 3])).all()


def test_stacked_networks_do_not_mix():
    nets, x = random_net(3), torch.randn(3, 7, OBS)
    together = run(nets.weights, x)
    for g in range(3):
        assert torch.allclose(together[g], run(nets.pick([g]).weights, x[g : g + 1])[0], atol=1e-6)


def test_strong_side_wins_from_both_ends():
    good = contest(Bot(), Still(), 2, 100, "cpu")
    bad = contest(Still(), Bot(), 2, 100, "cpu")
    assert (good["win"] > 0.85).all() and (bad["win"] < 0.15).all()
    s = summary(good["stats"][0])
    assert s["goals_per_match"] > 2 and s["conceded_per_match"] < 0.2
    assert s["goals_per_match"] == pytest.approx(good["score"][0, :, 0].float().mean().item(), abs=1e-5)


def test_our_team_plays_half_of_its_matches_from_each_side():
    result = contest(Bot(), Still(), 1, 100, "cpu")
    assert (result["score"][0, :50, 0] > 0).float().mean() > 0.6 and (result["score"][0, 50:, 0] > 0).float().mean() > 0.6
    assert result["stats"][0, :, 1, STATS.index("kicks")].sum() == 0


def test_equal_sides_are_even():
    assert abs(contest(Bot(), Bot(), 1, 600, "cpu")["win"][0].item() - 0.5) < 0.07


def test_still_teammate_only_replaces_one_player():
    alone = contest(Bot(), Still(), 1, 60, "cpu", mate=Still())
    assert alone["win"][0] > 0.5
    assert alone["stats"][0, :, 1, STATS.index("goals")].sum() == 0


@pytest.mark.parametrize("name", EXAM)
def test_exam_scenes_are_legal_and_repeatable(name):
    a = exam_scene(name, 500, torch.Generator().manual_seed(3))
    b = exam_scene(name, 500, torch.Generator().manual_seed(3))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    pos, ball = a
    assert (pos[..., 0].abs() <= 14.5).all() and (pos[..., 1].abs() <= 9.5).all() and (ball[:, 0].abs() <= 14.5).all()
    active = list(EXAM[name][1])
    gaps = torch.cdist(pos[:, active], pos[:, active]) + torch.eye(len(active)) * 9
    assert (gaps.flatten(1).amin(1) > 0.9).float().mean() > 0.95


def test_exam_separates_players_who_can_from_players_who_cannot():
    still, bot = exam(Still(), Bot(), 1, "cpu", 200), exam(Bot(), Bot(), 1, "cpu", 200)
    for name in ("reach a loose ball", "score in an empty goal", "beat one defender", "pass to a free teammate", "score from a pass", "2v1 attack"):
        assert still[name][0] == 0, name
    assert bot["reach a loose ball"][0] > 0.9 and bot["score in an empty goal"][0] > 0.4
    assert bot["stop one attacker"][0] > still["stop one attacker"][0]


def test_the_scripted_bot_takes_restarts_properly():
    g = Game(300, 2, seed=5)
    kinds = torch.zeros(5)
    bot = Bot()
    late, before = 0, torch.zeros(300, dtype=torch.long)
    for _ in range(600):
        g.step(*bot(g.see()))
        late += int(((g.now["out"] > 0) & (before > 0) & (before < 10)).sum())  # a new restart while one was waiting
        before = g.now["piece"].long().clone()
        kinds += torch.bincount(g.now["out"], minlength=5)
    s = g.now["stats"].sum((0, 1))
    assert late == 0 and kinds[1:].sum() > 500
    assert s[STATS.index("restart_passes")] > 0.05 * s[STATS.index("restarts")]
    assert kinds[4] < 0.1 * kinds.sum(), "few second touches"


def test_the_coach_cannot_change_fixed_things(tmp_path):
    for forbidden in ("matches", "decisions", "goal_half", "top_speed"):
        (tmp_path / "r.json").write_text(json.dumps({forbidden: 1}))
        with pytest.raises(ValueError):
            Recipe.load(tmp_path / "r.json")
    assert Recipe().pass_bonus == 0


def test_every_generation_is_compared_with_the_one_before_and_the_first():
    won = {(1, 0): [0.6, 0.7], (2, 0): [0.8, 0.9], (2, 1): [0.55, 0.65]}
    one, two, three = growth(["gen1", "gen2", "gen3"], won)
    assert one == {"name": "gen1", "previous": None, "first": None}
    assert two["previous"] == two["first"] and two["first"]["name"] == "gen1" and two["first"]["mean"] == pytest.approx(0.65)
    assert three["previous"] == {"name": "gen2", "mean": pytest.approx(0.6), "seeds": [0.55, 0.65]}
    assert three["first"] == {"name": "gen1", "mean": pytest.approx(0.85), "seeds": [0.8, 0.9]}


def test_old_opponents_are_not_learned_from_and_rewards_are_shared():
    t = Trainer(Recipe(old_share=0.25, scatter=1.0), Fixed(matches=64, horizon=40, decisions=10**6), [1, 2], device="cpu")
    t.old.append([w.detach().clone() for w in t.actor])
    assert t.agents == 48 * 4 + 16 * 2
    assert set(t.rival.tolist()) == {m * 4 + p for m in range(48, 64) for p in (2, 3)}
    seen = []
    step = t.game.step
    t.game.step = lambda *a, **k: (step(*a, **k), seen.append(t.game.now["goal"].clone()))
    data = t.collect(0.0)
    assert data["obs"].shape == (2, 40 * t.agents, OBS)
    assert torch.isfinite(data["advantage"]).all()
    t.update(data, 1e-3, 0.01)


def test_a_stopped_run_continues_where_it_was(tmp_path):
    def new():
        return Trainer(Recipe(), Fixed(matches=32, horizon=8, decisions=60_000), [1, 2], tmp_path / "run", device="cpu")

    first = new()
    collect, calls = first.collect, []
    first.collect = lambda *h: (calls.append(1), (tmp_path / "run" / "STOP").touch() if len(calls) == 20 else None, collect(*h))[2]
    assert first.train(say=lambda *a, **k: None) is False and first.done_updates == 20
    second = new()
    assert second.train(say=lambda *a, **k: None) is True
    assert second.done_updates == second.updates and len(second.log) == second.updates
    assert (tmp_path / "run" / "seed2" / "1000.pt").exists() and not (tmp_path / "run" / "state.pt").exists()


def test_flipping_left_and_right_matches_the_game():
    """Flipped views and flipped moves must be exactly what the game gives when everything is flipped."""
    rng = torch.Generator().manual_seed(3)
    pos, ball = torch.rand(20, 4, 2, generator=rng) * 14 - 7, torch.rand(20, 2, generator=rng) * 14 - 7
    vel, turn = torch.rand(20, 4, 2, generator=rng) * 4 - 2, torch.tensor([1.0, -1.0])
    here, there = Game(20, 2), Game(20, 2)
    here.place(pos, ball, vel)
    there.place(pos * turn, ball * turn, vel * turn)
    move = torch.randint(0, 9, (20, 4), generator=rng)
    for _ in range(3):
        assert torch.allclose(here.see() * FLIP[: here.sees], there.see(), atol=1e-4)
        here.step(move, torch.zeros_like(move))
        there.step(FLIP_MOVE[move], torch.zeros_like(move))


def test_mirror_makes_players_symmetric():
    gaps = []
    for strength in (0.0, 1.0):
        t = Trainer(Recipe(mirror=strength), Fixed(matches=32, horizon=8, decisions=10**5), [1], device="cpu")
        with torch.no_grad():
            t.actor[-2].add_(torch.randn(t.actor[-2].shape, generator=torch.Generator().manual_seed(5)) * 0.3)
        data = t.collect(0.0)
        for _ in range(15):
            t.update(data, 1e-3, 0.0)
        with torch.no_grad():
            lm, lk = split(run(t.actor, data["obs"]))
            gaps.append(t.lopsided(data["obs"], lm, lk, data["kick"]).mean().item())
    assert 0 <= gaps[1] < 0.5 * gaps[0]


def test_a_finished_stretch_can_continue_with_wider_players_and_a_league(tmp_path):
    fixed = Fixed(matches=32, horizon=8, decisions=60_000, width=48, versions=6, league=True)
    make = lambda: Trainer(Recipe(mirror=0.3), fixed, [1, 2], tmp_path / "run", device="cpu")  # noqa: E731
    t = make()
    assert t.train(0.5, report_every=1e9, save_at=(0.0, 0.5, 1.0), keep_going=True)
    half = t.done_updates
    assert t.actor[0].shape[-1] == 48 and len(t.old) >= 3
    again = make()
    assert again.train(1.0, report_every=1e9, save_at=(0.0, 0.5, 1.0), keep_going=True)
    assert again.done_updates > half and (tmp_path / "run" / "state.pt").exists()
    assert sorted(p.stem for p in (tmp_path / "run" / "seed2").glob("*.pt")) == ["0000", "0500", "1000"]


def test_only_the_taker_of_a_restart_is_taking_it():
    g = Game(1, 2)
    g.place([[0.0, 5.0], [4.0, 0.0], [-9.0, -5.0], [12.0, -8.0]], [2.0, 9.0], 0.0, [0.0, 8.0])
    g.now["touch"][0] = 2
    assert not taking(g.see()).any()
    while not g.now["out"][0]:
        g.step(0, 0)
    assert taking(g.see())[0].tolist() == [k == g.now["taker"][0] for k in range(4)]


def test_sharp_players_follow_their_favourite_action_more_often():
    net = Net(fresh(2, 12, "cpu", [1, 2], 1.0))
    seen = torch.randn(2, 4000, OBS)
    best = split(run(net.weights, seen))[0].argmax(-1)
    usual, sharp = ((who(seen)[0] == best).float().mean().item() for who in (net, net.sharp().pick([0, 1])))
    assert sharp > usual + 0.1


def test_the_nudge_for_standing_free_is_off_by_default_and_fades_to_nothing():
    assert Recipe().outlet == 0.0
    t = Trainer(Recipe(outlet=0.1, outlet_until=0.5, outlet_fade=0.2), Fixed(matches=32, horizon=8, decisions=60_000), [1], device="cpu")
    collect, seen = t.collect, []
    t.collect = lambda helpers, nudge: (seen.append((t.done_updates / t.updates, nudge)), collect(helpers, nudge))[1]
    t.train(say=lambda *a, **k: None)
    assert all(abs(n - 0.1) < 1e-6 for share, n in seen if share <= 0.3)
    assert all(0 < n < 0.1 for share, n in seen if 0.31 < share < 0.49)
    assert all(n == 0 for share, n in seen if share >= 0.5) and seen[-1][0] > 0.9
