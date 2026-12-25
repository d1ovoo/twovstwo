import json
import math
import sys

import pytest
import torch

sys.path.insert(0, "scripts")
import elo  # noqa: E402
from football.players import KICKS, Net, decide, newborn, run, split  # noqa: E402


@pytest.mark.parametrize("width,kicks,sees,aims", [(128, KICKS, 29, False), (256, KICKS + 1, 29, False), (256, KICKS + 1, 33, True)])
def test_a_common_shape_changes_nothing_about_how_they_play(width, kicks, sees, aims):
    torch.manual_seed(1)
    net = Net([w + 0.3 * torch.randn_like(w) for w in newborn(2, "cpu", [1, 2], width, kicks, sees, aims)])
    seen = torch.randn(2, 500, 33)
    seen[..., 29:] = torch.rand(2, 500, 4).round()
    before, after = run(net.weights, seen), run(elo.alike(net).weights, seen)
    for choice in range(kicks):
        chosen = torch.full((2, 500), choice)
        from football.players import move_with
        assert torch.allclose(move_with(before, chosen, seen), move_with(after, chosen, seen), atol=1e-4)
    if kicks > KICKS:
        assert torch.allclose(split(before)[1], split(after)[1], atol=1e-4)
    else:
        old = before[..., 9:12].log_softmax(-1)
        assert torch.allclose(old, split(after)[1][..., :3], atol=1e-4) and split(after)[1][..., 3].max() < -40
    assert not (decide(run(elo.alike(net).weights, seen), seen)[1] == 3).any() or kicks > KICKS


def test_the_fit_finds_known_ratings():
    true = {"Rabbit": 1000, "a": 1300, "b": 1450, "c": 600}
    games = []
    names = list(true)
    for n, a in enumerate(names):
        for b in names[n + 1 :]:
            p = 1 / (1 + 10 ** ((true[b] - true[a]) / 400))
            games.append((a, b, [10000 * p, 0, 10000 * (1 - p)]))
    found = elo.fit(names, games)
    assert all(abs(found[n] - true[n]) < 5 for n in true)
    alone = elo.fit(["a", "Rabbit", "c"], [g for g in games if set(g[:2]) in ({"a", "Rabbit"}, {"a", "c"})], {"Rabbit": 1000.0, "c": 600.0})
    assert abs(alone["a"] - 1300) < 5


@pytest.fixture
def table(tmp_path, monkeypatch):
    ratings = {f"n{k}": 200 * k for k in range(13)} | {"Rabbit": 1000}
    (tmp_path / "elo.json").write_text(json.dumps({"rules": elo.rules_code(), "ratings": ratings, "own_share": {"value": 0.5}}))
    monkeypatch.setattr(elo, "OUT", tmp_path / "elo.json")
    return ratings, tmp_path / "humans.jsonl"


@pytest.mark.parametrize("true", [300, 1100, 1900])
def test_a_person_with_a_known_rating_is_found(table, true):
    ratings, file = table
    rng, errors, inside = torch.Generator().manual_seed(true), [], 0
    for person in range(12):
        file.unlink(missing_ok=True)
        for _ in range(30):
            name = elo.rival(file)
            p = 1 / (1 + math.exp(-0.5 * (true - ratings[name]) * elo.SCALE))
            won = torch.rand((), generator=rng).item() < p
            with file.open("a") as f:
                f.write(json.dumps({"mode": "with_ai", "code": elo.rules_code(), "with": name, "against": name, "score": [int(won), int(not won)]}) + "\n")
        me = elo.you(file)
        errors.append(me["rating"] - true)
        inside += me["low"] <= true <= me["high"]
    assert abs(sum(errors) / 12) < 130 and inside >= 8


def test_matches_under_other_rules_or_with_two_people_do_not_count(table):
    _, file = table
    good = {"mode": "with_ai", "code": elo.rules_code(), "with": "Rabbit", "against": "Rabbit", "score": [3, 0]}
    file.write_text("\n".join(json.dumps(good | change) for change in ({}, {"code": "old"}, {"mode": "together"}, {"against": "gone"})))
    assert elo.you(file)["matches"] == 1


def test_ranked_takes_turns_and_leaves_out_ais_who_mostly_draw(table):
    _, file = table
    data = json.loads(elo.OUT.read_text())
    data["draws"] = {"Rabbit": 0.5, "n5": 0.7}  # both are rated 1000, like somebody without matches
    elo.OUT.write_text(json.dumps(data))
    first = elo.rival(file)
    assert first in ("n4", "n6")
    file.write_text(json.dumps({"mode": "with_ai", "code": elo.rules_code(), "with": first, "against": first, "score": [1, 1]}) + "\n")
    assert {first, elo.rival(file)} == {"n4", "n6"}
