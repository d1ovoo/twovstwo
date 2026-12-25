import json
import sys

import pytest
import torch

sys.path.insert(0, "scripts")
import football.game as game  # noqa: E402
import solo  # noqa: E402
from football.learn import Fixed  # noqa: E402


@pytest.fixture(autouse=True)
def usual_rules():
    before = dict(game.PHYSICS)
    yield
    game.PHYSICS.clear()
    game.PHYSICS.update(before)


def test_the_no_coach_run_keeps_its_settings_and_its_whole_log(tmp_path):
    small = Fixed(matches=16, horizon=8, decisions=30_000, width=32, versions=10, league=True, aims=True)
    out = tmp_path / "solo"
    assert solo.train(out, small, "cpu", stop_at=0.5)
    recipe = json.loads((out / "run.json").read_text())["recipe"]
    assert recipe["goal"] == recipe["concede"] == 1.0
    assert not any(recipe[k] for k in ("side_out", "outlet", "pass_bonus", "crowd"))
    assert game.PHYSICS["quick_wait"] == 5.0
    # Later changes elsewhere must not reach it.
    assert solo.train(out, Fixed(matches=99), "cpu")
    state = torch.load(out / "state.pt", weights_only=True)
    assert len(state["log"]) == state["done"] and state["log"][-1]["share"] > 0.9
    assert json.loads((out / "run.json").read_text())["fixed"]["matches"] == 16
    assert len(list((out / "seed71").glob("*.pt"))) == 201


def test_a_save_waits_while_another_program_reads_the_old_file(tmp_path, monkeypatch):
    from football.players import write_safely
    file = tmp_path / "state.pt"
    write_safely({"a": 1}, file)
    reading = file.open("rb")
    monkeypatch.setattr("football.players.time.sleep", lambda _: reading.close())
    write_safely({"a": 2}, file)
    assert torch.load(file)["a"] == 2
