"""The game in the browser (web/js) has to be the same game as the one the players trained in. Needs Node."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from football.game import DRIBBLING, MATCH, QUICK, SUBSTEPS, Game
from football.players import Bot, Net, run

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ("ball ball_vel pos vel score used goal over out touch holder near rest quick piece wait taker passer pass_age pass_start pass_restart "
          "pass_spoiled last_from last_to last_age chain cover stats").split()  # fmt: skip
NETS = ROOT / "web" / "data" / "nets"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")


def stored(name: str, sees: int, width: int, outputs: int) -> Net:
    flat, sizes = torch.from_numpy(np.fromfile(NETS / f"{name}.bin", dtype=np.float16).copy()).float(), [sees, width, width, outputs]
    parts = [s for a, b in zip(sizes, sizes[1:]) for s in ((1, a, b), (1, 1, b))]
    return Net([w.reshape(p) for w, p in zip(flat.split([a * b * c for a, b, c in parts]), parts)])


def shape(name: str) -> list[int]:
    return next(n["shape"] for a in json.loads((ROOT / "web/data/site.json").read_text(encoding="utf-8"))["ais"] for n in a["nets"] if n["file"] == f"{name}.bin")


def check(job: dict, folder: Path) -> dict:
    (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")
    done = subprocess.run(["node", str(ROOT / "tests" / "web_check.mjs"), str(folder)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


def flat(game: Game) -> np.ndarray:
    return np.concatenate([game.now[n].float().reshape(game.matches, -1).numpy() for n in FIELDS], 1)


@pytest.mark.parametrize("who", ["trained", "random", "bot"])
@pytest.mark.parametrize("rules", ["quick", "classic"])
def test_every_step_is_the_same(rules: str, who: str, tmp_path: Path) -> None:
    """Each step of the browser game starts from the Python game's state and must end in the same one."""
    torch.manual_seed(3)
    matches, pieces = 6, 5
    game = Game(matches, 2, "cpu", seed=8, physics=DRIBBLING if rules == "quick" else {})
    minds = {"trained": stored("griffin-1", *shape("griffin-1")).sharp(), "bot": Bot()}
    rows, acts = [flat(game)], []
    for _ in range(MATCH):
        if who == "random":
            move, kick = torch.randint(0, 9, (matches, 4)), torch.randint(0, 4, (matches, 4)) * (torch.rand(matches, 4) < 0.5)
        else:
            move, kick = minds[who](game.see().reshape(1, -1, game.sees))
            move, kick = move.reshape(matches, 4), kick.reshape(matches, 4)
        for piece in range(pieces):
            game.step(move, kick, SUBSTEPS // pieces, tick=False, begin=piece == 0)
            acts.append(torch.cat([move, kick, torch.full((matches, 1), int(piece == 0))], 1).float().numpy())
            rows.append(flat(game))
    np.stack(rows).astype(np.float32).tofile(tmp_path / "states.bin")
    np.stack(acts).astype(np.float32).tofile(tmp_path / "acts.bin")
    sizes = {n: int(np.prod(game.now[n].shape[1:])) for n in FIELDS}
    found = check({"kind": "steps", "rules": rules, "matches": matches, "steps": len(acts), "fields": sizes}, tmp_path)
    assert found["steps"] == matches * len(acts)
    # 32-bit and 64-bit numbers fall on different sides of a limit now and then. After a mirrored kick-off both sides can be exactly as near the ball,
    # so who touched it last is a coin toss; everything that moves has to agree far more often.
    counted = max((n for field, n in found["fields"].items() if field in ("touch", "stats")), default=0)
    moving = max((n for field, n in found["fields"].items() if field not in ("touch", "stats")), default=0)
    assert moving <= found["steps"] * 0.0005 and counted <= found["steps"] * 0.01, found
    if who == "trained":
        assert found["restarts"] > 20 and found["goals"] > 5  # otherwise the restarts were not really tested


@pytest.mark.parametrize("name", ["kraken-1", "kraken-2", "hydra-1", "hydra-2", "griffin-1", "griffin-2", "rhino-1", "panther-2", "lynx-1", "rabbit-1", "snail-1", "bot"])
def test_players_decide_the_same(name: str, tmp_path: Path) -> None:
    torch.manual_seed(4)
    game = Game(400, 2, "cpu", seed=5, physics=DRIBBLING)
    for _ in range(40):
        game.step(torch.randint(0, 9, (400, 4)), torch.randint(0, 4, (400, 4)))
    game.now["quick"][::3] = 0
    seen = game.see().reshape(1, -1, game.sees).clone()
    flat(game).astype(np.float32).tofile(tmp_path / "states.bin")
    seen.numpy().astype(np.float32).tofile(tmp_path / "seen.bin")
    if name == "bot":
        move, kick = Bot()(seen)
        want = torch.stack([move[0], kick[0]], 1).float()
    else:
        want = run(stored(name, *shape(name)).weights, seen)[0]
    want.numpy().astype(np.float32).tofile(tmp_path / "want.bin")
    sizes = {n: int(np.prod(game.now[n].shape[1:])) for n in FIELDS}
    found = check({"kind": "players", "name": name, "shape": None if name == "bot" else shape(name), "matches": 400, "fields": sizes, "file": str(NETS / f"{name}.bin")}, tmp_path)
    assert found["seen_off"] < 1e-4 and found["players"] == 1600
    assert found["different"] <= (2 if name == "bot" else 0), found


def test_same_rules() -> None:
    """The settings are written down twice; they must agree, with each other and with what the ratings were measured under."""
    from football.game import PHYSICS

    script = "import('./web/js/game.js').then(g => console.log(JSON.stringify(g.RULES)))"
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, cwd=ROOT, check=True)
    web = json.loads(done.stdout)
    classic = {k: v for k, v in PHYSICS.items() if k != "dt"}
    assert web["classic"] == classic and web["quick"] == classic | DRIBBLING
    assert QUICK == 3


def test_a_key_press_is_one_quick_move_and_everyone_steers_as_they_see_the_pitch() -> None:
    done = subprocess.run(["node", str(ROOT / "tests" / "web_check.mjs"), "keys"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    found = json.loads(done.stdout)
    assert found["timed"] == {"classic": 0, "held": 1, "tapped": 1, "late": 1}  # holding the key is one move, not many
    assert found["wait"][0] > 4.5 and found["wait"][1:] == [0, 0, 0]  # also without the ball, and only for the one who made it
    assert found["heldFor6s"] == [1, 0] and found["ready"] == 0  # ready again, but the key was never let go
    for x, y in found["right"]:
        assert x > 0.5 and y == 0
    for x, y in found["up"]:
        assert y > 0.5 and x == 0


def test_the_website_shows_every_listed_model() -> None:
    data = json.loads((ROOT / "web/data/site.json").read_text(encoding="utf-8"))
    models = json.loads((ROOT / "coach/models.json").read_text(encoding="utf-8"))
    names, listed = [a["name"] for a in data["ais"]], [m["name"] for m in models if not m.get("hidden")]
    assert [h["name"] for h in data["hidden"]] == [m["name"] for m in models if m.get("hidden")] and all(h["elo"] and h["own"] for h in data["hidden"])  # old matches against them still count
    assert sorted(names) == sorted([*listed, "Turtle", "Snail"]) and all(" " not in n for n in names)  # after a release: python scripts/site.py
    assert len(data["games"]) == len(names) * (len(names) - 1) / 2
    drawn = (ROOT / "web/js/animals.js").read_text(encoding="utf-8")
    for ai in data["ais"]:
        assert ai["name"] in drawn and all((NETS / n["file"]).stat().st_size == 2 * weights(n["shape"]) for n in ai["nets"])
    assert len({n["file"] for n in data["ais"][0]["nets"]}) == 2 and data["ais"][0]["chance"] < 1  # nobody meets an exact copy, and long trainings leave less to chance


def test_the_challenges_and_the_written_teams_work_as_described() -> None:
    done = subprocess.run(["node", str(ROOT / "tests" / "web_check.mjs"), "benchmark"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    found = json.loads(done.stdout)
    assert all(share <= 0.05 for key, share in found["still"].items() if key != "alone") and found["still"]["alone"] < 0.4  # doing nothing is not a way to pass
    assert all(found["longest"][k] <= s + 0.01 for k, s in found["seconds"].items())
    assert found["parked"] == 0  # who takes no part stays out of the way
    assert found["off"] < 1e-4
    assert found["wrong"] == [[0, 0, 1], [0, 0, 1], [0, 0, 1], [3, 2, 0]]  # a mistake costs the decision, not the match


def test_the_benchmark_page_is_up_to_date() -> None:
    site, bench = (json.loads((ROOT / "web/data" / f).read_text(encoding="utf-8")) for f in ("site.json", "benchmark.json"))
    assert bench["code"] == site["code"] and bench["challenges"]["names"][0] == site["ais"][0]["name"]  # after a release: node scripts/benchmark.mjs challenges, then teams
    names, folder = {a["name"] for a in site["ais"]}, ROOT / "web/js/teams"
    assert set(bench["challenges"]["names"]) | set(bench["challenges"]["against"]) <= names
    listed = json.loads((folder / "teams.json").read_text(encoding="utf-8"))
    assert [t["file"] for t in bench["teams"]] == [t["file"] for t in listed] and {p.name for p in folder.glob("*.js")} == {t["file"] for t in listed}
    for team in bench["teams"]:
        decisions = 2 * 600 * team["matches"] * len(team["against"])  # two players, ten times a second, for a minute
        assert set(team["against"]) <= names and team["failed"] < 0.001 * decisions  # a rare mistake is the model's own, many mean that something is broken
        code = (folder / team["file"]).read_text(encoding="utf-8")
        assert not re.search(r"\b(import|fetch|XMLHttpRequest|WebSocket|eval|Function|document|window|globalThis|localStorage|process|require)\b|\bself\s*[.\[?]|=\s*self\b", code), team["file"]  # a team only plays; "self" may only be the name of a parameter


def weights(shape: list[int]) -> int:
    sees, width, outputs = shape
    return (sees + 1) * width + (width + 1) * width + (width + 1) * outputs


def test_a_kept_match_is_shown_as_it_was_played() -> None:
    done = subprocess.run(["node", str(ROOT / "tests" / "web_check.mjs"), "replay"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    found = json.loads(done.stdout)
    assert found["off"] <= 0.00051 and found["wrong"] == 0 and set(found["steps"]) == {0}  # half a millimetre, from rounding
    assert found["goals"] > 5 and found["outs"] > 20 and found["bursts"] > 20  # otherwise little was tested
    assert found["size"] == 88032  # the database accepts only this size: 66,022 bytes as text
