"""Puts the newest dribbling players on the play page as a new version: python scripts/release.py "what is new in one sentence" [--name "Lion"]

They get the next free name, one word each. They are measured against the version before under the dribbling rules, for the Results page.
The sentence is only kept in coach/models.json; the page shows names, not descriptions.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "pilots")]
from dribble import DEV, OUT, rules, watch  # noqa: E402
from football.players import Net  # noqa: E402

LIST = ROOT / "coach" / "models.json"
NAMES = ("Lion", "Rhino", "Griffin", "Hydra", "Kraken", "Phoenix", "Dragon", "Titan")


def load(entry: dict) -> Net:
    return Net.join([Net.load(ROOT / entry["file"].format(seed=s), DEV) for s in entry["seeds"]]).sharp()


def main(sentence: str, name: str | None) -> None:
    known = json.loads(LIST.read_text(encoding="utf-8"))
    taken = {e["name"] for e in known}
    name = name or next(n for n in NAMES if n not in taken)
    if name in taken:
        raise SystemExit(f"{name} is taken")
    stage = min(max(p.stem for p in s.glob("*.pt")) for s in OUT.glob("seed*"))
    new = {"name": name, "file": f"{OUT.resolve().relative_to(ROOT).as_posix()}/seed{{seed}}/{stage}.pt", "seeds": [71, 72],
           "when": f"{datetime.now():%d %b, %H:%M}".lstrip("0")}  # fmt: skip
    if any(e["file"] == new["file"] for e in known):
        raise SystemExit("these players are already on the page")
    before = next(e for e in known if len(e["seeds"]) == 2)
    rules(True)
    r = watch(load(new), load(before), 1500, seed=303)
    new |= {"note": sentence, "against": before["name"], "won": round(100 * r["won"]), "lost": round(100 * r["lost"])}
    LIST.write_text(json.dumps([new] + known, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(new["name"], "against", new["against"], "|", {k: round(v, 2) for k, v in r.items()})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--name" else None)
