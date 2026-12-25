"""Play against a pilot, with that pilot's own rules: python scripts/pilots/play.py runs/ruleP, open localhost:8131"""
import json, os, sys, types
from http.server import ThreadingHTTPServer
from pathlib import Path
os.environ.setdefault("PORT", "8131")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
OLD = ROOT / "runs" / "site_before_twovstwo"  # the page of that time: the website of today only knows today's rules
wanted, sys.argv = sys.argv[1:], sys.argv[:1]  # the old server takes its first argument for a port
serve = types.ModuleType("serve")
serve.__file__ = str(ROOT / "scripts" / "serve.py")
exec(compile((OLD / "serve.py").read_text(encoding="utf-8"), str(OLD / "serve.py"), "exec"), serve.__dict__)  # keeps play off the graphics card
run = (ROOT / (wanted[0] if wanted else "runs/ruleP")).resolve()
if (run / "rules.json").exists(): serve.PHYSICS.update(json.loads((run / "rules.json").read_text()))
generations = serve.catalogue
def catalogue():
    found = []
    for stage, label in (("1000", "fully trained"), ("0350", "after 35% of training"), ("0100", "after 10% of training"), ("0020", "after 2% of training")):
        for file in sorted(run.glob(f"seed*/{stage}.pt")):
            name = file.relative_to(ROOT).as_posix()
            found.append({"id": name, "twin": name, "label": f"Test player {file.parent.name[4:]}, {label}"})
    return found + generations()[-2:]  # the scripted bot and the untrained player
serve.catalogue = catalogue
class Handler(serve.Handler):
    def do_GET(self):
        file = (OLD / "web" / (self.path.split("?")[0].strip("/") or "index.html")).resolve()
        if OLD / "web" in file.parents and file.is_file(): return self.reply(file.read_bytes(), serve.TYPES[file.suffix])
        super().do_GET()
if __name__ == "__main__":
    print(f"Open http://localhost:{serve.PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", serve.PORT), Handler).serve_forever()
