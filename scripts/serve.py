"""The website on this computer. Run: .venv/Scripts/python scripts/serve.py [PORT], open localhost:8130

The game and the players run in the browser (web/js), so this only hands out files. Online, Vercel does the same.
Here it also keeps every finished match with a person in it in runs/human_matches.jsonl, for `scripts/elo.py you`.
"""

import json
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = int(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PORT", 8130))
HUMANS = Path(os.environ.get("HUMANS", ROOT / "runs" / "human_matches.jsonl"))


class Handler(SimpleHTTPRequestHandler):
    extensions_map = SimpleHTTPRequestHandler.extensions_map | {".js": "text/javascript", ".woff2": "font/woff2"}

    def __init__(self, *args: object) -> None:
        super().__init__(*args, directory=str(ROOT / "web"))

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send(self, data: object, code: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/api/matches":
            return super().do_GET()
        lines = HUMANS.read_text(encoding="utf-8").splitlines() if HUMANS.exists() else []
        self.send([json.loads(line) for line in lines if line.strip()])

    def do_POST(self) -> None:
        # Only this page may add matches: a web page elsewhere cannot send JSON here without being refused.
        if self.path != "/api/matches" or self.headers.get("Content-Type") != "application/json":
            return self.send({"error": "not found"}, 404)
        try:
            match = json.loads(self.rfile.read(min(10_000, int(self.headers.get("Content-Length", 0)))))
            match = {k: match[k] for k in ("when", "mode", "yellow", "blue", "rules", "code", "with", "against", "ranked", "score") if k in match}
            match["score"] = [int(v) for v in match["score"]]
        except (KeyError, ValueError, TypeError) as problem:
            return self.send({"error": str(problem)}, 400)
        HUMANS.parent.mkdir(parents=True, exist_ok=True)
        with HUMANS.open("a", encoding="utf-8") as file:
            file.write(json.dumps(match) + "\n")
        self.send({"ok": True})

    def log_message(self, *args: object) -> None:
        pass


if __name__ == "__main__":
    print(f"Open http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
