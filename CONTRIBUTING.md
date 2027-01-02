# Contributing to twovstwo

Thanks for your interest in contributing to **twovstwo**!

## Getting started

### Browser demo (`web/`)
The website is static HTML, CSS, and ES modules with no build step:

```bash
python -m http.server 8130 --directory web
```

Then open [http://localhost:8130](http://localhost:8130).

### Python simulation & training
Install dependencies with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Running checks

- **Full test suite** (requires Python + Node):
  ```bash
  pytest
  ```
- **Browser engine checks** (Node only):
  ```bash
  node tests/web_check.mjs keys
  node tests/web_check.mjs replay
  node tests/web_check.mjs benchmark
  ```

Keep `web/js/game.js` and `football/game.py` in exact parity — `tests/test_web.py` verifies that browser physics and network inference match the Python training environment step by step.

## Pull requests

1. Fork the repository and create a focused branch from `main`.
2. Keep changes minimal and consistent with the surrounding code style.
3. Run the relevant tests before opening a pull request.
4. Describe what changed and why in the PR description (include screenshots for UI changes).
