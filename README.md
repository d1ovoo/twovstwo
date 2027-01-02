<div align="center">
  <br />
  <a href="https://twovstwo.vercel.app">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg" />
      <img src="docs/assets/logo-light.svg" alt="twovstwo" width="340" />
    </picture>
  </a>

  <p><strong>Neural networks that taught themselves 2v2 football. Play them in your browser.</strong></p>

  <p>
    <a href="https://twovstwo.vercel.app">Play live</a> ·
    <a href="https://twovstwo.vercel.app/benchmark.html">Benchmark</a> ·
    <a href="#how-it-works">How it works</a> ·
    <a href="#run-locally">Run locally</a> ·
    <a href="#training">Training</a>
  </p>

  <br />

  <a href="https://twovstwo.vercel.app">
    <img src="docs/assets/demo.gif" alt="Live 2v2 match between Kraken and Hydra running in the browser" width="820" />
  </a>

  <p><sub>Kraken (3,496 Elo) vs Hydra (3,345 Elo) — running live in the browser with no server.</sub></p>
</div>

<br />

Neural networks that started clueless and learned 2v2 football by playing each other: **36.6 billion decisions** each across **32.2 hours** of GPU self-play. Play with or against sixteen checkpoints in your browser, inspect a network's activations while it plays, and scrub through the entire training run.

| Decisions trained | Training time | Playable AIs | Network size | Top Elo |
| :---: | :---: | :---: | :---: | :---: |
| **36.6 billion** / net | **32.2 hours** | **16** (Snail → Kraken) | **82,463** weights | **3,496** (vs 700 human avg) |

---

## Showcase

### Inside the network
Inspect every layer in real time as a player reads the pitch — 33 continuous inputs through two 256-neuron hidden layers into movement direction and kick probabilities — alongside live match stats.

<p align="center">
  <img src="docs/assets/network.png" alt="Live neural network activations and match statistics" width="860" />
</p>

### 32 hours of self-play
Scrub across 220 measured checkpoints (116 simulated years of football per network) to watch passing, spacing, shooting, and Elo emerge from scratch.

<p align="center">
  <img src="docs/assets/training.png" alt="Training progression over 36.6 billion decisions with animal milestones and match metrics" width="860" />
</p>

### 96,000-match duel matrix & LLM benchmark

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://twovstwo.vercel.app/#duels">
        <img src="docs/assets/duels.png" alt="16x16 head-to-head win-rate matrix across 96,000 matches" />
      </a>
      <p align="center"><sub><strong>Head-to-head duels</strong> — 16×16 win-rate matrix across 96,000 simulated matches.</sub></p>
    </td>
    <td width="50%" valign="top">
      <a href="https://twovstwo.vercel.app/benchmark.html#teams">
        <img src="docs/assets/benchmark.png" alt="Elo leaderboard comparing self-play neural networks against LLM-written teams" />
      </a>
      <p align="center"><sub><strong>AI model benchmark</strong> — self-play networks vs hand-coded teams written by frontier LLMs.</sub></p>
    </td>
  </tr>
</table>

---

## How it works

- **The game** (`football/game.py`) runs 4,096 matches at once on the GPU. A match lasts 60 seconds, and every player decides ten times a second where to run and whether to kick.
- **The players** (`football/players.py`) are compact networks: 33 inputs (positions and velocities of players and the ball), two hidden layers of 256 neurons, and movement + kick outputs. Each player controls only itself, so passing and positioning had to be discovered.
- **The training** (`football/learn.py`) is self-play with PPO. A coach adjusted the training recipe along the way, and head-to-head win rate decided what stayed.
- **The website** (`web/`) is plain static files with no server and no build step. Both the physics engine and the neural networks run directly in the browser; `tests/test_web.py` verifies step-by-step parity with the Python training environment.
- **Visits** (`web/js/track.js`) are counted without cookies, and no names or IP addresses are stored — only which AI was played, match outcome, duration, country, and referrer. Wins against Kraken or Hydra are saved as full match replays.

---

## Run locally

The browser demo needs no build step and no GPU:

```bash
python -m http.server 8130 --directory web
```

Open [http://localhost:8130](http://localhost:8130).

---

## Training

Run everything from the repository root in PowerShell on a machine with an NVIDIA GPU. Training writes to `runs/` (not tracked in git), so commands that evaluate checkpoints require a training run first.

| Goal | Command |
| --- | --- |
| Install dependencies | `uv sync` |
| Serve locally at `localhost:8130` and save matches to `runs/` | `.venv\Scripts\python scripts\serve.py` |
| Play test players at `localhost:8131` | `.venv\Scripts\python scripts\pilots\play.py runs\ruleP` |
| Train and measure generation 1 | `.venv\Scripts\python scripts\coach.py first` |
| Train dribbling players up to a budget share (`0.015` = 15 min) | `.venv\Scripts\python scripts\pilots\dribble.py train 0.28` |
| Name the newest dribbling players | `.venv\Scripts\python scripts\release.py "what is new"` |
| Render a video of the best goals | `.venv\Scripts\python scripts\highlights.py out runs\aims` |
| Test a single coach change | `.venv\Scripts\python scripts\coach.py try coach\a01.json` |
| Train the champion for 1 more hour | `.venv\Scripts\python scripts\champion.py train 1.0` |
| Measure every champion version | `.venv\Scripts\python scripts\champion.py measure` |
| Render a match animation GIF | `.venv\Scripts\python scripts\gif_match.py match.gif runs\gen1\seed11\1000.pt bot` |
| Rate every AI after a new version | `.venv\Scripts\python scripts\elo.py ladder` |
| Rebuild website data (`web/data/`), then commit and push | `.venv\Scripts\python scripts\site.py` |
| Re-measure benchmark challenges after a new AI | `node scripts\benchmark.mjs challenges` |
| Rate LLM-written teams (`web/js/teams/`) | `node scripts\benchmark.mjs teams` |
| Train without a coach (resumes where it stopped) | `.venv\Scripts\python scripts\solo.py train` |
| Compare coached vs uncoached runs | `.venv\Scripts\python scripts\history.py compare` |
| Run the test suite | `.venv\Scripts\python -m pytest` |

> **Stopping a training run:** create an empty file named `STOP` inside that run's folder. The run saves cleanly and exits, and the same command resumes it later. Avoid force-killing from Task Manager while CUDA kernels are active.

---

## Project layout

- `football/` — GPU game simulation (`game.py`), networks (`players.py`), PPO self-play (`learn.py`), evaluation (`arena.py`, `report.py`)
- `coach/` — coach experiment configs, fixed settings, Elo snapshots, and run logs
- `scripts/` — training runners, Elo rating, highlight rendering, and `site.py` for exporting website data
- `web/` — static browser demo, neural network visualizer, benchmark page, and quantized model weights
- `tests/` — physics, training, Elo, and Python↔JS browser parity tests (requires Node)

---

## License

[MIT](LICENSE)
