# twovstwo

**Play: https://twovstwo.vercel.app**

[![Two AI teams playing on the website, with sixteen AIs to choose from](web/preview.png)](https://twovstwo.vercel.app)

Neural networks that started clueless and learned 2v2 football by playing each other: 36.6 billion decisions each, in 32 hours of training. You can play with and against sixteen of them in your browser, look inside a network while it plays, and go through the whole training.

## How it works

- **The game** (`football/game.py`) runs thousands of matches at once on the graphics card. A match lasts 60 seconds, and every player decides ten times a second where to run and whether to kick.
- **The players** are small networks: 33 numbers in (where everybody and the ball are, and how they move), two layers of 256 neurons, and out come the direction and the kick. Each player only controls itself, so passing had to be discovered.
- **The training** (`football/learn.py`) is self-play with PPO. A coach changed the recipe along the way, and win rate decided what stayed.
- **The website** (`web/`) is only files, with no server and no build step. The game and the networks run in your browser; `tests/test_web.py` checks step by step that it is the same game the players trained in.
- **Visits** are counted (`web/js/track.js`) without cookies, and no names or IP addresses are kept: which AI was played, how it ended, how long the visit was, the country, and the site it came from. A win against Kraken or Hydra is kept as a whole match, so that it can be watched.

## The website on your computer

```
python -m http.server 8130 --directory web
```

Then open http://localhost:8130.

## Training

Run everything from this folder, in PowerShell, on a computer with an NVIDIA graphics card. Training writes to `runs/`, which is not part of this repository, so commands that use trained players need a training run first.

| To do this | Run |
|---|---|
| Install | `uv sync` |
| Open the website at http://localhost:8130 and keep your matches in `runs/` | `.venv\Scripts\python scripts\serve.py` |
| Play the test players, at http://localhost:8131 | `.venv\Scripts\python scripts\pilots\play.py runs\ruleP` |
| Train and measure generation 1 | `.venv\Scripts\python scripts\coach.py first` |
| Train the dribbling players, up to a share of the budget (0.015 is 15 minutes) | `.venv\Scripts\python scripts\pilots\dribble.py train 0.28` |
| Give the newest dribbling players a name | `.venv\Scripts\python scripts\release.py "what is new"` |
| Make a video of the best goals | `.venv\Scripts\python scripts\highlights.py out runs\aims` |
| Test one coach change | `.venv\Scripts\python scripts\coach.py try coach\a01.json` |
| Train the champion for 1 more hour | `.venv\Scripts\python scripts\champion.py train 1.0` |
| Measure every champion version | `.venv\Scripts\python scripts\champion.py measure` |
| Make a match animation | `.venv\Scripts\python scripts\gif_match.py match.gif runs\gen1\seed11\1000.pt bot` |
| Rate every AI after a new version | `.venv\Scripts\python scripts\elo.py ladder` |
| Update the website after that, then commit `web/` and push | `.venv\Scripts\python scripts\site.py` |
| Measure the challenges on the benchmark page again, after a new AI | `node scripts\benchmark.mjs challenges` |
| Rate the teams that language models wrote (`web/js/teams`) | `node scripts\benchmark.mjs teams` |
| Train the model without a coach (continues where it stopped) | `.venv\Scripts\python scripts\solo.py train` |
| Compare the coached and the no-coach run | `.venv\Scripts\python scripts\history.py compare` |
| Run the tests | `.venv\Scripts\python -m pytest` |

**Stopping a training run:** create an empty file called `STOP` in that run's folder. The run saves itself and ends, and the same command continues it later. Don't kill it from Task Manager: on this PC, that has crashed other programs using the graphics card.

## Folders
- `football/`: the game (`game.py`), players (`players.py`), training (`learn.py`), judging and exam (`arena.py`, `report.py`)
- `coach/`: one file per change the coach tries, the fixed settings, and the log
- `scripts/`: training runs, ratings, and `site.py`, which writes the website's data
- `web/`: the website
- `tests/`: checks for the rules, the training and the website (needs Node for the website)
