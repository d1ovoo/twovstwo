"""Self-play training (PPO). Several seeds train side by side, but never share weights, matches or statistics.

`Recipe` is everything the coach may change. `Fixed` is what the coach may not.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch

from football.game import DECISION, KICK_IN, KICKS, OBS, PITCH, ROOT, WAITS, S, Game
from football.players import Net, decide, fresh, move_with, newborn, run, split, write_safely


@dataclass
class Recipe:
    # rewards, shared by the team
    goal: float = 1.0
    concede: float = 1.0
    ball_forward: float = 0.4  # for moving the ball from one end to the other; fades to zero
    near_ball: float = 0.2  # for the nearest teammate closing 10 m to the ball; fades to zero
    fade_until: float = 0.4  # share of training after which both helpers are gone
    pass_bonus: float = 0.0  # if ever above zero, passing is "taught", not discovered
    side_out: float = 0.0  # cost of playing the ball over a side line, for that team only. Taught: under the rules alone it is the safe way out
    outlet: float = 0.0  # per decision, for a teammate standing free while the team has the ball; the other team loses as much. A passing nudge
    outlet_until: float = 0.0  # share of training after which it is gone
    outlet_fade: float = 0.015  # share of training over which it fades out before that
    # opponents and starting situations
    old_share: float = 0.2  # matches against earlier versions of itself
    scatter: float = 0.7  # kick-offs with everything at random places
    crowd: float = 0.0  # share of those that start with a player crowded by both opponents and the teammate free
    restart_after: float = 12.0  # seconds, on average, before training play starts again from somewhere else; 0 never
    # learning
    lr: float = 7e-4
    lr_end: float = 1e-4
    discount: float = 0.99
    trace: float = 0.95
    clip: float = 0.2
    epochs: int = 3
    minibatches: int = 8
    entropy: float = 0.01
    entropy_end: float = 0.002
    mirror: float = 0.0  # how strongly a player must act on the left as it does on the right, and the other way round

    @staticmethod
    def load(path: Path) -> Recipe:
        data = json.loads(path.read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(Recipe)}
        if unknown:
            raise ValueError(f"The coach may not change {sorted(unknown)}")
        return Recipe(**data)


def sent_out(now: dict[str, torch.Tensor], per_team: int) -> torch.Tensor:
    """1 for the team that has just played the ball over a side line, for each match and team. The other team takes the kick-in."""
    by = 1 - now["taker"].long() // per_team
    return torch.nn.functional.one_hot(by.clamp(0, 1), 2).float() * (now["out"] == KICK_IN)[:, None]


def standing_free(now: dict[str, torch.Tensor]) -> torch.Tensor:
    """Per match: 1 if team 0 has the ball in open play and the teammate stands free, -1 if team 1 has, otherwise 0. Two against two only.

    Free: 5 to 14 m from the ball, with no opponent within 1 m of the straight line from the ball.
    """
    pos, ball, k = now["pos"], now["ball"], now["holder"].long()
    rows, dev = torch.arange(len(k), device=k.device), k.device
    mate = pos[rows, torch.tensor([1, 0, 3, 2], device=dev)[k]]  # -1, nobody, is taken out below
    foes = pos[rows[:, None], torch.tensor([[2, 3], [2, 3], [0, 1], [0, 1]], device=dev)[k]]
    line = mate - ball
    far = line.norm(dim=-1)
    to = foes - ball[:, None]
    along = ((to * line[:, None]).sum(-1) / far.clamp(min=1e-3)[:, None] ** 2).clamp(0, 1)
    open_line = ((to - along[..., None] * line[:, None]).norm(dim=-1) > 1.0).all(-1)
    has = (k >= 0) & (now["piece"] == 0) & (now["over"] == 0) & ((pos[rows, k] - ball).norm(dim=-1) < 1.5)
    return (has & open_line & (far > 5) & (far < 14)).float() * torch.where(k < 2, 1.0, -1.0)


@dataclass
class Fixed:
    per_team: int = 2
    matches: int = 1024  # per seed
    horizon: int = 32  # decisions between updates
    decisions: int = 400_000_000  # player decisions per seed: the training budget
    # Only the long champion run changes these.
    width: int = 128  # size of each hidden layer
    versions: int = 25  # how many earlier versions are kept as opponents over the whole budget
    league: bool = False  # also play against earlier versions of the other seeds
    aims: bool = False  # a direction of its own for kicking and for the quick move, only with the quick move


OLD_SLICES = 4  # different old opponents at once
KICK_LEARN = 3.0  # metres; from further away the ball can hardly come within reach during one decision
KICK_CURIOUS = 1.2  # metres
FIRSTS = ("goals", "completed", "assists", "one_twos", "attack_cover")
SAVES = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


def ball_within(obs: torch.Tensor, metres: float) -> torch.Tensor:
    """Whether each player had the ball this near. The view holds the distance up to 3 m, as a share of 3 m."""
    return (obs[..., 12] < metres / 3.0 - 1e-4).float()


def kick_counts(obs: torch.Tensor) -> torch.Tensor:
    """Whether the choice of a kick can matter now: the ball is near, or a quick move is possible anywhere on the pitch."""
    near = ball_within(obs, KICK_LEARN)
    return near if obs.shape[-1] == OBS else torch.maximum(near, (obs[..., OBS] < 1e-4).float())


# What changes sign or place when the pitch is flipped so that left becomes right.
FLIP = torch.ones(OBS + WAITS)
FLIP[[1, 3, 5, 7, 9, 11, 14, 16, 18, 20, 22, 24, 26, 28]] = -1.0
FLIP_MOVE = torch.tensor([0] + [(8 - k) % 8 + 1 for k in range(8)])


def code_version() -> str:
    h = hashlib.sha256()
    for path in sorted((ROOT / "football").glob("*.py")):
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


class Trainer:
    def __init__(self, recipe: Recipe, fixed: Fixed, seeds: list[int], out: Path | None = None, device: str = "cuda:0") -> None:
        self.r, self.f, self.seeds, self.out, self.device = recipe, fixed, seeds, out, device
        self.fast = device.startswith("cuda")
        self.g = len(seeds)
        self.p = 2 * fixed.per_team
        torch.manual_seed(seeds[0])
        self.rng = torch.Generator(device).manual_seed(seeds[0])
        self.game = Game(self.g * fixed.matches, fixed.per_team, device, seed=1000 * seeds[0] + 1, scatter=recipe.scatter, stagger=True,
                         restart=DECISION / recipe.restart_after if recipe.restart_after > 0 else 0.0, crowd=recipe.crowd)  # fmt: skip
        self.actor = newborn(self.g, device, seeds, fixed.width, KICKS + (self.game.world.quick_burst > 0), self.game.sees, fixed.aims)
        self.critic = fresh(self.g, 1, device, seeds, 1.0, fixed.width, self.game.sees)
        self.weights = [w.requires_grad_() for w in self.actor + self.critic]
        self.optimizer = torch.optim.Adam(self.weights, lr=recipe.lr, eps=1e-5, fused=True)
        self.old: list[list[torch.Tensor]] = []

        # In the last matches of each seed, team 1 is an earlier version, whose decisions are not learned from.
        n_old = int(fixed.matches * recipe.old_share) // OLD_SLICES * OLD_SLICES
        self.n_self = fixed.matches - n_old
        self.n_old = n_old
        learner = torch.ones(fixed.matches, self.p, dtype=torch.bool)
        learner[self.n_self :, fixed.per_team :] = False
        self.learner = learner.flatten().nonzero()[:, 0].to(device)
        self.rival = (~learner).flatten().nonzero()[:, 0].to(device)
        self.agents = len(self.learner)
        self.per_update = self.agents * fixed.horizon
        self.updates = max(1, fixed.decisions // self.per_update)
        self.done_updates = 0
        self.log: list[dict[str, float]] = []
        self.seconds = 0.0
        # Share of training at which each event first happened at all, by luck or not, per seed.
        self.first: dict[str, list[float | None]] = {name: [None] * self.g for name in FIRSTS}

    # --- playing ----------------------------------------------------------------------------------------------------

    def potentials(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Ball position and distance to the ball, per match and team."""
        now = self.game.now
        x = now["ball"][:, 0] / PITCH[self.f.per_team][0]
        gap = (now["pos"] - now["ball"][:, None]).norm(dim=-1)
        near = gap.reshape(-1, 2, self.f.per_team).amin(-1) / 10.0
        return torch.stack([x, -x], 1), near

    @torch.no_grad()
    def collect(self, helpers: float, nudge: float = 0.0) -> dict[str, torch.Tensor]:
        f, r, g, m = self.f, self.r, self.g, self.f.matches
        T, A = f.horizon, self.agents
        dev = self.device
        obs = torch.empty(T, g, A, self.game.sees, device=dev)
        moves = torch.empty(T, g, A, dtype=torch.long, device=dev)
        kicks = torch.empty_like(moves)
        logp = torch.empty(T, g, A, device=dev)
        values = torch.empty(T + 1, g, A, device=dev)
        rewards = torch.empty(T, g, A, device=dev)
        goal_end = torch.empty(T, g, A, dtype=torch.bool, device=dev)
        time_end = torch.empty_like(goal_end)
        rivals = None
        if self.n_old and self.old:
            choice = torch.randint(len(self.old), (OLD_SLICES,)).tolist()
            # groups x slices separate networks
            whose = [(torch.arange(g) + (int(torch.randint(g, ())) if f.league else 0)) % g for _ in choice]
            rivals = [torch.stack([self.old[c][n][w] for c, w in zip(choice, whose)], 1).flatten(0, 1) for n in range(len(self.actor))]
        team = torch.arange(self.p, device=dev) // f.per_team
        forward, near = self.potentials()
        for t in range(T):
            seen = self.game.see().reshape(g, m * self.p, self.game.sees)
            obs[t] = seen[:, self.learner]
            moves[t], kicks[t], lm, lk = decide(run(self.actor, obs[t], self.fast), obs[t])
            # With the ball out of reach a kick does nothing, so that choice is neither learned from nor kept random.
            logp[t] = lm.gather(-1, moves[t][..., None])[..., 0] + kick_counts(obs[t]) * lk.gather(-1, kicks[t][..., None])[..., 0]
            values[t] = run(self.critic, obs[t], self.fast)[..., 0]
            move = torch.zeros(g, m * self.p, dtype=torch.long, device=dev)
            kick = torch.zeros_like(move)
            move[:, self.learner], kick[:, self.learner] = moves[t], kicks[t]
            if self.n_old:
                facing = seen[:, self.rival]
                nets, shape = (rivals, (g * OLD_SLICES, -1, self.game.sees)) if rivals else (self.actor, (g, -1, self.game.sees))
                om, ok = decide(run(nets, facing.reshape(shape), self.fast), facing.reshape(shape))[:2]
                move[:, self.rival], kick[:, self.rival] = om.reshape(g, -1), ok.reshape(g, -1)
            self.game.step(move.reshape(-1, self.p), kick.reshape(-1, self.p))

            now = self.game.now
            scored = torch.stack([now["goal"], -now["goal"]], 1).float()
            reward = scored.clamp(min=0) * r.goal + scored.clamp(max=0) * r.concede
            ahead, close = self.potentials()
            going = (now["over"] == 0).float()[:, None]
            if helpers > 0:
                reward += helpers * going * (r.ball_forward * (ahead - forward) - r.near_ball * (close - near))
            if nudge > 0:
                free = standing_free(now)
                reward += nudge * torch.stack([free, -free], 1)
            if r.side_out:
                reward -= r.side_out * sent_out(now, f.per_team)
            if r.pass_bonus:
                passer = now["pass_done"].long() - 1
                reward += r.pass_bonus * torch.nn.functional.one_hot((passer // f.per_team).clamp(min=0), 2) * (passer >= 0)[:, None]
            forward, near = ahead, close
            rewards[t] = reward[:, team].reshape(g, -1)[:, self.learner]
            over = now["over"][:, None].expand(-1, self.p).reshape(g, -1)[:, self.learner]
            goal_end[t], time_end[t] = over == 1, over == 2
        values[T] = run(self.critic, self.game.see().reshape(g, m * self.p, self.game.sees)[:, self.learner], self.fast)[..., 0]

        advantage = torch.empty_like(rewards)
        carry = torch.zeros(g, A, device=dev)
        for t in reversed(range(T)):
            keep = (~goal_end[t]).float()
            delta = rewards[t] + r.discount * values[t + 1] * keep - values[t]
            carry = delta + r.discount * r.trace * keep * carry
            # The match clock is not visible to players, so its end says nothing about how good a position was.
            carry = carry.masked_fill(time_end[t], 0.0)
            advantage[t] = carry
        target = advantage + values[:T]
        flat = lambda x: x.transpose(0, 1).reshape(g, T * A, *x.shape[3:])  # noqa: E731
        return {"obs": flat(obs), "move": flat(moves), "kick": flat(kicks), "logp": flat(logp), "target": flat(target),
                "advantage": flat(advantage), "use": flat(~time_end).float()}  # fmt: skip

    # --- learning ---------------------------------------------------------------------------------------------------

    def update(self, data: dict[str, torch.Tensor], lr: float, entropy_weight: float) -> dict[str, float]:
        r, g = self.r, self.g
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        n = data["obs"].shape[1]
        size = n // r.minibatches
        adv = data["advantage"]
        adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-6)
        stats = torch.zeros(3, device=self.device)
        for _ in range(r.epochs):
            order = torch.randperm(n, device=self.device)
            for b in range(r.minibatches):
                pick = order[b * size : (b + 1) * size]
                x = data["obs"][:, pick]
                logits = run(self.actor, x, self.fast)
                lm, lk = move_with(logits, data["kick"][:, pick], x), split(logits)[1]
                new = lm.gather(-1, data["move"][:, pick, None])[..., 0]
                new = new + kick_counts(x) * lk.gather(-1, data["kick"][:, pick, None])[..., 0]
                use = data["use"][:, pick]
                change = new - data["logp"][:, pick]
                ratio = change.exp()
                a = adv[:, pick]
                gain = torch.min(ratio * a, ratio.clamp(1 - r.clip, 1 + r.clip) * a)
                entropy = -(lm.exp() * lm).sum(-1) - ball_within(x, KICK_CURIOUS) * (lk.exp() * lk).sum(-1)
                miss = (run(self.critic, x, self.fast)[..., 0] - data["target"][:, pick]) ** 2
                # Averaged within each seed, then summed, so every seed learns as if it were alone.
                loss = ((-gain - entropy_weight * entropy + 0.5 * miss) * use).mean(1).sum()
                if r.mirror:
                    loss = loss + r.mirror * (self.lopsided(x, lm, lk, data["kick"][:, pick]) * use).mean(1).sum()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                with torch.no_grad():
                    norm = torch.stack([(w.grad**2).flatten(1).sum(1) for w in self.weights]).sum(0).sqrt()
                    shrink = (1.0 / (norm + 1e-6)).clamp(max=1.0)
                    for w in self.weights:
                        w.grad *= shrink.view(g, 1, 1)
                    stats += torch.stack([entropy.mean(), miss.mean(), (change**2).mean() / 2])
                self.optimizer.step()
        entropy, miss, drift = (stats / (r.epochs * r.minibatches)).tolist()
        return {"entropy": entropy, "value_miss": miss, "drift": drift}

    def lopsided(self, x: torch.Tensor, lm: torch.Tensor, lk: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
        """How differently a player acts when the same situation is flipped left to right. Zero for a symmetric player."""
        want_move, want_kick = lm.detach()[..., FLIP_MOVE.to(x.device)], lk.detach()
        flipped = x * FLIP[: x.shape[-1]].to(x.device)
        logits = run(self.actor, flipped, self.fast)
        move, kick = move_with(logits, chosen, flipped), split(logits)[1]
        gap = (want_move.exp() * (want_move - move)).sum(-1)
        return gap + kick_counts(x) * (want_kick.exp() * (want_kick - kick)).sum(-1)

    def snapshot(self) -> Net:
        return Net([w.detach().clone() for w in self.actor])

    def save(self, share: float) -> None:
        if self.out is None:
            return
        net = self.snapshot()
        for k, seed in enumerate(self.seeds):
            net.pick([k]).save(self.out / f"seed{seed}" / f"{round(share * 1000):04d}.pt")

    def keep_state(self) -> None:
        """Everything needed to continue after a crash. Matches in progress are not kept; new ones start."""
        state = {"done": self.done_updates, "weights": [w.detach() for w in self.weights], "old": self.old,
                 "optimizer": self.optimizer.state_dict(), "log": self.log, "seconds": self.seconds, "first": self.first}  # fmt: skip
        write_safely(state, self.out / "state.pt")

    def resume(self) -> bool:
        if not (self.out / "state.pt").exists():
            return False
        state = torch.load(self.out / "state.pt", map_location=self.device, weights_only=True)
        with torch.no_grad():
            for w, saved in zip(self.weights, state["weights"]):
                w.copy_(saved)
        self.optimizer.load_state_dict(state["optimizer"])
        self.done_updates, self.old, self.log, self.seconds = state["done"], state["old"], state["log"], state["seconds"]
        self.first = state["first"]
        return True

    def train(self, stop_at: float = 1.0, report_every: float = 20.0, say=print, save_at: tuple[float, ...] = SAVES, keep_going: bool = False) -> bool:
        """Trains up to a share of the budget. Schedules always refer to the full budget, so half-way is half-way.

        A file called STOP in the run's folder ends it cleanly; training the same run again continues it.
        With `keep_going`, a finished stretch can be continued later too.
        """
        r = self.r
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "STOP").unlink(missing_ok=True)
            if self.resume():
                say(f"continuing at {self.done_updates / self.updates:.0%}", flush=True)
            about = {"recipe": asdict(r), "fixed": asdict(self.f), "seeds": self.seeds, "code": code_version(), "stop_at": stop_at}
            (self.out / "run.json").write_text(json.dumps(about, indent=2), encoding="utf-8")
        begin = time.perf_counter() - self.seconds
        last = time.perf_counter()
        share = self.done_updates / self.updates
        saves = [s for s in save_at if s <= stop_at + 1e-9 and (s > share or self.done_updates == 0)]
        every = max(1, self.updates // self.f.versions)
        while True:
            share = self.done_updates / self.updates
            while saves and share >= saves[0] - 1e-9:
                self.save(saves.pop(0))
            if share >= stop_at - 1e-9:
                break
            if self.out and self.done_updates % every == 0 and self.done_updates:
                self.seconds = time.perf_counter() - begin
                self.keep_state()
            if self.out and (self.out / "STOP").exists():
                self.seconds = time.perf_counter() - begin
                self.keep_state()
                say(f"stopped cleanly at {share:.0%}", flush=True)
                return False
            if self.done_updates % every == 0 and len(self.old) <= self.done_updates // every:
                self.old.append([w.detach().clone() for w in self.actor])
            helpers = max(0.0, 1.0 - share / r.fade_until) if r.fade_until > 0 else 0.0
            self.game.now["stats"].zero_()
            nudge = r.outlet * min(1.0, max(0.0, r.outlet_until - share) / r.outlet_fade)
            data = self.collect(helpers, nudge)
            stats = self.game.now["stats"].reshape(self.g, self.f.matches, 2, -1)[:, : self.n_self].mean(dim=(1, 2))
            info = self.update(data, r.lr + (r.lr_end - r.lr) * share, r.entropy + (r.entropy_end - r.entropy) * share)
            for name, known in self.first.items():
                if None in known:
                    seen = (stats[:, S[name]] > 0).tolist()
                    self.first[name] = [share if k is None and now else k for k, now in zip(known, seen)]
            self.done_updates += 1
            if not all(torch.isfinite(torch.tensor(list(info.values())))):
                raise RuntimeError(f"Training broke at update {self.done_updates}: {info}")
            per_minute = 600 / self.f.horizon
            row = {"share": share, "seconds": time.perf_counter() - begin, **info}
            for name, k in (("goals", 0), ("shots", 1), ("attempts", 2), ("passes", 3), ("assists", 6)):
                row[name] = (stats[:, k] * per_minute).tolist()  # per match and team
            self.log.append(row)
            if time.perf_counter() - last > report_every:
                last = time.perf_counter()
                nice = " ".join(f"{k}={sum(row[k]) / self.g:.2f}" for k in ("goals", "shots", "passes", "assists"))
                say(f"{share:6.1%} {row['seconds']:5.0f}s {nice} entropy={info['entropy']:.2f} drift={info['drift']:.4f}", flush=True)
        self.seconds = time.perf_counter() - begin
        if self.out:
            keep = max(1, len(self.log) // 400)
            (self.out / "log.json").write_text(json.dumps(self.log[::keep]), encoding="utf-8")
            (self.out / "first_seen.json").write_text(json.dumps(self.first), encoding="utf-8")
            if keep_going:
                self.keep_state()
            else:
                (self.out / "state.pt").unlink(missing_ok=True)
        return True
