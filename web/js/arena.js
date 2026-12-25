/** Plays a match and draws it. People steer every 0.02 s; the AI decides every 0.1 s, as in training. */

import { CORNER, FREE_KICK, Game, GOAL_KICK, KICK_IN, LENGTH, MATCH, QUICK, RULES, S, WIDTH } from "./game.js";
import { $, calm } from "./ui.js";

const PIECE = 20, PIECES = 5; // ms, and pieces per decision
const PAD_X = 2, PAD_Y = 1.6; // metres drawn around the pitch; the page's --ratio follows from these
const HUMANS = { solo: [0], ranked: [0], coop: [0, 1], versus: [0, 2], watch: [] };
const RESTARTS = { [KICK_IN]: "Kick-in", [CORNER]: "Corner", [GOAL_KICK]: "Goal kick", [FREE_KICK]: "Free kick" };
const INK = "#2a2925", ORANGE = "#f26a1b", PAPER = "#f4f3ee", SHEET = "#fbfaf7", GRID = "#ece9e1";
export const TEAM = [ORANGE, INK];

/** Turns pressed keys into a move, as that player's team sees the pitch. */
function ownWay(x, y, team) {
  if (!x && !y) return 0;
  return (((Math.round(Math.atan2(y, x) / (Math.PI / 4)) + 8) % 8) + 4 * team) % 8 + 1;
}

export class Match {
  constructor({ mode, minds, rules, seed }) {
    Object.assign(this, { mode, minds, humans: HUMANS[mode], left: MATCH, over: false, piece: 0 });
    this.game = new Game(RULES[rules], seed);
    this.move = [0, 0, 0, 0];
    this.kick = [0, 0, 0, 0];
    this.armed = [true, true, true, true]; // one kick per key press
    this.pressed = [0, 0, 0, 0]; // for how many pieces the quick move has been asked for
    this.thoughts = [null, null, null, null];
    this.bursts = [0, 0];
  }

  /** One piece of 0.02 s. Returns what happened, for the page. */
  tick(keys) {
    const { game } = this, before = { ball: [...game.ball], pos: game.pos.map((p) => [...p]) };
    if (this.piece === 0) for (let k = 0; k < 4; k++) if (!this.humans.includes(k)) {
      const act = this.minds[k].act(game.see(k), game.chance);
      this.move[k] = act.move; this.kick[k] = act.kick;
      this.thoughts[k] = { ...act.mind, move: act.move, kick: act.kick };
    }
    this.humans.forEach((k, n) => {
      const { x, y, kick } = keys[n];
      this.move[k] = ownWay(x, y, k >> 1);
      this.armed[k] ||= kick === 0;
      this.kick[k] = this.armed[k] ? kick : 0;
      this.pressed[k] = kick === QUICK ? this.pressed[k] + 1 : 0; // a quick move has to be timed: holding the key does not make the next one
      if (this.pressed[k] > PIECES) this.kick[k] = 0;
    });
    const thought = this.piece === 0, assists = game.stats.map((s) => s[S.assists]), decided = this.piece === PIECES - 1;
    game.step(this.move, this.kick, 2, this.piece === 0);
    this.piece = (this.piece + 1) % PIECES;
    for (const k of this.humans) if (game.used & (1 << k)) this.armed[k] &&= this.kick[k] === 0;
    for (let k = 0; k < 4; k++) if (game.burst & (1 << k)) this.bursts[k >> 1]++;
    if (decided && --this.left <= 0) this.over = true;
    return {
      before, thought, struck: game.struck, burst: game.burst, passed: game.passed,
      out: game.out && { kind: game.out, taker: game.taker },
      goal: game.goal && { team: game.goal > 0 ? 0 : 1, from: game.last, scorer: game.scorer, assisted: game.stats.some((s, t) => s[S.assists] > assists[t]) },
    };
  }

  stats() {
    const of = (name) => this.game.stats.map((s) => s[S[name]]), held = of("possession"), all = held[0] + held[1] || 1;
    return { possession: held.map((v) => 100 * v / all), shots: of("shots"), passes: of("completed"), cut: of("intercepted").reverse(), bursts: this.bursts };
  }
}

// --- keys, and thumbs --------------------------------------------------------------------------------------------------

export const ONE = { up: "KeyW", left: "KeyA", down: "KeyS", right: "KeyD", soft: "KeyF", hard: "KeyG", quick: "KeyH" };
export const TWO = { up: "ArrowUp", left: "ArrowLeft", down: "ArrowDown", right: "ArrowRight", soft: "KeyK", hard: "KeyL", quick: "KeyJ" };
const ALONE = { hard: "Space" };
const USED = new Set([ONE, TWO, ALONE].flatMap((set) => Object.values(set)));
const held = new Set(), thumb = { x: 0, y: 0, kick: 0 };

function pressed(...sets) {
  const on = (name) => sets.some((set) => held.has(set[name]));
  return { x: on("right") - on("left"), y: on("up") - on("down"), kick: on("hard") ? 2 : on("soft") ? 1 : on("quick") ? QUICK : 0 };
}
function light(code, on) {
  for (const key of document.querySelectorAll(code ? `kbd[data-key="${code}"]` : "kbd")) key.classList.toggle("down", on);
}

function listen(arena) {
  addEventListener("keydown", (e) => {
    if (!arena.playing || arena.match.over || e.ctrlKey || e.metaKey || e.altKey) return;
    if (USED.has(e.code)) { held.add(e.code); light(e.code, true); e.preventDefault(); }
  });
  addEventListener("keyup", (e) => { held.delete(e.code); light(e.code, false); });
  addEventListener("blur", () => { held.clear(); light(null, false); });

  const stick = $("stick"), dot = stick.firstElementChild;
  let finger = null;
  const aim = (e) => {
    const box = stick.getBoundingClientRect(), half = box.width / 2;
    let x = (e.clientX - box.left - half) / half, y = (e.clientY - box.top - half) / half;
    const size = Math.hypot(x, y);
    if (size > 0.75) { x *= 0.75 / size; y *= 0.75 / size; }
    dot.style.setProperty("--x", `${x * half}px`); dot.style.setProperty("--y", `${y * half}px`);
    const a = Math.round(Math.atan2(-y, x) / (Math.PI / 4)) * Math.PI / 4;
    thumb.x = size < 0.18 ? 0 : Math.round(Math.cos(a)); thumb.y = size < 0.18 ? 0 : Math.round(Math.sin(a));
  };
  const drop = (e) => { if (e.pointerId === finger) { finger = null; thumb.x = thumb.y = 0; dot.style.setProperty("--x", "0px"); dot.style.setProperty("--y", "0px"); } };
  stick.addEventListener("pointerdown", (e) => { finger = e.pointerId; stick.setPointerCapture(finger); aim(e); });
  stick.addEventListener("pointermove", (e) => { if (e.pointerId === finger) aim(e); });
  for (const end of ["pointerup", "pointercancel"]) stick.addEventListener(end, drop);
  for (const button of document.querySelectorAll("#touch button")) {
    button.addEventListener("pointerdown", (e) => { button.setPointerCapture(e.pointerId); thumb.kick = Number(button.dataset.kick); button.classList.add("down"); });
    for (const end of ["pointerup", "pointercancel"]) button.addEventListener(end, () => { thumb.kick = 0; button.classList.remove("down"); });
  }
  $("touch").addEventListener("contextmenu", (e) => e.preventDefault());
}

// --- the page's match --------------------------------------------------------------------------------------------------

const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
const ease = (t) => 1 - (1 - t) ** 3;

export class Arena {
  /** `on` holds what the page wants to know: score, clock, thought, over, pick. */
  constructor(on) {
    this.on = on;
    this.canvas = $("pitch");
    this.pen = this.canvas.getContext("2d");
    this.still = document.createElement("canvas"); // the pitch itself, drawn once per size
    this.match = null;
    this.playing = this.paused = false;
    this.speed = 1;
    this.follow = null; // the player whose network is shown; null follows the ball
    this.watched = 0;
    this.effects = [];
    this.trails = [[], [], [], [], []];
    this.owed = this.lastTime = 0;
    listen(this);
    this.canvas.addEventListener("click", (e) => this.pick(e));
    new ResizeObserver(() => this.resize()).observe(this.canvas);
    requestAnimationFrame((now) => this.frame(now));
  }

  start(setup) {
    this.match = new Match(setup);
    this.playing = setup.mode !== "watch";
    this.paused = !this.playing && calm.matches;
    this.effects = [];
    this.trails = [[], [], [], [], []];
    this.owed = 0;
    this.used = { ran: 0, kicked: false, burst: false };
    held.clear(); light(null, false);
    this.prev = this.snap();
    this.hold = this.playing ? { from: this.prev, wait: 1100, glide: 0, passed: 0 } : null;
    this.say(this.playing ? "Ready" : "", 1000);
    this.on.score([0, 0]);
    this.on.clock(MATCH);
  }

  stop() { this.match = null; this.playing = false; this.hold = null; this.say(""); $("hint").hidden = true; }

  snap() { const g = this.match.game; return { ball: [...g.ball], pos: g.pos.map((p) => [...p]) }; }

  keys() {
    if (this.match.humans.length !== 1) return [pressed(ONE), pressed(TWO)];
    const k = pressed(ONE, TWO, ALONE);
    return [{ x: k.x || thumb.x, y: k.y || thumb.y, kick: k.kick || thumb.kick }];
  }

  say(text, ms = 0, note = false) {
    const box = $("call");
    box.classList.toggle("note", note);
    box.textContent = text;
    clearTimeout(this.silence);
    if (ms) this.silence = setTimeout(() => { box.textContent = ""; }, ms / this.speed);
  }

  frame(now) {
    requestAnimationFrame((next) => this.frame(next));
    const gap = Math.min(100, now - this.lastTime);
    this.lastTime = now;
    const { top, bottom } = (this.playing ? this.canvas : $("play")).getBoundingClientRect();
    if (!this.match || bottom < 0 || top > innerHeight) return; // out of sight, the match waits
    if (!this.paused && !this.match.over) this.advance(gap * this.speed);
    this.draw(now);
    if (this.playing) this.hints();
  }

  advance(ms) {
    if (this.hold) {
      this.hold.passed += ms;
      if (this.hold.passed < this.hold.wait + this.hold.glide) return;
      this.hold = null;
      this.owed = 0;
      return;
    }
    this.owed += ms;
    while (this.owed >= PIECE && !this.hold && !this.match.over) { this.owed -= PIECE; this.piece(); }
  }

  piece() {
    const m = this.match, g = m.game, now = this.lastTime, keys = this.keys(), seen = m.tick(keys);
    this.prev = seen.before;
    const mine = m.humans[0];
    if (mine !== undefined) {
      this.used.ran += Math.hypot(g.pos[mine][0] - seen.before.pos[mine][0], g.pos[mine][1] - seen.before.pos[mine][1]);
      if (seen.struck & (1 << mine) && m.kick[mine] !== QUICK) this.used.kicked = true;
      if (seen.burst & (1 << mine)) this.used.burst = true;
    }
    for (let k = 0; k < 4; k++) if (seen.burst & (1 << k)) this.burstUntil = Object.assign(this.burstUntil ?? {}, { [k]: now + 340 });
    if (seen.struck && Math.hypot(...g.ballVel) > 8) this.effects.push({ kind: "kick", at: [...seen.before.ball], from: now, long: 320 });
    if (seen.passed) this.effects.push({ kind: "pass", at: [...g.passStart], to: [...g.ball], team: seen.passed[0] >> 1, from: now, long: 900 });
    if (seen.thought) this.think();
    if (seen.goal) {
      this.on.score(g.score, seen.goal.team);
      this.say("Goal", 1200);
      this.effects.push({ kind: "goal", at: seen.goal.from.ball, team: seen.goal.team, from: now, long: 900 });
      this.hold = { from: seen.goal.from, wait: 1150, glide: calm.matches ? 0 : 450, passed: 0 };
    } else if (seen.out) {
      const own = m.humans.indexOf(seen.out.taker), who = own < 0 ? "" : m.humans.length > 1 ? `Player ${own + 1}: ` : "Your ";
      const what = RESTARTS[seen.out.kind];
      this.say(who === "Your " ? who + what.toLowerCase() : who + what, 1300, true);
      this.hold = { from: seen.before, wait: 260, glide: own < 0 ? 440 : 700, passed: 0 };
    }
    if (this.hold) { this.trails = [[], [], [], [], []]; this.prev = this.snap(); }
    if (m.piece === 0) this.on.clock(m.left);
    if (m.over) {
      this.hold = null;
      const [a, b] = g.score;
      if (!this.playing) this.say(a === b ? "Draw" : "Full time");
      $("hint").hidden = true;
      this.on.over(m);
    }
  }

  /** Shows the thoughts of the chosen player, or of whoever is nearest to the ball. */
  think() {
    const m = this.match, g = m.game, minds = [0, 1, 2, 3].filter((k) => !m.humans.includes(k));
    if (this.follow !== null && minds.includes(this.follow)) this.watched = this.follow;
    else {
      const near = minds.reduce((a, b) => (g.gap(b) < g.gap(a) ? b : a));
      if (!minds.includes(this.watched) || g.gap(near) < g.gap(this.watched) - 0.6) this.watched = near;
    }
    this.on.thought(this.watched, m.thoughts[this.watched]);
  }

  pick(e) {
    if (!this.match || this.playing) return;
    const box = this.canvas.getBoundingClientRect(), x = (e.clientX - box.left) / this.scale - LENGTH - PAD_X, y = WIDTH + PAD_Y - (e.clientY - box.top) / this.scale;
    const near = [0, 1, 2, 3].map((k) => [Math.hypot(this.match.game.pos[k][0] - x, this.match.game.pos[k][1] - y), k]).sort((a, b) => a[0] - b[0])[0];
    this.on.pick(near[0] < 1.6 ? near[1] : null);
  }

  /** Shows a key at the moment it is useful for the first time, until it has been used. */
  hints() {
    const m = this.match, g = m.game, box = $("hint"), k = m.humans[0], touch = !$("touch").hidden;
    let what = null;
    if (!this.known && !m.over && !touch && m.humans.length === 1) {
      if (this.used.ran < 4) what = [["KeyW", "W"], ["KeyA", "A"], ["KeyS", "S"], ["KeyD", "D"], "run"];
      else if (!this.used.kicked && !this.hold && g.gap(k) < 1.6) what = [["Space", "Space"], "kick"];
      else if (this.used.kicked && !this.used.burst && g.w.quick_burst && m.left < 480) what = [["KeyH", "H"], "quick move"];
      else if (this.used.kicked && this.used.burst) this.known = true;
    }
    box.hidden = !what;
    if (!what) return;
    const text = JSON.stringify(what);
    if (box.dataset.for !== text) {
      box.dataset.for = text;
      box.replaceChildren(...what.map((part) => {
        if (typeof part === "string") return Object.assign(document.createElement("span"), { textContent: part });
        const key = document.createElement("kbd");
        key.dataset.key = part[0]; key.textContent = part[1];
        return key;
      }));
    }
    const [x, y] = this.place(this.now()?.pos[k] ?? g.pos[k]);
    box.style.left = `${x}px`; box.style.top = `${y + 1.1 * this.scale}px`;
  }

  // --- drawing --------------------------------------------------------------------------------------------------------

  resize() {
    const wide = this.canvas.clientWidth, ratio = Math.min(3, devicePixelRatio || 1);
    if (!wide) return;
    this.ratio = ratio;
    this.scale = wide / (2 * (LENGTH + PAD_X));
    for (const c of [this.canvas, this.still]) { c.width = Math.round(wide * ratio); c.height = Math.round(this.scale * 2 * (WIDTH + PAD_Y) * ratio); }
    this.drawPitch();
    if (this.match) this.draw(this.lastTime);
  }

  place([x, y]) { return [(x + LENGTH + PAD_X) * this.scale, (WIDTH + PAD_Y - y) * this.scale]; }

  /** Squared paper with one square per metre, and the lines of the pitch in ink. */
  drawPitch() {
    const pen = this.still.getContext("2d"), z = this.scale, X = (x) => this.place([x, 0])[0], Y = (y) => this.place([0, y])[1];
    pen.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    pen.fillStyle = SHEET; pen.fillRect(0, 0, 1e4, 1e4);
    pen.strokeStyle = GRID; pen.lineWidth = 1;
    pen.beginPath();
    for (let x = -LENGTH - 2; x <= LENGTH + 2; x++) { pen.moveTo(X(x), 0); pen.lineTo(X(x), 1e4); }
    for (let y = -WIDTH - 1; y <= WIDTH + 1; y++) { pen.moveTo(0, Y(y)); pen.lineTo(1e4, Y(y)); }
    pen.stroke();
    pen.strokeStyle = INK; pen.lineWidth = Math.max(1, 0.05 * z);
    pen.strokeRect(X(-LENGTH), Y(WIDTH), 2 * LENGTH * z, 2 * WIDTH * z);
    pen.beginPath(); pen.moveTo(X(0), Y(WIDTH)); pen.lineTo(X(0), Y(-WIDTH)); pen.stroke();
    pen.beginPath(); pen.arc(X(0), Y(0), 3 * z, 0, 7); pen.stroke();
    pen.beginPath(); pen.arc(X(0), Y(0), 0.14 * z, 0, 7); pen.fillStyle = INK; pen.fill();
    for (const s of [-1, 1]) { // a free kick is never taken closer than this to the goal
      pen.beginPath(); pen.arc(X(s * LENGTH), Y(0), 6 * z, s > 0 ? Math.PI / 2 : -Math.PI / 2, s > 0 ? 3 * Math.PI / 2 : Math.PI / 2); pen.stroke();
      const left = s > 0 ? X(LENGTH) : X(-LENGTH - 1.3), wide = 1.3 * z;
      pen.save();
      pen.beginPath(); pen.rect(left, Y(3), wide, 6 * z); pen.fillStyle = PAPER; pen.fill(); pen.clip();
      pen.lineWidth = 1; pen.strokeStyle = "#bdb9ad"; pen.beginPath();
      for (let n = 0; n <= 26; n++) { const at = n * 0.32 * z; pen.moveTo(left + at, Y(3)); pen.lineTo(left + at - 6 * z, Y(-3)); pen.moveTo(left + at - 6 * z, Y(3)); pen.lineTo(left + at, Y(-3)); }
      pen.stroke(); pen.restore();
      pen.lineWidth = Math.max(2.5, 0.13 * z); pen.strokeStyle = TEAM[s > 0 ? 1 : 0]; // whose goal it is
      pen.strokeRect(left, Y(3), wide, 6 * z);
    }
  }

  /** Where everything is drawn now: between two steps, or on the way to a restart. */
  now() {
    const to = this.snap();
    if (this.hold) {
      const t = this.hold.glide ? ease(Math.min(1, Math.max(0, (this.hold.passed - this.hold.wait) / this.hold.glide))) : 0;
      return { ball: mix(this.hold.from.ball, to.ball, t), pos: to.pos.map((p, k) => mix(this.hold.from.pos[k], p, t)) };
    }
    const t = this.match.over ? 1 : Math.min(1, this.owed / PIECE);
    return { ball: mix(this.prev.ball, to.ball, t), pos: to.pos.map((p, k) => mix(this.prev.pos[k], p, t)) };
  }

  draw(now) {
    const { pen, scale: z, match: m } = this;
    if (!z) return;
    const g = m.game, { ball, pos } = this.now(), moving = !this.hold && !this.paused && !m.over;
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.drawImage(this.still, 0, 0);
    pen.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    const disc = (p, r) => { pen.beginPath(); pen.arc(...this.place(p), r * z, 0, 7); };

    this.effects = this.effects.filter((e) => now - e.from < e.long);
    for (const e of this.effects) {
      const t = (now - e.from) / e.long;
      pen.globalAlpha = 1 - t;
      if (e.kind === "pass") { pen.strokeStyle = TEAM[e.team]; pen.lineWidth = 0.1 * z; pen.beginPath(); pen.moveTo(...this.place(e.at)); pen.lineTo(...this.place(e.to)); pen.stroke(); }
      else { disc(e.at, e.kind === "goal" ? 0.4 + 5 * ease(t) : 0.3 + 0.9 * ease(t)); pen.strokeStyle = e.kind === "goal" ? TEAM[e.team] : INK; pen.lineWidth = (e.kind === "goal" ? 0.3 : 0.07) * z; pen.stroke(); }
    }
    pen.globalAlpha = 1;

    const fast = Math.hypot(...g.ballVel) > 7;
    for (let k = 0; k < 5; k++) { // a fast ball and a quick move leave a trail
      const trail = this.trails[k];
      if (moving && (k === 4 ? fast : now < (this.burstUntil?.[k] ?? 0))) trail.push([...(k === 4 ? ball : pos[k]), now]);
      while (trail.length && now - trail[0][2] > 240) trail.shift();
      for (const [x, y, when] of trail) {
        pen.globalAlpha = 0.2 * (1 - (now - when) / 240);
        disc([x, y], k === 4 ? 0.16 : 0.5); pen.fillStyle = k === 4 ? INK : TEAM[k >> 1]; pen.fill();
      }
    }
    pen.globalAlpha = 1;

    const thought = !this.playing && m.thoughts[this.watched]?.moves;
    if (thought) this.drawIntent(pos[this.watched], this.watched, thought);

    for (let k = 0; k < 4; k++) {
      const [x, y] = this.place(pos[k]), team = TEAM[k >> 1], own = m.humans.indexOf(k);
      pen.beginPath(); pen.arc(x, y, 0.5 * z, 0, 7); pen.fillStyle = team; pen.fill();
      const speed = Math.hypot(...g.vel[k]);
      if (speed > 0.6 && !this.hold) { // which way he runs
        const nx = g.vel[k][0] / speed, ny = -g.vel[k][1] / speed;
        pen.beginPath(); pen.moveTo(x + nx * 0.12 * z, y + ny * 0.12 * z); pen.lineTo(x + nx * 0.36 * z, y + ny * 0.36 * z);
        pen.strokeStyle = PAPER; pen.lineWidth = 0.12 * z; pen.lineCap = "round"; pen.stroke(); pen.lineCap = "butt";
      }
      if (g.w.quick_wait > 0) { // full when the next quick move is ready
        const share = 1 - g.quick[k] / g.w.quick_wait;
        pen.beginPath(); pen.arc(x, y, 0.66 * z, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * share);
        pen.strokeStyle = team; pen.globalAlpha = share < 1 ? 0.45 : 0.9; pen.lineWidth = 0.07 * z; pen.stroke(); pen.globalAlpha = 1;
      }
      if (own >= 0) {
        const text = m.humans.length > 1 ? String(own + 1) : "You", lift = 1.02 * z;
        pen.fillStyle = INK; pen.font = `600 ${Math.max(12, 0.62 * z)}px "Host Grotesk", sans-serif`; pen.textAlign = "center"; pen.textBaseline = "alphabetic";
        pen.strokeStyle = SHEET; pen.lineWidth = 5; pen.lineJoin = "round"; pen.strokeText(text, x, y - lift - 0.18 * z); // readable on top of a line
        pen.fillText(text, x, y - lift - 0.18 * z);
        pen.beginPath(); pen.moveTo(x - 0.2 * z, y - lift); pen.lineTo(x + 0.2 * z, y - lift); pen.lineTo(x, y - lift + 0.24 * z); pen.fill();
      }
    }
    const [bx, by] = this.place(ball);
    pen.beginPath(); pen.arc(bx, by, 0.25 * z, 0, 7); pen.fillStyle = "#fff"; pen.fill(); pen.strokeStyle = INK; pen.lineWidth = Math.max(1.6, 0.09 * z); pen.stroke();
    pen.beginPath(); pen.arc(bx, by, 0.08 * z, 0, 7); pen.fillStyle = INK; pen.fill();
  }

  /** The chances the watched player gives each direction, as petals around him. */
  drawIntent(at, k, odds) {
    const { pen, scale: z } = this, [x, y] = this.place(at);
    pen.fillStyle = TEAM[k >> 1];
    for (let n = 1; n < 9; n++) {
      if (odds[n] < 0.02) continue;
      const a = -((n - 1) * Math.PI / 4 + (k > 1 ? Math.PI : 0)), far = (0.75 + 1.7 * odds[n]) * z;
      pen.globalAlpha = 0.16 + 0.3 * odds[n];
      pen.beginPath(); pen.arc(x, y, 0.75 * z, a - 0.36, a + 0.36); pen.arc(x, y, far, a + 0.36, a - 0.36, true); pen.fill();
    }
    pen.globalAlpha = 1;
  }
}
