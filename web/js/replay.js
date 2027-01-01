/**
 * Keeps how a match went, so that it can be watched later. Every 0.02 s it notes where everybody was and not which keys were pressed:
 * browsers round sines and logarithms differently, so playing a match again from its keys can end differently on another device.
 */

const MOMENTS = 3001, WIDE = 11; // the start and 60 s; ball and four players as x and y in millimetres, then what happened
const GOAL = 8, OUT = 10; // bits: who kicked (0 to 3), who made a quick move (4 to 7), a goal for either team (8 and 9), the kind of restart (10 to 12)

export const KEPT = ["Kraken", "Hydra"]; // wins against these are kept; the function keep_win in the database has the same list
export const keeps = (mode, them) => mode !== "versus" && mode !== "watch" && KEPT.includes(them);

export class Film {
  constructor() { this.rows = new Int16Array(MOMENTS * WIDE); this.at = 0; }

  add({ ball, pos }, flags = 0) {
    if (this.at < MOMENTS) this.rows.set([...[ball, ...pos].flat().map((v) => Math.round(1000 * v)), flags], WIDE * this.at++);
  }

  /** After each step of a match. At a goal it keeps where everybody was when the ball went in. */
  note(seen, game) {
    if (!this.at) this.add(seen.before);
    const goal = seen.goal ? 1 << (GOAL + seen.goal.team) : 0;
    this.add(seen.goal ? seen.goal.from : game, seen.struck | (seen.burst << 4) | goal | ((seen.out ? seen.out.kind : 0) << OUT));
  }

  text() {
    const bytes = new Uint8Array(this.rows.buffer);
    let all = "";
    for (let n = 0; n < bytes.length; n += 8192) all += String.fromCharCode(...bytes.subarray(n, n + 8192));
    return btoa(all);
  }
}

/** Stands in for a Match on the pitch, and shows a kept one. */
export class Replay {
  constructor(text, { mode, rules }) {
    const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    if (bytes.length !== 2 * MOMENTS * WIDE) throw new Error("This match is not complete.");
    this.rows = new Int16Array(bytes.buffer);
    Object.assign(this, { mode: "watch", rules, humans: mode === "coop" ? [0, 1] : [0], label: mode === "coop" ? null : "Person", kick: [0, 0, 0, 0], left: 600, piece: 0, over: false, at: 0 });
    this.game = { ...this.row(0), vel: [0, 1, 2, 3].map(() => [0, 0]), ballVel: [0, 0], score: [0, 0], w: { quick_wait: 0 } };
  }

  row(n) {
    const at = (k) => [this.rows[n * WIDE + 2 * k] / 1000, this.rows[n * WIDE + 2 * k + 1] / 1000];
    return { ball: at(0), pos: [1, 2, 3, 4].map(at) };
  }

  tick() {
    const { game } = this, before = { ball: game.ball, pos: game.pos }, now = this.row(++this.at), flags = this.rows[this.at * WIDE + WIDE - 1];
    const team = flags & (1 << GOAL) ? 0 : flags & (2 << GOAL) ? 1 : null, kind = (flags >> OUT) & 7;
    const speed = (a, b) => (team !== null || kind ? [0, 0] : [(a[0] - b[0]) / 0.02, (a[1] - b[1]) / 0.02]);
    Object.assign(game, team !== null && this.at + 1 < MOMENTS ? this.row(this.at + 1) : now); // after a goal: the new kick-off
    game.ballVel = speed(now.ball, before.ball);
    game.vel = now.pos.map((p, k) => speed(p, before.pos[k]));
    if (team !== null) game.score[team]++;
    this.piece = this.at % 5;
    if (this.piece === 0) this.left--;
    this.over = this.at === MOMENTS - 1;
    return { before, thought: false, struck: flags & 15, burst: (flags >> 4) & 15, passed: null, out: kind && { kind, taker: -1 }, goal: team !== null && { team, from: now } };
  }
}
