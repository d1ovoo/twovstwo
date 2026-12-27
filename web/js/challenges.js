/**
 * The short challenges on the benchmark page. They are moments from the skills exam in football/arena.py, with a person or an AI in the place of player 0.
 * scripts/benchmark.mjs plays them with the same code, so everybody takes the same test.
 */

import { Match } from "./arena.js";

const FAR = 16; // off the pitch: players who take no part stand there, where the ball never comes
const STILL = { act: () => ({ move: 0, kick: 0, mind: null }) };
const between = (chance, low, high) => low + (high - low) * chance();
const side = (chance) => (chance() < 0.5 ? 1 : -1);

/** `who` takes part; `place` returns where they stand and who starts with the ball; `win` is "goal", "assist" or "stop" (no goal against). */
export const CHALLENGES = {
  goal: { name: "Empty goal", call: "Score", seconds: 6, who: [0], win: "goal", place: (c) => ({ ball: 0, at: { 0: [between(c, 0, 6), between(c, -6, 6)] } }) },
  past: { name: "1 against 1", call: "Score", seconds: 10, who: [0, 2], win: "goal", place: (c) => ({ ball: 0, at: { 0: [between(c, -2, 2), between(c, -5, 5)], 2: [between(c, 7, 11), between(c, -3, 3)] } }) },
  two: { name: "2 against 1", call: "Score", seconds: 10, who: [0, 1, 2], win: "goal",
    place: (c) => ({ ball: 0, at: { 0: [between(c, -2, 2), between(c, -6, -2)], 1: [between(c, -2, 2), between(c, 2, 6)], 2: [between(c, 7, 11), between(c, -2, 2)] } }) },
  pass: { name: "Goal from a pass", call: "Pass and score", seconds: 8, who: [0, 1, 2], win: "assist",
    place: (c) => ({ ball: 0, at: { 0: [between(c, 6, 10), between(c, 5, 8)], 1: [between(c, 5, 9), -between(c, 1, 4)], 2: [between(c, 11, 12.5), between(c, 1, 4)] } }) },
  alone: { name: "1 against 2", call: "Defend", seconds: 10, who: [0, 2, 3], win: "stop",
    place: (c) => ({ ball: 2, at: { 2: [between(c, -2, 2), between(c, -6, -2)], 3: [between(c, -2, 2), between(c, 2, 6)], 0: [between(c, -11, -7), between(c, -2, 2)] } }) },
};
export const TRIES = 10;

/** One try. It ends with a goal, when the ball goes out, or when the time is up; `won` then says how it went. */
export class Try extends Match {
  constructor({ challenge, minds, human = false, seed }) {
    const c = CHALLENGES[challenge];
    super({ mode: human ? "solo" : "watch", rules: "quick", seed, minds: minds.map((mind, k) => (c.who.includes(k) ? mind : STILL)) });
    Object.assign(this, { challenge: c, left: 10 * c.seconds, limit: 10 * c.seconds, absent: [0, 1, 2, 3].filter((k) => !c.who.includes(k)), won: null, short: true });
    const g = this.game, { at, ball } = c.place(g.chance), up = side(g.chance), away = [11, -11, 0];
    for (let k = 0; k < 4; k++) {
      g.pos[k] = at[k] ? [at[k][0], at[k][1] * up] : [c.win === "stop" ? FAR : -FAR, away.shift()]; // at the end where nothing happens
      g.vel[k] = [0, 0];
    }
    g.ball = [g.pos[ball][0] + (ball < 2 ? 0.8 : -0.8), g.pos[ball][1]];
  }

  tick(keys) {
    const seen = super.tick(keys), { win } = this.challenge;
    if (seen.goal || seen.out) this.over = true;
    if (this.over) this.won = win === "stop" ? seen.goal?.team !== 1 : seen.goal?.team === 0 && (win === "goal" || seen.goal.assisted);
    return seen;
  }
}

/** Who plays try number n: teammate and opponents take turns with their two networks. The first place is for whoever takes the test. */
export const seats = (n, mine, mates, rivals) => [mine, mates.at(n % mates.length), rivals.at((n + 1) % rivals.length), rivals.at((n + 1) % rivals.length)];
