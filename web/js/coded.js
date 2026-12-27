/** A player that follows code written by a language model (web/js/teams). It sees exactly what the networks see, in metres and seconds. */

import { LENGTH, OBS, RULES, WIDTH } from "./game.js";

const TOP = RULES.quick.top_speed, WAIT = RULES.quick.quick_wait;

/** From the numbers a network gets to something readable. */
export function readable(o) {
  const x = o[0] * LENGTH, y = o[1] * WIDTH;
  const other = (at, wait) => ({ x: x + o[at] * 10, y: y + o[at + 1] * 10, vx: o[at + 2] * TOP, vy: o[at + 3] * TOP, wait: o[OBS + wait] * WAIT });
  return {
    me: { x, y, vx: o[4] * TOP, vy: o[5] * TOP, wait: o[OBS] * WAIT }, mate: other(17, 1), foes: [other(21, 2), other(25, 3)],
    ball: { x: o[2] * LENGTH, y: o[3] * WIDTH, vx: o[8] * 9, vy: o[9] * 9 },
  };
}

export class Coded {
  constructor(play) { this.play = play; this.memory = {}; this.failed = 0; }

  act(seen) {
    let move = 0, kick = 0;
    try {
      const did = this.play(readable(seen), this.memory);
      if (Number.isInteger(did?.move) && did.move >= 0 && did.move <= 8) move = did.move; else this.failed++;
      if (Number.isInteger(did?.kick) && did.kick >= 0 && did.kick <= 3) kick = did.kick;
    } catch { this.failed++; } // a mistake in the code costs this decision, not the match
    return { move, kick, mind: null };
  }
}
