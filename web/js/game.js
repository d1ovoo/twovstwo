/**
 * The football game, one match at a time, in the browser. The same rules as football/game.py, step for step:
 * tests/test_web.py replays matches from the Python game and compares every step, so change both files together.
 *
 * Units are metres and seconds. Players 0 and 1 are team 0 and attack +x, players 2 and 3 are team 1 and attack -x.
 */

const f = Math.fround; // the Python game counts time in 32-bit numbers, and limits are reached in the same step only if we do too

export const DECISION = 0.1; // seconds
export const MATCH = 600; // decisions, so 60 seconds
export const LENGTH = 15, WIDTH = 10; // half the pitch
export const OBS = 29, WAITS = 4, SEES = OBS + WAITS;
export const QUICK = 3;
export const KICK_IN = 1, CORNER = 2, GOAL_KICK = 3, FREE_KICK = 4;

const DT = f(0.01);
const POKED = 8, IN_FLIGHT = 10;
const CONTROL_TIME = f(0.3), PASS_AIM = 2, PASS_LENGTH = 3, PASS_LIFE = 3, ASSIST_TIME = 5, ONE_TWO_TIME = 4;
const CHASE_RANGE = 3, COVER_BEHIND = 3, COVER_TIME = 1;
const FREE_SPACE = 5, GOAL_KICK_OUT = 3, AREA = 6, SUPPORT = 5, MARKING = 5, TAKE_TIME = 4;

export const STATS = ("goals shots attempts completed intercepted restart_passes assists passes_before_goals one_twos " +
  "both_chase teammate_distance attack_cover possession kicks own_goals restarts").split(" ");
export const S = Object.fromEntries(STATS.map((name, k) => [name, k]));

export const CLASSIC = {
  goal_half: 3, ball_radius: 0.2, player_radius: 0.5, reach: 0.9, kick_rest: 0.5, top_speed: 6, with_ball: 0.8, response: 5,
  soft: 9, hard: 14, carry: 0.3, aim: 1.5, trap: 5, drag: 0.6, run_off: 1, body_bounce: 0.2,
  quick_burst: 0, quick_touch: 3, quick_near: 2, quick_rest: 1, quick_top: 0, quick_own: 0, quick_wait: 0, quick_dash: 0, first_time: 0, poke: 0,
  steer: 0, steer_free: 2,
};
export const RULES = {
  quick: {
    ...CLASSIC, trap: 10, quick_burst: 6, quick_top: 4, quick_own: 1, first_time: 1, poke: 3, response: 3, with_ball: 0.7, hard: 18, soft: 13,
    steer: 3, steer_free: 2.5, quick_rest: 0.5, quick_near: 0, quick_wait: 5, quick_dash: 6,
  },
  classic: CLASSIC,
};

const len = Math.hypot;
const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
const team = (k) => k >> 1;
const side = (k) => (k < 2 ? 1 : -1);
const mate = (k) => k ^ 1;
const TURNS = Array.from({ length: 9 }, (_, m) => (m ? [Math.cos((m - 1) * Math.PI / 4), Math.sin((m - 1) * Math.PI / 4)] : [0, 0]));
/** Direction of a move as its own team sees it, turned into pitch directions. */
const heading = (move, k) => [side(k) * TURNS[move][0], side(k) * TURNS[move][1]];
const unit = (x, y) => { const size = len(x, y); return size > 0 ? [x / size, y / size] : [0, 0]; };

export function random(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Game {
  constructor(rules = RULES.quick, seed = 1) {
    this.w = rules;
    this.chance = random(seed);
    this.ball = [0, 0];
    this.ballVel = [0, 0];
    this.pos = [[0, 0], [0, 0], [0, 0], [0, 0]];
    this.vel = [[0, 0], [0, 0], [0, 0], [0, 0]];
    this.score = [0, 0];
    this.used = 0; // who kicked in this decision, as bits
    this.goal = 0; // after a step: +1 team 0 scored, -1 team 1 scored
    this.out = 0; // after a step: the kind of restart, if the ball went out
    this.over = false;
    this.wait = 0;
    this.taker = 0;
    this.passAge = this.lastAge = 0;
    this.passStart = [0, 0];
    this.passRestart = this.passSpoiled = 0;
    this.stats = [new Float64Array(STATS.length), new Float64Array(STATS.length)];
    this.kickOff();
  }

  add(t, what, amount) { this.stats[t][S[what]] += amount; }
  waiting() { return this.piece > 0 && this.piece < IN_FLIGHT; }
  barred(k) { return this.piece > IN_FLIGHT && this.taker === k; }
  gap(k) { return len(this.ball[0] - this.pos[k][0], this.ball[1] - this.pos[k][1]); }
  apart(a, b) { return len(this.pos[a][0] - this.pos[b][0], this.pos[a][1] - this.pos[b][1]); }

  // --- physics ------------------------------------------------------------------------------------------------------

  canTurn(k) {
    const gap = this.gap(k);
    for (let j = 0; j < 4; j++) {
      if (j !== k && this.gap(j) < gap) return false;
      if (team(j) !== team(k) && this.apart(j, k) < this.w.steer_free) return false;
    }
    return true;
  }

  turning(k, move) {
    if (!this.canTurn(k)) return 1;
    const dx = this.ball[0] - this.pos[k][0], dy = this.ball[1] - this.pos[k][1], size = Math.max(len(dx, dy), 1e-6), h = heading(move, k);
    return 1 + 0.8 * Math.min(0, (h[0] * dx + h[1] * dy) / size);
  }

  movePlayers(move) {
    const { w, pos, vel } = this, waiting = this.waiting();
    const push = [[0, 0], [0, 0], [0, 0], [0, 0]], slow = [[0, 0], [0, 0], [0, 0], [0, 0]];
    for (let k = 0; k < 4; k++) {
      let top = w.top_speed;
      if (this.gap(k) <= w.reach) {
        top *= w.with_ball;
        if (w.steer > 0 && this.holder === k) top *= this.turning(k, move[k]);
      }
      const h = heading(move[k], k), rate = w.response * DT;
      let vx = vel[k][0] + (h[0] * top - vel[k][0]) * rate, vy = vel[k][1] + (h[1] * top - vel[k][1]) * rate;
      if (waiting && k === this.taker) vx = vy = 0;
      vel[k] = [vx, vy];
      pos[k] = [pos[k][0] + vx * DT, pos[k][1] + vy * DT];
    }
    for (let a = 0; a < 4; a++) for (let b = a + 1; b < 4; b++) {
      const dx = pos[b][0] - pos[a][0], dy = pos[b][1] - pos[a][1], gap = len(dx, dy);
      if (gap < 2 * w.player_radius && gap > 1e-6) {
        const nx = dx / gap, ny = dy / gap, shove = 0.5 * (2 * w.player_radius - gap);
        push[a][0] -= nx * shove; push[a][1] -= ny * shove; push[b][0] += nx * shove; push[b][1] += ny * shove;
        const closing = (vel[b][0] - vel[a][0]) * nx + (vel[b][1] - vel[a][1]) * ny;
        if (closing < 0) {
          slow[a][0] += nx * 0.5 * closing; slow[a][1] += ny * 0.5 * closing;
          slow[b][0] -= nx * 0.5 * closing; slow[b][1] -= ny * 0.5 * closing;
        }
      }
    }
    const X = LENGTH + w.run_off, Y = WIDTH + w.run_off;
    for (let k = 0; k < 4; k++) {
      let px = pos[k][0] + push[k][0], py = pos[k][1] + push[k][1], vx = vel[k][0] + slow[k][0], vy = vel[k][1] + slow[k][1];
      if (Math.abs(px) > X && px * vx > 0) vx = 0;
      if (Math.abs(py) > Y && py * vy > 0) vy = 0;
      if (waiting) {
        if (k === this.taker) { [px, py] = pos[k]; vx = vy = 0; }
        else if (team(k) !== team(this.taker)) {
          const ax = px - this.ball[0], ay = py - this.ball[1], gap = len(ax, ay);
          if (gap < FREE_SPACE && gap > 1e-6) {
            const nx = ax / gap, ny = ay / gap, into = Math.min(0, vx * nx + vy * ny);
            px = this.ball[0] + nx * FREE_SPACE; py = this.ball[1] + ny * FREE_SPACE;
            vx -= nx * into; vy -= ny * into;
          }
        }
      }
      pos[k] = [clamp(px, -X, X), clamp(py, -Y, Y)];
      vel[k] = [vx, vy];
    }
  }

  /** Direction of a kick: from the player through the ball, turned towards the pressed direction, never backwards. */
  kickWay(lx, ly, h) {
    let x = lx + h[0] * this.w.aim, y = ly + h[1] * this.w.aim;
    const back = x * lx + y * ly;
    if (back < 0) { x -= lx * back; y -= ly * back; }
    const size = len(x, y);
    return size < 1e-3 ? [lx, ly] : [x / size, y / size];
  }

  quickReady(k) {
    const w = this.w;
    if (w.quick_burst <= 0 || this.waiting() || this.quick[k] > 1e-5) return false;
    if (w.quick_own > 0 && w.quick_dash <= 0 && this.holder !== k) return false;
    if (w.quick_near <= 0) return true;
    const first = (1 - team(k)) * 2;
    return this.apart(first, k) <= w.quick_near || this.apart(first + 1, k) <= w.quick_near;
  }

  onlyAPoke(k, gap) {
    if (this.w.poke <= 0 || this.piece !== 0) return false;
    for (let j = 0; j < 4; j++) if (team(j) !== team(k) && this.gap(j) < Math.min(gap, this.w.reach)) return true;
    return false;
  }

  /** Players who asked for a kick and have the ball in reach. Returns them as bits, and those who only poked it as bits from POKED on. */
  kickBall(move, kick) {
    const { w, vel } = this;
    let kickers = 0, pokes = 0, tx = 0, ty = 0, number = 0;
    for (let k = 0; k < 4; k++) {
      this.rest[k] = Math.max(0, f(this.rest[k] - DT));
      this.quick[k] = Math.max(0, f(this.quick[k] - DT));
      let allowed = !this.barred(k) && (!this.waiting() || k === this.taker);
      if (kick[k] === QUICK && !this.quickReady(k)) allowed = false;
      if (!(kick[k] > 0 && this.rest[k] <= 1e-5 && allowed)) continue;
      const dx = this.ball[0] - this.pos[k][0], dy = this.ball[1] - this.pos[k][1], gap = len(dx, dy), h = heading(move[k], k);
      if (kick[k] === QUICK) {
        const has = gap <= w.reach && gap > 1e-6 && (w.quick_own <= 0 || this.holder === k) && !this.onlyAPoke(k, gap);
        if (!has && w.quick_dash <= 0) continue;
        let vx = vel[k][0] + h[0] * w.quick_burst, vy = vel[k][1] + h[1] * w.quick_burst;
        const limit = has ? w.quick_top : w.quick_dash;
        if (limit > 0) { const share = Math.min(1, limit / Math.max(len(vx, vy), 1e-6)); vx *= share; vy *= share; }
        vel[k] = [vx, vy];
        if (has) { tx += vx + h[0] * w.quick_touch; ty += vy + h[1] * w.quick_touch; number++; kickers |= 1 << k; }
        this.rest[k] = f(w.quick_rest);
        this.quick[k] = f(w.quick_wait);
        this.burst |= 1 << k;
      } else if (gap <= w.reach && gap > 1e-6) {
        let speed = kick[k] === 1 ? w.soft : w.hard, way = this.kickWay(dx / gap, dy / gap, h);
        if (this.piece === KICK_IN) {
          const ex = this.ball[0] + way[0] * speed / w.drag, ey = this.ball[1] + way[1] * speed / w.drag;
          if (Math.abs(ex) > LENGTH || Math.abs(ey) > WIDTH) { // nobody may put a kick-in straight out again
            speed = w.soft;
            way = unit(this.pos[mate(k)][0] - this.ball[0], this.pos[mate(k)][1] - this.ball[1]);
          }
        }
        const poked = this.onlyAPoke(k, gap);
        if (poked) speed = Math.min(speed, w.poke);
        let sx = way[0] * speed + vel[k][0] * w.carry, sy = way[1] * speed + vel[k][1] * w.carry;
        if (w.first_time > 0) {
          const keep = w.first_time * Math.max(0, 1 - w.top_speed / Math.max(len(...this.ballVel), 1e-6));
          sx += this.ballVel[0] * keep; sy += this.ballVel[1] * keep;
          const share = Math.min(1, (w.hard + w.carry * w.top_speed) / Math.max(len(sx, sy), 1e-6));
          sx *= share; sy *= share;
        }
        tx += sx; ty += sy; number++;
        kickers |= 1 << k;
        this.rest[k] = f(w.kick_rest);
        if (poked) pokes |= 1 << k;
      }
    }
    if (number > 0) this.ballVel = [tx / number, ty / number];
    return kickers | (pokes << POKED);
  }

  /** Extra speed of the ball, seen from the player who has it: around him, towards the side he wants to run to. */
  steered(k, move) {
    const w = this.w, h = heading(move, k), dx = this.ball[0] - this.pos[k][0], dy = this.ball[1] - this.pos[k][1], gap = len(dx, dy);
    if (move === 0 || gap < 1e-6 || !this.canTurn(k)) return [0, 0];
    const nx = dx / gap, ny = dy / gap;
    let turn = h[0] * -ny + h[1] * nx;
    if (h[0] * nx + h[1] * ny < 0) turn = turn >= 0 ? 1 : -1;
    const rest = 0.5 * (w.player_radius + w.ball_radius + w.reach), pull = (rest - gap) * 30 * Math.abs(turn);
    return [-ny * turn * w.steer + nx * pull, nx * turn * w.steer + ny * pull];
  }

  /** Returns the players who touched the ball (as bits), how it went out (1 side line, 2 end line), and the goal. */
  moveBall(used, move) {
    if (this.waiting() && !(used & (1 << this.taker))) return [0, 0, 0];
    const { w, pos, vel } = this;
    let [bx, by] = this.ball, [vx, vy] = this.ballVel, px = 0, py = 0;
    for (let k = 0; k < 4; k++) {
      if (!(used & (1 << k)) && !this.barred(k) && this.gap(k) <= w.reach) {
        let [fx, fy] = vel[k];
        if (w.steer > 0) { const s = this.steered(k, move[k]); fx += s[0]; fy += s[1]; }
        px += (fx - vx) * w.trap * DT; py += (fy - vy) * w.trap * DT;
      }
    }
    vx = (vx + px) * (1 - w.drag * DT); vy = (vy + py) * (1 - w.drag * DT);
    bx += vx * DT; by += vy * DT;

    let touched = 0, shoveX = 0, shoveY = 0, cx = 0, cy = 0;
    const near = w.ball_radius + w.player_radius;
    for (let k = 0; k < 4; k++) {
      const dx = bx - pos[k][0], dy = by - pos[k][1], gap = len(dx, dy);
      if (gap < near && gap > 1e-6) {
        const nx = dx / gap, ny = dy / gap;
        touched |= 1 << k;
        shoveX += nx * (near - gap); shoveY += ny * (near - gap);
        const closing = (vx - vel[k][0]) * nx + (vy - vel[k][1]) * ny;
        if (closing < 0) { cx -= nx * (1 + w.body_bounce) * closing; cy -= ny * (1 + w.body_bounce) * closing; }
      }
    }
    bx += shoveX; by += shoveY; vx += cx; vy += cy;

    let out = 0, goal = 0;
    if (Math.abs(bx) > LENGTH + w.ball_radius) {
      if (Math.abs(by) <= w.goal_half) goal = bx > 0 ? 1 : -1;
      else out = 2;
    } else if (Math.abs(by) > WIDTH + w.ball_radius) out = 1;
    this.ball = [bx, by];
    this.ballVel = [vx, vy];
    return [touched, out, goal];
  }

  // --- restarts -----------------------------------------------------------------------------------------------------

  nearest(x, y, first, count) {
    let best = first;
    const far = (k) => len(this.pos[k][0] - x, this.pos[k][1] - y);
    for (let k = first; k < first + count; k++) if (far(k) < far(best)) best = k;
    return best;
  }

  /** Opponents at a goal kick: whoever is too near the ball steps back, the others stay where they are. */
  standBack(t, spot) {
    for (const k of [(1 - t) * 2, (1 - t) * 2 + 1]) {
      const ax = this.pos[k][0] - spot[0], ay = this.pos[k][1] - spot[1];
      if (len(ax, ay) >= FREE_SPACE) continue;
      const way = unit(ax, ay);
      let to = [spot[0] + way[0] * FREE_SPACE, spot[1] + way[1] * FREE_SPACE];
      if (Math.abs(to[0]) > LENGTH || Math.abs(to[1]) > WIDTH) {
        const s = unit(...spot), turned = unit(way[0] - 2 * s[0], way[1] - 2 * s[1]);
        to = [spot[0] + turned[0] * FREE_SPACE, spot[1] + turned[1] * FREE_SPACE];
      }
      this.pos[k] = to;
      this.vel[k] = [0, 0];
    }
  }

  /** Where the other three stand at a kick-in, corner or free kick, so that a short pass is possible but no free attack. */
  defend(kind, taker, spot) {
    const { pos, vel, w } = this, t = team(taker), goal = [side(taker) * LENGTH, 0];
    const line = unit(goal[0] - spot[0], goal[1] - spot[1]);
    const guard = [spot[0] + line[0] * FREE_SPACE, spot[1] + line[1] * FREE_SPACE];
    let a = (1 - t) * 2, b = a + 1;
    const helper = mate(taker), back = kind === CORNER ? 0.707 : 0.457, into = kind === CORNER ? 0.707 : 0.889;
    const at = [
      clamp(spot[0] - back * side(taker) * SUPPORT, 1 - LENGTH, LENGTH - 1),
      clamp(spot[1] + (spot[1] > 0 ? -into : into) * SUPPORT, 1 - WIDTH, WIDTH - 1),
    ];
    pos[helper] = at;
    vel[helper] = [0, 0];
    let way = [goal[0] - at[0], goal[1] - at[1]];
    if (len(...way) < 0.1) way = goal;
    way = unit(...way);
    let mark = [at[0] + way[0] * MARKING, at[1] + way[1] * MARKING];
    for (let n = 0; n < 24; n++) {
      if (len(mark[0] - spot[0], mark[1] - spot[1]) < FREE_SPACE || len(mark[0] - guard[0], mark[1] - guard[1]) < 2.4 * w.player_radius) {
        mark = [mark[0] + way[0] * 0.5, mark[1] + way[1] * 0.5];
      }
    }
    const x = LENGTH + 0.5 * w.run_off;
    mark = [clamp(mark[0], -x, x), mark[1]];
    const far = (k, p) => len(pos[k][0] - p[0], pos[k][1] - p[1]);
    if (far(a, guard) + far(b, mark) > far(b, guard) + far(a, mark)) [a, b] = [b, a];
    pos[a] = guard; pos[b] = mark;
    vel[a] = [0, 0]; vel[b] = [0, 0];
  }

  /** A restart for team `t`. Its nearest player stands behind the ball and has to kick it. */
  give(kind, t, at) {
    const w = this.w, sx = at[0] > 0 ? 1 : -1, sy = at[1] > 0 ? 1 : -1;
    let spot = [clamp(at[0], -LENGTH, LENGTH), sy * WIDTH], behind = [0, sy];
    if (kind === GOAL_KICK) { spot = [sx * (LENGTH - GOAL_KICK_OUT), sy * w.goal_half]; behind = [sx, 0]; }
    else if (kind === CORNER) { spot = [sx * LENGTH, sy * WIDTH]; behind = unit(sx, sy); }
    else if (kind === FREE_KICK) {
      const forward = t === 0 ? 1 : -1, goal = [forward * LENGTH, 0];
      spot = [clamp(at[0], -LENGTH, LENGTH), clamp(at[1], -WIDTH, WIDTH)];
      behind = [spot[0] - goal[0], spot[1] - goal[1]];
      if (len(...behind) < 0.1) behind = [-forward, 0];
      behind = unit(...behind);
      if (behind[0] * forward > -0.1) behind = unit(-0.1 * forward, behind[1]);
      if (len(spot[0] - goal[0], spot[1] - goal[1]) < AREA) spot = [goal[0] + behind[0] * AREA, goal[1] + behind[1] * AREA];
    }
    const taker = this.nearest(spot[0], spot[1], t * 2, 2), step = w.player_radius + w.ball_radius + 0.05;
    this.near.fill(0);
    this.pos[taker] = [spot[0] + behind[0] * step, spot[1] + behind[1] * step];
    this.vel[taker] = [0, 0];
    this.rest[taker] = f(DECISION);
    if (kind === GOAL_KICK) this.standBack(t, spot);
    else this.defend(kind, taker, spot);
    this.ball = spot;
    this.ballVel = [0, 0];
    this.used = 0;
    this.touch = this.holder = this.taker = taker;
    this.passer = this.lastFrom = this.lastTo = -1;
    this.chain = 0;
    this.piece = kind;
    this.wait = 0;
    this.out = kind;
    this.add(t, "restarts", 1);
  }

  ballOut(line) {
    let last = this.touch;
    for (let k = 0; k < 4; k++) if (this.near[k] >= CONTROL_TIME && this.gap(k) <= this.w.reach) last = k;
    if (last < 0) last = (this.nearest(this.ball[0], this.ball[1], 0, 4) + 2) % 4;
    const t = 1 - team(last);
    const kind = line === 2 ? ((this.ball[0] > 0) === (t === 1) ? GOAL_KICK : CORNER) : KICK_IN;
    this.give(kind, t, this.ball);
  }

  tooSlow() {
    const kind = this.piece === KICK_IN ? KICK_IN : this.piece === CORNER ? GOAL_KICK : FREE_KICK;
    this.give(kind, 1 - team(this.taker), this.ball);
  }

  // --- tracking -----------------------------------------------------------------------------------------------------

  /** What a kick just made by player k is: 2 a shot on target, 1 aimed at the teammate, 0 neither. */
  aimOf(k, mayScore) {
    const { w, pos, vel, ball: b, ballVel: v } = this, m = mate(k);
    const apart = len(pos[m][0] - b[0], pos[m][1] - b[1]);
    let aimed = 0;
    for (let n = 1; n <= 20; n++) {
      const t = n * 0.1, part = (1 - Math.exp(-w.drag * t)) / w.drag, ax = v[0] * part, ay = v[1] * part, x = b[0] + ax, y = b[1] + ay;
      if (Math.abs(x) > LENGTH) {
        const cross = b[1] + (side(k) * LENGTH - b[0]) / ax * ay;
        return mayScore && x * side(k) > 0 && Math.abs(cross) <= w.goal_half ? 2 : aimed;
      }
      if (Math.abs(y) > WIDTH) return aimed;
      if (apart >= PASS_LENGTH && t <= 1.5 && len(ax, ay) >= PASS_LENGTH && len(pos[m][0] + vel[m][0] * t - x, pos[m][1] + vel[m][1] * t - y) <= PASS_AIM) aimed = 1;
    }
    return aimed;
  }

  finishPass(receiver) {
    const k = this.passer, t = team(k);
    if (len(this.ball[0] - this.passStart[0], this.ball[1] - this.passStart[1]) < PASS_LENGTH) return;
    this.add(t, this.passRestart ? "restart_passes" : "completed", 1);
    if (this.lastFrom === receiver && this.lastTo === k && this.lastAge <= ONE_TWO_TIME) this.add(t, "one_twos", 1);
    this.lastFrom = k;
    this.lastTo = receiver;
    this.lastAge = 0;
    this.chain++;
    this.passed = [k, receiver];
  }

  track(kick, kickers, pokes, touched) {
    const inReach = [0, 0], sides = [0, 0], players = kickers || touched;
    for (let k = 0; k < 4; k++) if (this.gap(k) <= this.w.reach) inReach[team(k)]++;
    let control = -1, kicker = -1, closest = 1e6;
    for (let k = 0; k < 4; k++) {
      const t = team(k), gap = this.gap(k);
      if (players & (1 << k) && gap < closest) { closest = gap; this.touch = k; }
      if (kickers & ~pokes & (1 << k)) { sides[t] = 1; kicker = k; }
      if (gap <= this.w.reach && inReach[1 - t] === 0 && !this.barred(k)) {
        this.near[k] = f(this.near[k] + DT);
        if (this.near[k] >= CONTROL_TIME) control = k;
      } else this.near[k] = 0;
    }
    if (sides[0] + sides[1] === 2) kicker = -1;
    if (kicker >= 0) control = kicker;

    this.passAge = f(this.passAge + DT);
    this.lastAge = f(this.lastAge + DT);
    const p = this.passer;
    if (p >= 0) {
      const t = team(p);
      for (let j = 0; j < 4; j++) if (team(j) !== t && (kickers | touched) & (1 << j)) this.passSpoiled = 1;
      if (control >= 0 && team(control) !== t) {
        if (!this.passRestart) this.add(t, "intercepted", 1);
        this.passer = -1;
      } else if (control >= 0 && control === mate(p)) {
        if (!this.passSpoiled) this.finishPass(control);
        this.passer = -1;
      } else if (this.passAge > PASS_LIFE) this.passer = -1;
      else if (this.passAge > f(0.15) && (control === p || touched & (1 << p))) this.passer = -1;
    }

    let fresh = 0, mayScore = true;
    if (this.piece > 0) {
      if (this.piece > IN_FLIGHT) {
        if ((kickers | touched) & ~(1 << this.taker) || kickers !== 0 || control >= 0) this.piece = 0;
      } else if (kicker === this.taker) {
        mayScore = this.piece !== KICK_IN && this.piece !== FREE_KICK;
        this.piece += IN_FLIGHT;
        fresh = 1;
      }
    }

    if (control >= 0) {
      if (this.holder >= 0 && team(this.holder) !== team(control)) { this.lastFrom = this.lastTo = -1; this.chain = 0; }
      this.holder = control;
    }

    for (let k = 0; k < 4; k++) if (kickers & (1 << k)) {
      if (kick[k] !== QUICK && !(pokes & (1 << k))) this.add(team(k), "kicks", 1);
      this.near[k] = 0;
    }
    if (kicker >= 0) {
      const aim = kick[kicker] === QUICK ? 0 : this.aimOf(kicker, mayScore);
      this.passer = -1;
      if (aim === 2) this.add(team(kicker), "shots", 1);
      if (aim === 1) {
        if (!fresh) this.add(team(kicker), "attempts", 1);
        this.passer = kicker;
        this.passRestart = fresh;
        this.passAge = 0;
        this.passStart = [...this.ball];
        this.passSpoiled = 0;
      }
    }
  }

  trackGoal(goal) {
    const t = goal > 0 ? 0 : 1;
    this.goal = goal;
    this.over = true;
    this.score[t]++;
    this.add(t, "goals", 1);
    const scorer = this.touch;
    if (scorer < 0 || team(scorer) !== t) return this.add(1 - t, "own_goals", 1);
    this.scorer = scorer;
    if (this.holder >= 0 && team(this.holder) === t) {
      this.add(t, "passes_before_goals", this.chain);
      if (this.lastTo === scorer && this.lastAge <= ASSIST_TIME) this.add(t, "assists", 1);
    }
  }

  trackShape(seconds) {
    const { holder, ball: b, pos, vel } = this;
    if (holder >= 0) this.add(team(holder), "possession", seconds);
    for (let t = 0; t < 2; t++) {
      const s = t ? -1 : 1, a = 2 * t;
      this.add(t, "teammate_distance", seconds * this.apart(a, a + 1));
      const chasing = [a, a + 1].every((k) => this.gap(k) <= CHASE_RANGE && (b[0] - pos[k][0]) * vel[k][0] + (b[1] - pos[k][1]) * vel[k][1] > 0);
      if (chasing) this.add(t, "both_chase", seconds);
      let covered = false;
      if (holder >= 0 && team(holder) === t && b[0] * s > 0 && this.gap(holder) <= 2) {
        const o = pos[mate(holder)], lx = -s * LENGTH - b[0], ly = -b[1];
        const along = ((o[0] - b[0]) * lx + (o[1] - b[1]) * ly) / (lx * lx + ly * ly);
        if (along * len(lx, ly) >= COVER_BEHIND && along <= 1) covered = len(b[0] + lx * along - o[0], b[1] + ly * along - o[1]) <= COVER_BEHIND;
      }
      if (covered) {
        const before = this.cover[t];
        this.cover[t] = f(before + f(seconds));
        if (before < COVER_TIME && this.cover[t] >= COVER_TIME) this.add(t, "attack_cover", 1);
      } else this.cover[t] = 0;
    }
  }

  // --- playing ------------------------------------------------------------------------------------------------------

  /** Ball in the middle, players at random places in their own half, one team the mirror of the other. */
  kickOff() {
    const between = (low, high) => low + (high - low) * this.chance();
    this.ball = [0, 0];
    this.ballVel = [0, 0];
    for (let k = 0; k < 2; k++) {
      const p = [between(1 - LENGTH, -2), between(1 - WIDTH, WIDTH - 1)];
      this.pos[k] = p;
      this.pos[k + 2] = [-p[0], -p[1]];
      this.vel[k] = [0, 0];
      this.vel[k + 2] = [0, 0];
    }
    this.touch = this.holder = this.passer = this.lastFrom = this.lastTo = -1;
    this.chain = this.piece = 0;
    this.near = [0, 0, 0, 0];
    this.rest = [0, 0, 0, 0];
    this.quick = [0, 0, 0, 0]; // seconds until the player can make another quick move
    this.cover = [0, 0];
  }

  /** Part of a decision: `begin` for its first part. After a goal, `last` holds how everything stood when it went in. */
  step(move, kick, substeps = 10, begin = true) {
    this.goal = this.out = this.burst = 0;
    this.over = false;
    this.last = this.passed = null;
    this.scorer = -1;
    if (begin) this.used = 0;
    this.struck = 0;
    for (let n = 0; n < substeps && !this.over; n++) {
      this.movePlayers(move);
      const kicked = this.kickBall(move, kick), kickers = kicked & 255;
      this.used |= kickers;
      this.struck |= kickers;
      const [touched, out, goal] = this.moveBall(this.used, move);
      this.track(kick, kickers, kicked >> POKED, touched);
      if (goal !== 0 && this.piece !== KICK_IN + IN_FLIGHT && this.piece !== FREE_KICK + IN_FLIGHT) this.trackGoal(goal);
      else if (out || goal) this.ballOut(goal ? 2 : out);
      else if (this.piece > IN_FLIGHT && touched & (1 << this.taker)) this.give(FREE_KICK, 1 - team(this.taker), this.ball);
      else if (this.waiting()) {
        this.wait = f(this.wait + DT);
        if (this.wait > TAKE_TIME) this.tooSlow();
      }
    }
    this.trackShape(substeps * 0.01);
    if (this.over) {
      this.last = { ball: [...this.ball], pos: this.pos.map((p) => [...p]) };
      this.kickOff();
    }
  }

  /** What player k sees, as if every team attacked to the right: positions, speeds and the waits for the next quick move. */
  see(k, out = new Float32Array(SEES)) {
    const { pos, vel, w } = this, s = side(k), top = w.top_speed, limit = w.quick_wait;
    const mx = pos[k][0] * s, my = pos[k][1] * s, bx = this.ball[0] * s, by = this.ball[1] * s, dx = bx - mx, dy = by - my, gap = len(dx, dy);
    const g = unit(LENGTH - bx, -by), h = unit(-LENGTH - bx, -by), size = Math.max(gap, 1e-6), wait = (j) => (limit > 0 ? this.quick[j] / limit : 0);
    out.set([
      mx / LENGTH, my / WIDTH, bx / LENGTH, by / WIDTH, vel[k][0] * s / top, vel[k][1] * s / top, dx / 5, dy / 5,
      this.ballVel[0] * s / 9, this.ballVel[1] * s / 9, dx / size, dy / size, Math.min(gap, 3) / 3, g[0], g[1], h[0], h[1],
    ]);
    const other = (j, at) => out.set([(pos[j][0] * s - mx) / 10, (pos[j][1] * s - my) / 10, vel[j][0] * s / top, vel[j][1] * s / top], at);
    // Opponents are ordered by who is nearer the ball, so they carry no name or number.
    let first = (1 - team(k)) * 2;
    if (this.gap(first + 1) < this.gap(first)) first++;
    other(mate(k), 17);
    other(first, 21);
    other(mate(first), 25);
    out.set([wait(k), wait(mate(k)), wait(first), wait(mate(first))], OBS);
    return out;
  }
}
