const R2 = Math.SQRT1_2;
// move codes 0..8 as unit direction vectors
const MOVES = [
  [0, 0],
  [1, 0],
  [R2, R2],
  [0, 1],
  [-R2, R2],
  [-1, 0],
  [-R2, -R2],
  [0, -1],
  [R2, -R2],
];
const GOAL_X = 15;
const PX = 14.3; // usable pitch half-width
const PY = 9.3;  // usable pitch half-height

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const spd = (p) => Math.hypot(p.vx || 0, p.vy || 0);

// move code for a desired direction (nearest of the 8 directions)
function moveCode(dx, dy) {
  if (Math.hypot(dx, dy) < 1e-6) return 0;
  let k = Math.round(Math.atan2(dy, dx) / (Math.PI / 4));
  k = ((k % 8) + 8) % 8;
  return k + 1;
}

// walk towards a point, braking early enough to stop on it
function goTo(me, tx, ty) {
  const dx = tx - me.x, dy = ty - me.y;
  if (Math.hypot(dx, dy) < spd(me) / 3 + 0.2) return 0;
  return moveCode(dx, dy);
}

// kick direction when the ball is in range and move mi is pressed
function kickDir(me, ball, mi) {
  let dx = ball.x - me.x, dy = ball.y - me.y;
  const l = Math.hypot(dx, dy);
  if (l < 1e-6) return null;
  dx /= l; dy /= l;
  let vx = dx, vy = dy;
  if (mi !== 0) {
    vx += 1.5 * MOVES[mi][0];
    vy += 1.5 * MOVES[mi][1];
  }
  const m = Math.hypot(vx, vy);
  if (m < 1e-6) return null;
  vx /= m; vy /= m;
  if (vx * dx + vy * dy < 0) return null; // never backwards
  return [vx, vy];
}

// distance from point p to the segment starting at a, running along unit (ux, uy) for len
function segDist(p, a, ux, uy, len) {
  const px = p.x - a.x, py = p.y - a.y;
  const t = clamp(px * ux + py * uy, 0, len);
  return Math.hypot(px - t * ux, py - t * uy);
}

// best kick over all speeds and move codes: a clear shot, else a clear pass to the mate
function bestKick(me, mate, foes, ball, allowShot) {
  const mp = { x: mate.x + (mate.vx || 0) * 0.6, y: mate.y + (mate.vy || 0) * 0.6 };
  const mateGuards = foes.filter((f) => dist(f, mp) < 2).length;
  const passOk = mp.x >= ball.x - 3;
  let best = null;
  const consider = (score, mi, speed) => {
    if (!best || score > best.score) best = { score, mi, speed };
  };

  for (const speed of [18, 13]) {
    for (let mi = 0; mi < 9; mi++) {
      const u = kickDir(me, ball, mi);
      if (!u) continue;
      const vx = u[0] * speed + 0.3 * (me.vx || 0);
      const vy = u[1] * speed + 0.3 * (me.vy || 0);
      const sp = Math.hypot(vx, vy);
      if (sp < 2) continue;
      const wx = vx / sp, wy = vy / sp;
      const roll = sp / 0.6;
      const open = (L) => !foes.some((f) => segDist(f, ball, wx, wy, L) < 0.9);

      if (allowShot && wx > 0.05) {
        const tc = (GOAL_X - ball.x) / wx;
        const yAt = ball.y + wy * tc;
        if (tc > 0 && tc < roll - 0.5 && Math.abs(yAt) < 2.6 && open(tc)) {
          consider(100 - Math.abs(yAt) + (speed === 18 ? 2 : 0), mi, speed);
        }
      }

      if (passOk) {
        const px = mp.x - ball.x, py = mp.y - ball.y;
        const along = px * wx + py * wy;
        const lateral = Math.abs(px * wy - py * wx);
        if (along > 0.5 && along < roll - 0.5 && lateral < 0.8 && open(along)) {
          consider(40 + 2 * clamp(mp.x - ball.x, -6, 10) - 12 * mateGuards, mi, speed);
        }
      }
    }
  }
  return best;
}

export default function play(s, memory) {
  memory.t = (memory.t || 0) + 1;
  if (memory.lastKick === undefined) memory.lastKick = -100;
  if (memory.banUntil === undefined) memory.banUntil = -100;
  const t = memory.t;

  const me = s.me, mate = s.mate, ball = s.ball;
  const foes = s.foes || [];

  const ballStill = spd(ball) < 0.05;
  const dMe = dist(me, ball);
  const dMate = dist(mate, ball);
  // exactly one of the two players is the chaser; both players agree on who
  const amChaser =
    dMe < dMate - 1e-6 ||
    (Math.abs(dMe - dMate) <= 1e-6 && (me.x < mate.x || (me.x === mate.x && me.y < mate.y)));

  const banned = t < memory.banUntil;
  const canKick = t - memory.lastKick >= 6 && !banned; // 0.5 s kick cooldown
  const restartMine = ballStill && spd(me) < 0.1 && Math.abs(dMe - 0.75) < 0.1;
  const restartTheirs =
    ballStill && !restartMine &&
    foes.some((f) => spd(f) < 0.1 && Math.abs(dist(f, ball) - 0.75) < 0.1);

  // opponent takes a restart: stay 5 m away from the ball
  if (restartTheirs) {
    const dx = me.x - ball.x, dy = me.y - ball.y;
    const l = Math.hypot(dx, dy) || 1;
    const move = goTo(
      me,
      clamp(ball.x + (dx / l) * 6, -PX, PX),
      clamp(ball.y + (dy / l) * 6, -PY, PY)
    );
    return { move, kick: 0 };
  }

  // we take a restart: kick it now, then stay off the ball until someone else touches it
  if (restartMine) {
    const pick = bestKick(me, mate, foes, ball, false);
    let mi = 0, speed = 18;
    if (pick) {
      mi = pick.mi;
      speed = pick.speed;
    } else {
      let bestX = -2;
      for (let m = 0; m < 9; m++) {
        const u = kickDir(me, ball, m);
        if (u && u[0] > bestX) {
          bestX = u[0];
          mi = m;
        }
      }
    }
    memory.lastKick = t;
    memory.banUntil = t + 30;
    return { move: mi, kick: speed === 18 ? 2 : 1 };
  }

  const inRange = dMe <= 0.88;
  const contested = foes.some((f) => dist(f, ball) < 0.9 && dist(f, ball) < dMe);

  if (amChaser) {
    if (inRange) {
      if (banned) {
        // may not touch the ball again yet: step away
        return { move: moveCode(me.x - ball.x, me.y - ball.y), kick: 0 };
      }
      if (canKick && !contested) {
        const pick = bestKick(me, mate, foes, ball, true);
        if (pick && pick.score > 0) {
          memory.lastKick = t;
          return { move: pick.mi, kick: pick.speed === 18 ? 2 : 1 };
        }
      }
      // no good kick yet: carry the ball towards goal
      return { move: moveCode(GOAL_X - me.x, -me.y), kick: 0 };
    }

    // approach the ball from the side away from the opponent goal
    const gl = Math.hypot(GOAL_X - ball.x, -ball.y) || 1;
    const gx = (GOAL_X - ball.x) / gl, gy = -ball.y / gl;
    const tx = ball.x - gx * 0.7, ty = ball.y - gy * 0.7;

    if ((me.wait || 0) <= 0 && !banned && Math.hypot(tx - me.x, ty - me.y) > 3) {
      const mv = moveCode(tx - me.x, ty - me.y);
      if (mv !== 0) {
        memory.lastKick = t; // a quick move also blocks kicking for 0.5 s
        return { move: mv, kick: 3 };
      }
    }
    return { move: goTo(me, tx, ty), kick: 0 };
  }

  // support player
  if (banned && dMe < 1.6) {
    return { move: moveCode(me.x - ball.x, me.y - ball.y), kick: 0 };
  }
  let tx, ty;
  if (ball.x < -1) {
    // defend: sit between the ball and our goal
    tx = Math.max(-13.5, ball.x - 3.2);
    ty = clamp(ball.y * 0.5, -3.5, 3.5);
  } else {
    // attack: run into space ahead, on the side away from the ball
    tx = clamp(ball.x + 4, -8, 11);
    ty = ball.y >= 0 ? -3 : 3;
  }
  return { move: goTo(me, tx, ty), kick: 0 };
}
