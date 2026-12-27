const S = Math.SQRT1_2;
// Index = move code: 0 stand, 1 right, 2 right-up, 3 up, 4 left-up, 5 left, 6 left-down, 7 down, 8 right-down
const DIRS = [[0, 0], [1, 0], [S, S], [0, 1], [-S, S], [-1, 0], [-S, -S], [0, -1], [S, -S]];

function hyp(x, y) { return Math.sqrt(x * x + y * y); }
function unit(x, y) { const l = hyp(x, y); return l > 1e-9 ? [x / l, y / l] : [0, 0]; }
function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }
function dist(a, b) { return hyp(a.x - b.x, a.y - b.y); }
function speed(p) { return hyp(p.vx, p.vy); }

// Pick the move code whose direction best matches the wanted offset.
function moveToward(me, tx, ty, stop) {
  const dx = tx - me.x, dy = ty - me.y;
  if (hyp(dx, dy) < stop) return 0;
  const [ux, uy] = unit(dx, dy);
  let best = 1, bestDot = -Infinity;
  for (let k = 1; k < 9; k++) {
    const d = ux * DIRS[k][0] + uy * DIRS[k][1];
    if (d > bestDot) { bestDot = d; best = k; }
  }
  return best;
}

// Choose the move code that makes the kick direction (u + 1.5*move) best match the target.
function aimKick(me, ball, tx, ty) {
  const [ex, ey] = unit(ball.x - me.x, ball.y - me.y);
  const [dx, dy] = unit(tx - ball.x, ty - ball.y);
  let best = { move: 0, cos: -2 };
  for (let k = 0; k < 9; k++) {
    const rx = ex + 1.5 * DIRS[k][0];
    const ry = ey + 1.5 * DIRS[k][1];
    if (rx * ex + ry * ey <= 0) continue; // would kick backwards
    const [nx, ny] = unit(rx, ry);
    const c = nx * dx + ny * dy;
    if (c > best.cos) best = { move: k, cos: c };
  }
  return best;
}

// A player is taking a restart: ball still, 0.6-0.9 m away, both stationary.
function isRestartFor(p, ball) {
  const d = dist(p, ball);
  return d > 0.6 && d <= 0.9 && speed(p) < 0.05 && speed(ball) < 0.05;
}

// Both teammates compute the same answer from the same numbers, so exactly one of them chases.
function isChaser(s) {
  const dm = dist(s.me, s.ball), dt = dist(s.mate, s.ball);
  if (Math.abs(dm - dt) > 1e-6) return dm < dt;
  return s.me.y < s.mate.y || (s.me.y === s.mate.y && s.me.x < s.mate.x);
}

// Height on the goal line to aim at, avoiding the nearest opponent.
function goalAimY(s) {
  let ty = clamp(s.ball.y * 0.4, -1.5, 1.5);
  const f = s.foes && s.foes[0];
  if (f && dist(f, s.ball) < 3) ty = f.y >= s.ball.y ? -2.3 : 2.3;
  return ty;
}

export default function play(s, memory) {
  if (memory.tick === undefined) {
    memory.tick = 0;
    memory.lastKick = -100;
    memory.hold = -1;
  }
  memory.tick += 1;
  const now = memory.tick;
  const ready = now - memory.lastKick >= 5; // 0.5 s kick cooldown
  const me = s.me, mate = s.mate, ball = s.ball;
  const dBall = dist(me, ball);
  const holding = now < memory.hold;

  const out = (move, kick) => {
    if (kick > 0) memory.lastKick = now;
    return { move, kick };
  };

  // 1. We are taking a restart: pass it, then stay off the ball for a while.
  if (isRestartFor(me, ball)) {
    let tx, ty;
    if (mate.x > ball.x - 3) { tx = mate.x; ty = mate.y; }
    else { tx = clamp(ball.x + 8, -14, 14); ty = clamp(ball.y, -6, 6); }
    const a = aimKick(me, ball, tx, ty);
    memory.hold = now + 30;
    return out(a.move, 1);
  }

  // 2. Opponent is taking a restart: keep 6 m away.
  const foeRestart = s.foes.some(f => isRestartFor(f, ball));
  if (foeRestart && dBall < 6) {
    const [ax, ay] = unit(me.x - ball.x, me.y - ball.y);
    const tx = clamp(ball.x + ax * 6.5, -14.5, 14.5);
    const ty = clamp(ball.y + ay * 6.5, -9.5, 9.5);
    return out(moveToward(me, tx, ty, 0.3), 0);
  }

  // 3. Opportunistic shot whenever the ball is in kick range and aimed well.
  if (dBall <= 0.9 && !holding && ready) {
    const ty = goalAimY(s);
    const a = aimKick(me, ball, 15, ty);
    if (a.cos > 0.85) return out(a.move, 2);
  }

  // 4. Chaser: go for the ball, dribble and set up shots.
  if (isChaser(s)) {
    if (dBall <= 0.9) {
      if (holding) {
        const [ax, ay] = unit(me.x - ball.x, me.y - ball.y);
        return out(moveToward(me, me.x + ax * 2, me.y + ay * 2, 0.3), 0);
      }
      // Get on the far side of the ball from goal so the next kick points at goal.
      const ty = goalAimY(s);
      const [dx, dy] = unit(15 - ball.x, ty - ball.y);
      const sx = ball.x - dx * 0.6, sy = ball.y - dy * 0.6;
      return out(moveToward(me, sx, sy, 0.15), 0);
    }
    // Chase with a short lead on the ball's motion.
    const t = Math.min(1, dBall / 6);
    const px = ball.x + ball.vx * t;
    const py = ball.y + ball.vy * t;
    if (!holding && dBall > 3 && me.wait <= 0) {
      const m = moveToward(me, px, py, 0.3);
      if (m !== 0) return out(m, 3); // quick burst to close the gap
    }
    return out(moveToward(me, px, py, 0.1), 0);
  }

  // 5. Supporter: defend when the ball is in our half, otherwise get ahead on the far side.
  let tx, ty;
  if (ball.x < -1) {
    tx = clamp(ball.x - 3, -13.5, -2);
    ty = clamp(ball.y * 0.6, -3.5, 3.5);
  } else {
    tx = clamp(ball.x + 4, -3, 11);
    ty = clamp(ball.y + (me.y >= ball.y ? 3.5 : -3.5), -7, 7);
  }
  return out(moveToward(me, tx, ty, 0.5), 0);
}
