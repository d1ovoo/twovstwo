export default function play(s, memory) {
  const me = s.me;
  const mate = s.mate;
  const ball = s.ball;
  const foes = s.foes || [];

  const GOAL_X = 15;
  const EPS = 1e-9;
  const R = Math.SQRT1_2;

  // Move code -> direction. Index 0 means stand still.
  const DIRS = [
    [0, 0], [1, 0], [R, R], [0, 1], [-R, R],
    [-1, 0], [-R, -R], [0, -1], [R, -R],
  ];

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const dist = (a, b) => Math.hypot(b.x - a.x, b.y - a.y);
  const speedOf = (p) => Math.hypot(p.vx, p.vy);
  const unit = (x, y) => {
    const l = Math.hypot(x, y);
    return l < EPS ? [0, 0] : [x / l, y / l];
  };

  const dBall = dist(me, ball);
  const dMate = dist(mate, ball);

  // Move code whose direction is closest to the wanted vector.
  const codeToward = (dx, dy) => {
    const [ux, uy] = unit(dx, dy);
    if (ux === 0 && uy === 0) return 0;
    let best = 1;
    let bestDot = -2;
    for (let k = 1; k <= 8; k++) {
      const d = DIRS[k][0] * ux + DIRS[k][1] * uy;
      if (d > bestDot) { bestDot = d; best = k; }
    }
    return best;
  };

  // Walk towards (x, y); stand still when already within `stop` metres.
  const walkTo = (x, y, stop) => {
    const dx = x - me.x;
    const dy = y - me.y;
    if (Math.hypot(dx, dy) < stop) return 0;
    return codeToward(dx, dy);
  };

  // Kick direction = unit(ball - me) + 1.5 * unit(move).
  // Choose the move whose kick points closest to the target (tx, ty).
  // Returns { code, score } where score is the cosine of the aiming error.
  const bestAim = (tx, ty) => {
    const [dx, dy] = unit(ball.x - me.x, ball.y - me.y);
    const [wx, wy] = unit(tx - ball.x, ty - ball.y);
    const hasD = dx !== 0 || dy !== 0;
    let best = { code: 0, score: -2 };
    for (let k = 0; k <= 8; k++) {
      const [nx, ny] = unit(dx + 1.5 * DIRS[k][0], dy + 1.5 * DIRS[k][1]);
      if (nx === 0 && ny === 0) continue;
      if (hasD && nx * dx + ny * dy <= 0) continue; // never backwards
      const score = nx * wx + ny * wy;
      if (score > best.score) best = { code: k, score };
    }
    return best;
  };

  const nearestFoe = () => {
    let best = null;
    let bestD = Infinity;
    for (const f of foes) {
      const d = dist(me, f);
      if (d < bestD) { bestD = d; best = f; }
    }
    return best;
  };

  // Height of the goal the most advanced opponent is less likely to cover.
  const openGoalY = () => {
    let keeper = null;
    for (const f of foes) {
      if (!keeper || f.x > keeper.x) keeper = f;
    }
    if (keeper && keeper.x > 9) return keeper.y >= 0 ? -1.8 : 1.8;
    return 0;
  };

  // Pass to the teammate, leading them and allowing for the ball's decay (0.6/s).
  const passTo = () => {
    let tx = mate.x;
    let ty = mate.y;
    if (dist(ball, { x: tx, y: ty }) > 18) return null;
    for (let i = 0; i < 2; i++) {
      const D = dist(ball, { x: tx, y: ty });
      const frac = 1 - (0.6 * D) / 13;
      const t = frac > 0.05 ? -Math.log(frac) / 0.6 : 0;
      tx = mate.x + mate.vx * t;
      ty = mate.y + mate.vy * t;
    }
    const aim = bestAim(tx, ty);
    return aim.score > 0.93 ? { move: aim.code, kick: 1 } : null;
  };

  const dribble = (foe, fd) => {
    if (foe && fd < 2.5) {
      // Run past the close opponent on the side with more room.
      const side = me.y >= foe.y ? 1 : -1;
      return { move: walkTo(me.x + 2.5, clamp(me.y + side * 2.5, -8, 8), 0.3), kick: 0 };
    }
    return { move: walkTo(13, 0, 0.3), kick: 0 };
  };

  // I have the ball (or it is within reach).
  const withBall = () => {
    const foe = nearestFoe();
    const fd = foe ? dist(me, foe) : Infinity;
    const gy = openGoalY();

    if (ball.x > 6.5) {
      const aim = bestAim(GOAL_X, gy);
      if (aim.score > 0.93 || (ball.x > 11 && aim.score > 0.7) || ball.x > 12.5) {
        return { move: aim.code, kick: 2 };
      }
    }

    const mateOpen = foes.every((f) => dist(f, mate) > 2.5);
    if (mateOpen && mate.x > me.x + 3 && (fd < 2.5 || mate.x > me.x + 6)) {
      const p = passTo();
      if (p) return p;
    }

    if (ball.x > 6.5) return { move: walkTo(14, gy, 0.3), kick: 0 };
    return dribble(foe, fd);
  };

  // I am the team's chaser: go to the ball, from behind if possible.
  const chase = () => {
    if (dBall < 0.9) return withBall();

    // Unit vector from the ball towards the opponents' goal.
    const [gx, gy] = unit(GOAL_X - ball.x, -ball.y);
    const onFarSide = (me.x - ball.x) * gx + (me.y - ball.y) * gy < -0.3;
    const target = onFarSide
      ? ball
      : { x: ball.x - gx * 0.7, y: ball.y - gy * 0.7 };

    if (dist(me, target) > 4 && (me.wait || 0) <= 0) {
      // Quick move burst to close the gap faster.
      return { move: codeToward(target.x - me.x, target.y - me.y), kick: 3 };
    }
    return { move: walkTo(target.x, target.y, 0.2), kick: 0 };
  };

  // My teammate is the chaser: defend or offer a passing option.
  const support = () => {
    if (dBall < 0.9) return withBall();

    if (ball.x < -2) {
      // Stay between the ball and my own goal.
      const tx = clamp(-15 + (ball.x + 15) * 0.4, -14, -1);
      const ty = clamp(ball.y * 0.5, -4, 4);
      return { move: walkTo(tx, ty, 0.5), kick: 0 };
    }

    // Offer a passing option ahead of the ball, on the far side from it.
    const tx = clamp(ball.x + 3, -2, 10);
    const ty = ball.y >= 0 ? -3.5 : 3.5;
    return { move: walkTo(tx, ty, 0.5), kick: 0 };
  };

  // My own restart: I stand still 0.75 m from the still ball.
  const restart = () => {
    let tx = clamp(ball.x + 8, -13, 13);
    let ty = clamp(ball.y * 0.5, -4, 4);
    if (mate.x > ball.x + 2 && foes.every((f) => dist(f, mate) > 3)) {
      tx = mate.x + mate.vx * 0.5;
      ty = mate.y + mate.vy * 0.5;
    }
    const aim = bestAim(tx, ty);
    return { move: aim.code, kick: 1 };
  };

  // ---- main dispatch ----

  if (speedOf(me) < 0.05 && speedOf(ball) < 0.05 && dBall > 0.5 && dBall < 0.95) {
    return restart();
  }

  // Both players compute the same ordering from the same state,
  // so exactly one of them becomes the chaser.
  const eps = 0.05;
  const iAmChaser =
    dBall < dMate - eps ||
    (Math.abs(dBall - dMate) <= eps &&
      (me.x < mate.x || (me.x === mate.x && me.y < mate.y)));

  if (iAmChaser || (ball.x < -8 && dBall < 8)) return chase();
  return support();
}
