export default function play(s, memory) {
  const me = s.me;
  const mate = s.mate;
  const foes = s.foes || [];
  const ball = s.ball;

  const DIRS = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
    [-1, 1],
    [-1, 0],
    [-1, -1],
    [0, -1],
    [1, -1],
  ];

  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const dist = (ax, ay, bx, by) => Math.hypot(ax - bx, ay - by);

  function vecToMove(dx, dy) {
    const len = Math.hypot(dx, dy);
    if (len < 1e-6) return 0;
    const ux = dx / len;
    const uy = dy / len;
    let best = 0;
    let bestDot = -Infinity;
    for (let i = 1; i < DIRS.length; i++) {
      const [mx, my] = DIRS[i];
      const mLen = Math.hypot(mx, my);
      const dot = (ux * mx + uy * my) / mLen;
      if (dot > bestDot) {
        bestDot = dot;
        best = i;
      }
    }
    return best;
  }

  function aimMoveForKick(targetX, targetY) {
    // Rules: kick goes along (ball - me) + 1.5 * moveDir (no backwards).
    const bx = ball.x - me.x;
    const by = ball.y - me.y;
    const bLen = Math.hypot(bx, by) || 1;
    const ubx = bx / bLen;
    const uby = by / bLen;

    const tx = targetX - ball.x;
    const ty = targetY - ball.y;
    const tLen = Math.hypot(tx, ty) || 1;
    const utx = tx / tLen;
    const uty = ty / tLen;

    let bestMove = 1;
    let bestScore = -Infinity;
    for (let i = 0; i < DIRS.length; i++) {
      const [mx, my] = DIRS[i];
      const mLen = Math.hypot(mx, my);
      const umx = mLen > 0 ? mx / mLen : 0;
      const umy = mLen > 0 ? my / mLen : 0;

      // Reject roughly backwards kicks relative to ball->target
      const dirX = ubx + 1.5 * umx;
      const dirY = uby + 1.5 * umy;
      const dLen = Math.hypot(dirX, dirY) || 1;
      const rx = dirX / dLen;
      const ry = dirY / dLen;
      const align = rx * utx + ry * uty;
      if (align < 0.15) continue;

      // Prefer less extreme move adjustments to preserve accuracy
      const score = align - 0.08 * mLen;
      if (score > bestScore) {
        bestScore = score;
        bestMove = i;
      }
    }
    return bestMove;
  }

  const dMeBall = dist(me.x, me.y, ball.x, ball.y);
  const dMateBall = dist(mate.x, mate.y, ball.x, ball.y);
  const foe0 = foes[0] || { x: 15, y: 0, vx: 0, vy: 0, wait: 0 };
  const foe1 = foes[1] || { x: 15, y: 0, vx: 0, vy: 0, wait: 0 };
  const dFoe0Ball = dist(foe0.x, foe0.y, ball.x, ball.y);

  const meSpeed = Math.hypot(me.vx, me.vy);
  const ballSpeed = Math.hypot(ball.vx, ball.vy);
  const foe0DistFromBall = dist(foe0.x, foe0.y, ball.x, ball.y);

  // Detect own restart: stationary, ~0.75 m from ball, foes kept ~5 m away.
  const isRestart =
    meSpeed < 0.25 &&
    ballSpeed < 0.25 &&
    Math.abs(dMeBall - 0.75) < 0.25 &&
    foe0DistFromBall > 4.2;

  if (isRestart) {
    const mateOpen = mate.x > me.x - 2 && dist(mate.x, mate.y, foe0.x, foe0.y) > 2.2;
    const targetX = mateOpen ? clamp(mate.x + 1.5, -14, 14) : clamp(ball.x + 7, -12, 13);
    const targetY = mateOpen ? clamp(mate.y, -8.5, 8.5) : clamp(-ball.y * 0.5, -7, 7);
    const move = aimMoveForKick(targetX, targetY);
    const kick = mateOpen ? 1 : 2;
    return { move, kick };
  }

  // Track approximate kick cooldown per player without clobbering shared memory.
  memory.cd = memory.cd || {};
  const slotKey = `${Math.round(me.x * 2)}_${Math.round(me.y * 2)}`;
  const lastKickT = memory.cd[slotKey] || -10;
  const nowApprox = (memory.ticks = (memory.ticks || 0) + 0.05);
  const canKick = nowApprox - lastKickT >= 0.45;

  const iAmChaser = dMeBall <= dMateBall + 0.35;
  const ballInOurHalf = ball.x < 0;
  const foeHasBall = dFoe0Ball < 0.95 && dFoe0Ball + 0.15 < dMeBall;

  // Choose best goal y away from the nearer keeper/defender.
  const goalTargetY = clamp(foe0.y > 0 ? -2.1 : 2.1, -2.6, 2.6);

  // If we have the ball within kick range (0.9 m)
  if (dMeBall <= 0.9) {
    const opponentCloserPoke = dFoe0Ball <= 0.9 && dFoe0Ball < dMeBall;
    const underPressure = dFoe0Ball < 1.85;
    const inShootingRange = me.x > 4.5 && Math.abs(me.y) < 9.5;

    // Clear immediately if opponent is poking or we are deep in our own box under pressure
    if (opponentCloserPoke || (me.x < -10.5 && underPressure)) {
      const clearX = clamp(me.x + 12, -14, 15);
      const clearY = mate.x > me.x + 1 ? clamp(mate.y, -8, 8) : clamp(me.y > 0 ? -6 : 6, -8.5, 8.5);
      const move = aimMoveForKick(clearX, clearY);
      if (canKick) memory.cd[slotKey] = nowApprox;
      return { move, kick: 2 };
    }

    // Shoot when in range and not blocked right in front
    if (inShootingRange && canKick && (me.x > 9.5 || !underPressure)) {
      const move = aimMoveForKick(15, goalTargetY);
      memory.cd[slotKey] = nowApprox;
      return { move, kick: 2 };
    }

    // Pass to an open, forward teammate if pressured
    const mateAheadAndOpen =
      mate.x > me.x + 3.0 &&
      dist(mate.x, mate.y, foe0.x, foe0.y) > 2.6 &&
      dist(mate.x, mate.y, foe1.x, foe1.y) > 2.2;

    if (underPressure && mateAheadAndOpen && canKick) {
      const move = aimMoveForKick(clamp(mate.x + 1.5, -14, 14.5), clamp(mate.y, -8.5, 8.5));
      memory.cd[slotKey] = nowApprox;
      return { move, kick: 1 };
    }

    // Quick move to break pressure when available
    if (underPressure && me.wait <= 0.05 && me.x > -9) {
      const escapeY = me.y > 0 ? -4.5 : 4.5;
      const move = vecToMove(Math.min(15 - me.x, 4), escapeY - me.y);
      return { move, kick: 3 };
    }

    // Dribble toward goal
    const dribbleMove = vecToMove(15 - me.x, clamp(goalTargetY * 1.4, -5, 5) - me.y);
    return { move: dribbleMove, kick: 0 };
  }

  // Chaser logic: intercept loose ball or press carrier
  if (iAmChaser) {
    const lead = clamp(dMeBall / 12, 0.05, 0.65);
    const predX = clamp(ball.x + ball.vx * lead * 0.75, -14.8, 14.8);
    const predY = clamp(ball.y + ball.vy * lead * 0.75, -9.8, 9.8);
    const move = vecToMove(predX - me.x, predY - me.y);

    // Burst with quick move only for long chases when not defending our goal mouth
    const shouldBurst =
      me.wait <= 0.05 &&
      dMeBall > 4.5 &&
      !foeHasBall &&
      ball.x > -11 &&
      Math.hypot(predX - me.x, predY - me.y) > 4.0;

    return { move, kick: shouldBurst ? 3 : 0 };
  }

  // Support / Sweeper logic: provide defensive cover and an attacking outlet
  let targetX;
  let targetY;

  if (ballInOurHalf || foeHasBall) {
    // Stay behind the ball as last-line cover near our goal lane
    const goalLaneY = clamp(ball.y * 0.45, -2.6, 2.6);
    targetX = clamp(Math.min(ball.x - 4.5, -9.5), -13.6, 4.0);
    targetY = clamp(goalLaneY, -6.5, 6.5);
  } else {
    // Offset vertically from teammate to stay open for passes
    targetX = clamp(ball.x - 4.0, -11.0, 9.5);
    const oppositeLane = mate.y >= 0 ? -4.8 : 4.8;
    targetY = clamp(oppositeLane + (ball.y > 0 ? -1.2 : 1.2), -8.2, 8.2);
  }

  const move = vecToMove(targetX - me.x, targetY - me.y);
  return { move, kick: 0 };
}
