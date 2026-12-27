export default function play(s, memory) {
  const SQ = Math.SQRT1_2;
  const DIRS = [
    [0, 0], [1, 0], [SQ, SQ], [0, 1], [-SQ, SQ],
    [-1, 0], [-SQ, -SQ], [0, -1], [SQ, -SQ]
  ];
  const GOAL = { x: 15, y: 0 };
  const OWN_GOAL = { x: -15, y: 0 };

  if (typeof memory.block !== 'number') memory.block = 0; // ticks left in which we must not touch the ball
  if (typeof memory.cool !== 'number') memory.cool = 0;   // ticks left before we may kick again
  if (memory.block > 0) memory.block--;
  if (memory.cool > 0) memory.cool--;

  const me = s.me;
  const mate = s.mate;
  const ball = s.ball;
  const foes = s.foes || [];

  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const clampPt = (p) => ({ x: clamp(p.x, -14.6, 14.6), y: clamp(p.y, -9.6, 9.6) });
  const unit = (x, y) => {
    const l = Math.hypot(x, y);
    return l > 1e-9 ? [x / l, y / l] : [0, 0];
  };

  // Pick the discrete move whose direction best matches (x, y).
  const moveToward = (x, y, stop) => {
    const l = Math.hypot(x, y);
    if (l < 1e-9 || l < stop) return 0;
    const ux = x / l, uy = y / l;
    let best = 0, bestScore = -2;
    for (let m = 1; m <= 8; m++) {
      const sc = ux * DIRS[m][0] + uy * DIRS[m][1];
      if (sc > bestScore) { bestScore = sc; best = m; }
    }
    return best;
  };

  // Choose the move that, combined with a kick, sends the ball closest to aim.
  const kickMove = (aim) => {
    let [ux, uy] = unit(ball.x - me.x, ball.y - me.y);
    if (ux === 0 && uy === 0) ux = 1;
    const [tx, ty] = unit(aim.x - ball.x, aim.y - ball.y);
    let best = 0, bestScore = -2;
    for (let m = 0; m <= 8; m++) {
      const vx = ux + 1.5 * DIRS[m][0];
      const vy = uy + 1.5 * DIRS[m][1];
      if (m > 0 && vx * ux + vy * uy < 0) continue; // never backwards
      const [nx, ny] = unit(vx, vy);
      const sc = nx * tx + ny * ty;
      if (sc > bestScore) { bestScore = sc; best = m; }
    }
    return best;
  };

  // Time for a ball kicked at speed v0 to travel distance D (ball loses 0.6 of speed per second).
  const arrival = (D, v0) => {
    const r = 0.6 * D / v0;
    return r < 0.95 ? -Math.log(1 - r) / 0.6 : null;
  };

  // Roles: the player nearer the ball chases. Both teammates compute the same answer.
  const sortedFoes = foes.slice().sort((a, b) => dist(a, ball) - dist(b, ball));
  const dMe = dist(me, ball);
  const dMate = dist(mate, ball);
  const foeBall = sortedFoes.length ? dist(sortedFoes[0], ball) : 99;
  const nearerToBall = dMe < dMate ||
    (dMe === dMate && (me.x < mate.x || (me.x === mate.x && me.y < mate.y)));
  const chaser = nearerToBall && memory.block === 0;
  const sideSign = me.y >= mate.y ? 1 : -1;
  const [gx, gy] = unit(GOAL.x - ball.x, GOAL.y - ball.y);
  const ballStill = Math.hypot(ball.vx, ball.vy) < 0.15;

  // ---- Support player ----
  if (!chaser) {
    let target;
    const foeHas = foeBall + 0.5 < Math.min(dMe, dMate);
    if (foeHas) {
      // Defend: sit between the ball and our goal, on our lane.
      target = {
        x: ball.x + (OWN_GOAL.x - ball.x) * 0.5,
        y: ball.y * 0.4 + sideSign * 2.5
      };
    } else {
      // Attack: get open ahead of the ball, on our side.
      target = { x: ball.x + gx * 5, y: ball.y + gy * 5 + sideSign * 3.5 };
    }
    target = clampPt(target);
    return { move: moveToward(target.x - me.x, target.y - me.y, 0.4), kick: 0 };
  }

  // ---- Chaser ----
  const inRange = dMe <= 0.85;
  let nearestFoe = 99;
  for (const f of foes) nearestFoe = Math.min(nearestFoe, dist(f, me));
  const pressure = nearestFoe < 2.2;

  // Aim the shot away from a defender near the goal.
  const keepers = foes.filter(f => f.x > 9);
  let goalY = 0;
  if (keepers.length) {
    const fy = keepers.reduce((a, f) => a + f.y, 0) / keepers.length;
    goalY = fy >= 0 ? -2.2 : 2.2;
  }

  // Walk with the ball toward goal, steering around nearby foes.
  const dribble = () => {
    const [ux, uy] = unit(GOAL.x - me.x, goalY - me.y);
    let px = ux, py = uy;
    for (const f of foes) {
      const r = dist(f, me);
      if (r > 1e-6 && r < 3) {
        const w = (3 - r) / 3 * 2;
        px += (me.x - f.x) / r * w;
        py += (me.y - f.y) / r * w;
      }
    }
    return moveToward(px, py, 0);
  };

  if (inRange && memory.cool === 0) {
    if (ballStill) {
      // Restart or stopped ball: pass to the mate or play it forward. No direct shot.
      let aim, kick;
      if (mate.x >= ball.x - 3) {
        aim = { x: mate.x, y: mate.y };
        kick = dist(ball, mate) > 10 ? 2 : 1;
      } else {
        aim = { x: Math.min(ball.x + 8, 12), y: 0 };
        kick = 2;
      }
      memory.block = 25; // we may not touch the ball again for about 2.5 s
      memory.cool = 5;
      return { move: kickMove(aim), kick };
    }

    // Possible pass target: the mate's position, led by the ball's travel time.
    let pass = null;
    const mateFoe = foes.length ? Math.min(...foes.map(f => dist(f, mate))) : 99;
    if (mateFoe > 2.5 && mate.x > ball.x + 1.5) {
      const t = arrival(dist(ball, mate), 13);
      if (t !== null) {
        pass = clampPt({ x: mate.x + mate.vx * t, y: mate.y + mate.vy * t });
      }
    }

    const dGoal = dist(ball, GOAL);
    let kick = 0, aim = null;
    if (dGoal <= 10 && (!pressure || dGoal <= 6)) {
      kick = 2;
      aim = { x: GOAL.x, y: goalY };
    } else if (pressure) {
      if (pass) {
        kick = 1;
        aim = pass;
      } else {
        kick = 2;
        aim = clampPt({ x: ball.x + 10, y: ball.y * 0.5 });
      }
    } else if (pass && mate.x > ball.x + 5) {
      kick = 1;
      aim = pass;
    }

    if (kick > 0) {
      memory.cool = 5;
      return { move: kickMove(aim), kick };
    }
    return { move: dribble(), kick: 0 };
  }

  if (inRange) {
    // Kick is cooling down: keep control of the ball and carry it.
    return { move: dribble(), kick: 0 };
  }

  // Ball out of reach: go and get it.
  let pt = { x: ball.x, y: ball.y };
  if (!ballStill) {
    // Predict where the ball will be when we arrive.
    let t = dMe / 5;
    for (let i = 0; i < 3; i++) {
      const f = (1 - Math.exp(-0.6 * t)) / 0.6;
      pt = { x: ball.x + ball.vx * f, y: ball.y + ball.vy * f };
      t = dist(me, pt) / 5;
    }
  }

  // Approach from behind the ball (relative to the goal), going wide if we are in front.
  let target = pt;
  if (dist(me, pt) > 2.0) {
    if (me.x > pt.x - 0.5) {
      const side = me.y >= pt.y ? 1 : -1;
      target = { x: pt.x - 1.2, y: pt.y + side * 2.2 };
    } else {
      target = { x: pt.x - gx, y: pt.y - gy };
    }
  }
  target = clampPt(target);

  // Use a quick burst to close a long gap when it is available.
  if ((me.wait || 0) <= 0 && dist(me, target) > 3) {
    memory.cool = 5;
    return { move: moveToward(target.x - me.x, target.y - me.y, 0), kick: 3 };
  }

  return { move: moveToward(target.x - me.x, target.y - me.y, 0.25), kick: 0 };
}
