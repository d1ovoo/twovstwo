// GPT-6 — Competitive 2v2 Football AI
// One-shot tournament submission.

export default function play(s, memory) {
  const me = s.me;
  const mate = s.mate;
  const ball = s.ball;
  const foes = s.foes || [];

  const D = [
    [0, 0],
    [1, 0],
    [0.7071, 0.7071],
    [0, 1],
    [-0.7071, 0.7071],
    [-1, 0],
    [-0.7071, -0.7071],
    [0, -1],
    [0.7071, -0.7071]
  ];

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const hypot = (x, y) => Math.sqrt(x * x + y * y);
  const dist = (a, b) => hypot(a.x - b.x, a.y - b.y);
  const norm = (x, y) => {
    const d = hypot(x, y) || 1;
    return [x / d, y / d];
  };
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];

  const mv = p => [p.vx || 0, p.vy || 0];
  const sp = p => hypot(p.vx || 0, p.vy || 0);

  const dm = dist(me, ball);
  const dt = dist(mate, ball);
  const bs = sp(ball);

  memory.tick = (memory.tick || 0) + 1;
  const tick = memory.tick;

  if (memory.lastKick === undefined) memory.lastKick = -100;
  if (memory.lastBurst === undefined) memory.lastBurst = -100;
  if (memory.possession === undefined) memory.possession = 0;

  // Determine which player is responsible for chasing.
  // Both players calculate the same result.
  let chasing;

  if (Math.abs(dm - dt) > 0.08) {
    chasing = dm < dt;
  } else {
    chasing =
      me.x < mate.x ||
      (me.x === mate.x && me.y < mate.y);
  }

  const foeDist = foes.map(f => dist(f, ball));
  const nearestFoe = Math.min(...foeDist, 100);

  const controlled = dm < 0.88;
  const underPressure = nearestFoe < 2.5;

  const enemyAdvantage =
    nearestFoe < 0.9 && nearestFoe + 0.04 < dm;

  // Track possession without assuming that a match clock
  // or other undocumented data is available.
  if (controlled && nearestFoe > 2.5) {
    memory.possession++;
  } else {
    memory.possession = 0;
  }

  // Predict the rolling ball, including friction.
  function predictBall(t) {
    const v = bs;
    const travel = Math.max(0, v * t - 0.3 * t * t);
    const scale = v > 0.001 ? travel / v : 0;

    return {
      x: clamp(ball.x + (ball.vx || 0) * scale, -14.5, 14.5),
      y: clamp(ball.y + (ball.vy || 0) * scale, -9.5, 9.5)
    };
  }

  // Estimate an interception point.
  let interceptTime = clamp(dm / 5.5, 0.12, 1.3);

  for (let i = 0; i < 4; i++) {
    const p = predictBall(interceptTime);
    interceptTime = clamp(dist(me, p) / 5.5, 0.12, 1.3);
  }

  const intercept = predictBall(interceptTime);

  // Convert a desired movement vector into a discrete command.
  function chooseMove(dx, dy) {
    const vx = me.vx || 0;
    const vy = me.vy || 0;

    const desired = norm(
      dx - vx * 0.32,
      dy - vy * 0.32
    );

    let best = 0;
    let score = -Infinity;

    for (let i = 1; i <= 8; i++) {
      const v = dot(desired, D[i]);

      if (v > score) {
        score = v;
        best = i;
      }
    }

    return best;
  }

  // Distance from a point to a shooting or passing lane.
  function segmentDistance(p, a, b) {
    const dx = b.x - a.x;
    const dy = b.y - a.y;

    const len = dx * dx + dy * dy || 1;

    const t = clamp(
      ((p.x - a.x) * dx + (p.y - a.y) * dy) / len,
      0,
      1
    );

    return hypot(
      p.x - a.x - t * dx,
      p.y - a.y - t * dy
    );
  }

  // Find the safest available angle into the goal.
  function bestShot() {
    const angles = [
      -2.65, 2.65,
      -2.2, 2.2,
      -1.5, 1.5,
      -0.7, 0.7,
      0
    ];

    let best = { x: 15, y: 0 };
    let bestScore = -Infinity;

    for (const y of angles) {
      const target = { x: 15, y };

      let clearance = 12;

      for (const f of foes) {
        clearance = Math.min(
          clearance,
          segmentDistance(f, ball, target)
        );
      }

      let score = clearance * 2;

      // Favor shots away from the goalkeeper.
      for (const f of foes) {
        if (f.x > 10) {
          score += Math.min(
            3,
            Math.abs(f.y - y)
          ) * 0.65;
        }
      }

      // Avoid excessively narrow angles.
      score -= Math.abs(y) * 0.12;

      if (score > bestScore) {
        bestScore = score;
        best = target;
      }
    }

    return best;
  }

  // Choose the movement command that creates the
  // desired kick direction under the game's kick physics.
  function kickMove(target) {
    const base = norm(
      ball.x - me.x,
      ball.y - me.y
    );

    const wanted = norm(
      target.x - ball.x,
      target.y - ball.y
    );

    let best = 0;
    let bestScore = -Infinity;

    for (let i = 0; i <= 8; i++) {
      const direction = norm(
        base[0] + 1.5 * D[i][0],
        base[1] + 1.5 * D[i][1]
      );

      const score = dot(direction, wanted);

      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    }

    return best;
  }

  // Evaluate shooting, passing and advancing.
  function attack() {
    const goal = bestShot();

    let goalClearance = 12;

    for (const f of foes) {
      goalClearance = Math.min(
        goalClearance,
        segmentDistance(f, ball, goal)
      );
    }

    // Shoot when the goal is reachable and the lane
    // is sufficiently clear.
    if (
      ball.x > 5 ||
      goalClearance > 1.35 ||
      ball.x > 11
    ) {
      return {
        move: kickMove(goal),
        kick: 2
      };
    }

    // A long forward pass is worthwhile only when
    // the teammate is genuinely ahead and unmarked.
    const mateAhead = mate.x > ball.x + 7;
    const mateDistance = dist(ball, mate);

    if (mateAhead && mateDistance > 12 && mateDistance < 22) {
      const target = {
        x: mate.x + (mate.vx || 0) * 0.6,
        y: clamp(
          mate.y + (mate.vy || 0) * 0.6,
          -8,
          8
        )
      };

      let clearance = 10;

      for (const f of foes) {
        clearance = Math.min(
          clearance,
          segmentDistance(f, ball, target)
        );
      }

      if (clearance > 2.0) {
        return {
          move: kickMove(target),
          kick: 1
        };
      }
    }

    // Otherwise find an open forward lane.
    let lane = 0;
    let laneScore = -Infinity;

    for (const y of [-7, -4, 0, 4, 7]) {
      const target = {
        x: Math.min(14, ball.x + 12),
        y
      };

      let clearance = 10;

      for (const f of foes) {
        clearance = Math.min(
          clearance,
          segmentDistance(f, ball, target)
        );
      }

      const score = clearance - Math.abs(y - ball.y) * 0.12;

      if (score > laneScore) {
        laneScore = score;
        lane = y;
      }
    }

    return {
      move: kickMove({
        x: Math.min(14, ball.x + 12),
        y: lane
      }),
      kick: 2
    };
  }

  // Detect a restart: player and ball stationary,
  // separated by approximately 0.75 metres.
  const restart =
    bs < 0.12 &&
    sp(me) < 0.12 &&
    dm > 0.64 &&
    dm < 0.86;

  if (restart && chasing) {
    if (tick - memory.lastKick >= 5) {
      const target = {
        x: Math.min(14, ball.x + 9),
        y: clamp(
          ball.y > 0 ? ball.y - 5 : ball.y + 5,
          -8,
          8
        )
      };

      memory.lastKick = tick;

      return {
        move: kickMove(target),
        kick: 2
      };
    }

    return { move: 0, kick: 0 };
  }

  // Handle possession.
  if (controlled && !enemyAdvantage) {
    if (tick - memory.lastKick >= 5) {
      // Shoot or clear when pressure is imminent,
      // or when a useful shooting opportunity exists.
      if (
        underPressure ||
        ball.x > 4 ||
        ball.x < -11 ||
        memory.possession >= 30
      ) {
        const result = attack();

        memory.lastKick = tick;
        return result;
      }
    }

    // Keep possession and advance rather than
    // kicking aimlessly from deep positions.
    let yOffset = 0;

    if (underPressure && foes.length) {
      const f = foes[0];
      yOffset = ball.y >= f.y ? 2.8 : -2.8;
    }

    const target = {
      x: Math.min(13.5, ball.x + 7),
      y: clamp(ball.y + yOffset, -7, 7)
    };

    const move = chooseMove(
      target.x - me.x,
      target.y - me.y
    );

    // Escape pressure using a quick move if available.
    if (
      me.wait <= 0 &&
      underPressure &&
      tick - memory.lastBurst >= 48
    ) {
      memory.lastBurst = tick;
      return { move, kick: 3 };
    }

    return { move, kick: 0 };
  }

  // If the opponent is closer to the ball, avoid
  // repeatedly wasting kicks into the opponent.
  if (enemyAdvantage && controlled) {
    const target = {
      x: ball.x + 2,
      y: clamp(ball.y + (me.y >= ball.y ? 2 : -2), -8, 8)
    };

    const move = chooseMove(
      target.x - me.x,
      target.y - me.y
    );

    if (me.wait <= 0 && tick - memory.lastBurst >= 48) {
      memory.lastBurst = tick;
      return { move, kick: 3 };
    }

    return { move, kick: 0 };
  }

  // Main attacker: intercept the ball.
  if (chasing) {
    let target = intercept;

    // Avoid overshooting a slowly moving or stationary ball.
    if (bs < 0.5) {
      target = ball;
    }

    const move = chooseMove(
      target.x - me.x,
      target.y - me.y
    );

    // Save quick moves for useful interceptions.
    if (
      me.wait <= 0 &&
      dm > 3 &&
      dm < 13 &&
      tick - memory.lastBurst >= 48 &&
      sp(me) < 4.8
    ) {
      memory.lastBurst = tick;
      return { move, kick: 3 };
    }

    return { move, kick: 0 };
  }

  // Support player: defend when the ball is in our half;
  // provide width and attacking support farther forward.
  let support;

  if (ball.x < -3) {
    // Stay between the opponent and our own goal.
    support = {
      x: clamp(ball.x - 3.0, -12.5, 2),
      y: clamp(
        ball.y * 0.35 +
        (mate.y >= 0 ? -2.5 : 2.5),
        -7.5,
        7.5
      )
    };
  } else {
    // Move into a forward supporting position.
    const side = me.y >= mate.y ? 1 : -1;

    support = {
      x: clamp(ball.x + 4, -5, 12),
      y: clamp(ball.y + side * 4, -8, 8)
    };
  }

  // Keep the supporting player from being dragged
  // too close to the active attacker.
  let ax = 0;
  let ay = 0;

  for (const f of foes) {
    const dx = me.x - f.x;
    const dy = me.y - f.y;
    const d = hypot(dx, dy);

    if (d < 2.4 && d > 0.01) {
      const strength = (2.4 - d) / 2.4;

      ax += dx / d * strength * 1.5;
      ay += dy / d * strength * 1.5;
    }
  }

  support.x = clamp(support.x + ax, -14, 14);
  support.y = clamp(support.y + ay, -9, 9);

  const move = chooseMove(
    support.x - me.x,
    support.y - me.y
  );

  // No unnecessary bursts for the supporting player.
  return {
    move,
    kick: 0
  };
}
