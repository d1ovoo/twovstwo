// Model used: GPT-6
// 2v2 Football AI

export default function play(s, memory) {
  const me = s.me;
  const mate = s.mate;
  const ball = s.ball;
  const foes = s.foes || [];

  const dirs = [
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

  const distance = (a, b) => hypot(a.x - b.x, a.y - b.y);

  const norm = (x, y) => {
    const d = hypot(x, y) || 1;
    return [x / d, y / d];
  };

  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];

  const velocity = p => [p.vx || 0, p.vy || 0];

  const speed = p => hypot(p.vx || 0, p.vy || 0);

  // Persistent match clock.
  memory.tick = (memory.tick || 0) + 1;
  const tick = memory.tick;

  if (memory.lastKick === undefined) memory.lastKick = -100;
  if (memory.lastBurst === undefined) memory.lastBurst = -100;

  // Choose one of the eight movement directions.
  function chooseMove(dx, dy, vx = 0, vy = 0) {
    // Account for momentum and turning inertia.
    const desired = norm(
      dx - vx * 0.48,
      dy - vy * 0.48
    );

    let best = 0;
    let bestScore = -Infinity;

    for (let i = 1; i <= 8; i++) {
      const score = dot(desired, dirs[i]);
      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    }

    return best;
  }

  // Find the closest point on a segment to an opponent.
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
      p.x - (a.x + t * dx),
      p.y - (a.y + t * dy)
    );
  }

  const dm = distance(me, ball);
  const dt = distance(mate, ball);

  const foeDistances = foes.map(f => distance(f, ball));
  const nearestFoe = Math.min(...foeDistances, 100);

  // Predict where the rolling ball will be.
  const bvx = ball.vx || 0;
  const bvy = ball.vy || 0;

  const ballSpeed = hypot(bvx, bvy);
  const predictionTime = clamp(dm / 7, 0.12, 0.8);

  const predictedBall = {
    x: clamp(
      ball.x + bvx * predictionTime * 0.78,
      -14.5,
      14.5
    ),
    y: clamp(
      ball.y + bvy * predictionTime * 0.78,
      -9.5,
      9.5
    )
  };

  // Determine roles consistently between the two teammates.
  let chasing;

  if (Math.abs(dm - dt) > 0.15) {
    chasing = dm < dt;
  } else {
    // Deterministic tie-breaker ensures complementary roles.
    chasing =
      me.x < mate.x ||
      (me.x === mate.x && me.y < mate.y);
  }

  const opponentThreat = nearestFoe < 2.5;
  const opponentHasAdvantage =
    nearestFoe < 0.9 && nearestFoe + 0.03 < dm;

  const ballControlled = dm < 0.88;

  // Aim for the goal while avoiding defenders.
  function findGoalTarget() {
    const candidates = [
      -2.55, 2.55,
      -1.9, 1.9,
      -1.0, 1.0,
      0
    ];

    let bestTarget = { x: 15, y: 0 };
    let bestScore = -Infinity;

    for (const y of candidates) {
      const target = { x: 15, y };

      let clearance = 10;

      for (const foe of foes) {
        clearance = Math.min(
          clearance,
          segmentDistance(foe, ball, target)
        );
      }

      // Prefer shooting through open channels.
      // Keep shots inside the scoring area.
      let score = clearance * 2;

      // Prefer wider angles when close to goal.
      score += Math.abs(y) * (
        ball.x > 8 ? 0.35 : 0.08
      );

      // Avoid aiming at defenders near the goal.
      for (const foe of foes) {
        const goalDistance = hypot(
          foe.x - 15,
          foe.y - y
        );

        if (goalDistance < 3) {
          score -= (3 - goalDistance) * 1.5;
        }
      }

      if (score > bestScore) {
        bestScore = score;
        bestTarget = target;
      }
    }

    return bestTarget;
  }

  // Determine the movement command that produces
  // the closest kick direction to a desired target.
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
        base[0] + 1.5 * dirs[i][0],
        base[1] + 1.5 * dirs[i][1]
      );

      const score = dot(direction, wanted);

      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    }

    return best;
  }

  // Evaluate the available attacking options.
  function chooseKick() {
    const goal = findGoalTarget();

    const goalDistance = distance(ball, goal);

    let bestTarget = goal;
    let kickPower = 2;

    // A close, clear shot is usually the best option.
    if (goalDistance < 25) {
      let clearance = 10;

      for (const foe of foes) {
        clearance = Math.min(
          clearance,
          segmentDistance(foe, ball, goal)
        );
      }

      if (
        clearance > 1.15 ||
        ball.x > 10 ||
        goalDistance < 7
      ) {
        kickPower = 2;
      } else {
        kickPower = 2;
      }
    }

    // Consider a forward pass if the teammate is
    // significantly better positioned.
    const mateAhead =
      mate.x > ball.x + 2.0 &&
      mate.x < 13.5;

    const mateDistance = distance(ball, mate);

    if (
      mateAhead &&
      mateDistance < 12 &&
      mateDistance > 2
    ) {
      let passClearance = 10;

      for (const foe of foes) {
        passClearance = Math.min(
          passClearance,
          segmentDistance(foe, ball, mate)
        );
      }

      let goalClearance = 10;

      for (const foe of foes) {
        goalClearance = Math.min(
          goalClearance,
          segmentDistance(foe, ball, goal)
        );
      }

      if (
        passClearance > 1.5 &&
        (goalClearance < 1.0 || ball.x < -1)
      ) {
        bestTarget = {
          x: mate.x + mate.vx * 0.35,
          y: clamp(
            mate.y + mate.vy * 0.35,
            -8,
            8
          )
        };

        kickPower = mateDistance < 7 ? 1 : 2;
      }
    }

    // If neither a pass nor a shot is sensible,
    // advance the ball into open attacking space.
    if (
      ball.x < -7 &&
      goalDistance > 24
    ) {
      let bestLane = 0;
      let laneScore = -Infinity;

      for (const y of [-7, -4, 0, 4, 7]) {
        let clearance = 10;

        const target = {
          x: Math.min(12, ball.x + 13),
          y
        };

        for (const foe of foes) {
          clearance = Math.min(
            clearance,
            segmentDistance(foe, ball, target)
          );
        }

        if (clearance > laneScore) {
          laneScore = clearance;
          bestLane = y;
        }
      }

      bestTarget = {
        x: Math.min(12, ball.x + 13),
        y: bestLane
      };

      kickPower = 2;
    }

    return {
      move: kickMove(bestTarget),
      kick: kickPower
    };
  }

  // Detect a stationary restart.
  const stationary =
    ballSpeed < 0.15 &&
    speed(me) < 0.15 &&
    dm > 0.62 &&
    dm < 0.88;

  const opponentsFar =
    foes.every(f => distance(f, ball) > 3.5);

  if (stationary && opponentsFar && chasing) {
    if (tick - memory.lastKick >= 5) {
      memory.lastKick = tick;

      // Never aim directly into the goal on a kick-in.
      const inwardY =
        ball.y > 0 ? ball.y - 5 : ball.y + 5;

      const target = {
        x: Math.min(14, ball.x + 9),
        y: clamp(inwardY, -7, 7)
      };

      return {
        move: kickMove(target),
        kick: 2
      };
    }

    return { move: 0, kick: 0 };
  }

  // If we can kick, prioritize releasing the ball
  // before an opponent can steal it.
  if (
    ballControlled &&
    tick - memory.lastKick >= 5 &&
    (
      !opponentHasAdvantage ||
      opponentThreat ||
      ball.x > 7 ||
      ball.x < -8
    )
  ) {
    const shot = chooseKick();

    memory.lastKick = tick;

    return shot;
  }

  // Defensive and attacking movement.
  let target;

  if (chasing) {
    // Main attacker: intercept the ball.
    target = predictedBall;

    // When possessing the ball, dribble forward.
    if (ballControlled && !opponentHasAdvantage) {
      let attackY = 0;

      if (opponentThreat) {
        // Find the more open side of the nearest defender.
        const foe = foes.reduce((a, b) =>
          distance(a, ball) < distance(b, ball) ? a : b
        );

        attackY =
          ball.y >= foe.y ? 2.8 : -2.8;
      } else {
        attackY = clamp(
          -ball.y * 0.25,
          -2,
          2
        );
      }

      target = {
        x: Math.min(14, ball.x + 8),
        y: clamp(
          ball.y + attackY,
          -7,
          7
        )
      };
    }
  } else {
    // Support player: stay ahead and wide.
    // Avoid crowding the main attacker.
    const side = me.y >= mate.y ? 1 : -1;

    let supportX;

    if (ball.x < -5) {
      supportX = ball.x + 5;
    } else if (ball.x > 10) {
      supportX = ball.x - 2;
    } else {
      supportX = ball.x + 3.5;
    }

    supportX = clamp(supportX, -12, 12);

    let supportY = ball.y + side * 3.5;

    // Stay inside the pitch.
    supportY = clamp(supportY, -8, 8);

    // Keep away from opponents.
    let avoidX = 0;
    let avoidY = 0;

    for (const foe of foes) {
      const dx = me.x - foe.x;
      const dy = me.y - foe.y;
      const d = hypot(dx, dy);

      if (d < 3.2 && d > 0.01) {
        const strength = (3.2 - d) / 3.2;

        avoidX += dx / d * strength * 2;
        avoidY += dy / d * strength * 2;
      }
    }

    target = {
      x: clamp(supportX + avoidX, -14, 14),
      y: clamp(supportY + avoidY, -8.5, 8.5)
    };
  }

  // General opponent avoidance for the active player.
  if (!ballControlled) {
    let avoidX = 0;
    let avoidY = 0;

    for (const foe of foes) {
      const dx = me.x - foe.x;
      const dy = me.y - foe.y;
      const d = hypot(dx, dy);

      if (d < 1.6 && d > 0.01) {
        const strength = (1.6 - d) / 1.6;

        avoidX += dx / d * strength * 1.3;
        avoidY += dy / d * strength * 1.3;
      }
    }

    if (chasing) {
      target = {
        x: clamp(target.x + avoidX, -14, 14),
        y: clamp(target.y + avoidY, -9, 9)
      };
    }
  }

  const move = chooseMove(
    target.x - me.x,
    target.y - me.y,
    me.vx || 0,
    me.vy || 0
  );

  // Tactical quick movement.
  // Reserve it for meaningful acceleration opportunities.
  const canBurst =
    tick - memory.lastBurst >= 50;

  const distanceToTarget = distance(me, target);

  const shouldBurst =
    canBurst &&
    (
      (
        chasing &&
        dm > 2.2 &&
        dm < 11 &&
        distanceToTarget > 2.5 &&
        speed(me) < 4.5
      ) ||
      (
        chasing &&
        ballControlled &&
        opponentThreat &&
        distanceToTarget > 3
      )
    );

  if (shouldBurst) {
    memory.lastBurst = tick;

    return {
      move,
      kick: 3
    };
  }

  return {
    move,
    kick: 0
  };
}
