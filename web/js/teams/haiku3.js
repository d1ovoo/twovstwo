const S = Math.SQRT1_2;
const DIRS = [
  [0, 0],       // 0 stand still
  [1, 0],       // 1 right
  [S, S],       // 2 right and up
  [0, 1],       // 3 up
  [-S, S],      // 4 left and up
  [-1, 0],      // 5 left
  [-S, -S],     // 6 left and down
  [0, -1],      // 7 down
  [S, -S],      // 8 right and down
];
const EPS = 1e-9;
const GOAL_X = 15;

function unit(x, y) {
  const l = Math.hypot(x, y);
  return l < EPS ? [0, 0] : [x / l, y / l];
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

// Best of the 8 moves for walking in the direction (dx, dy).
function steer(dx, dy) {
  const [ux, uy] = unit(dx, dy);
  if (ux === 0 && uy === 0) return 0;
  let best = 1;
  let bestDot = -2;
  for (let i = 1; i < DIRS.length; i++) {
    const dot = DIRS[i][0] * ux + DIRS[i][1] * uy;
    if (dot > bestDot) {
      bestDot = dot;
      best = i;
    }
  }
  return best;
}

function goTo(me, p, stop) {
  return dist(me, p) < stop ? 0 : steer(p.x - me.x, p.y - me.y);
}

// Pick the move whose kick direction (u + 1.5 * move) best matches the wanted direction.
function aimMove(me, ball, target) {
  let [ux, uy] = unit(ball.x - me.x, ball.y - me.y);
  const [gx, gy] = unit(target.x - ball.x, target.y - ball.y);
  if (ux === 0 && uy === 0) {
    ux = gx;
    uy = gy;
  }
  let best = 0;
  let bestScore = -Infinity;
  for (let m = 0; m < DIRS.length; m++) {
    const vx = ux + 1.5 * DIRS[m][0];
    const vy = uy + 1.5 * DIRS[m][1];
    if (vx * ux + vy * uy < 0) continue; // never backwards
    const [nx, ny] = unit(vx, vy);
    const score = nx * gx + ny * gy;
    if (score > bestScore) {
      bestScore = score;
      best = m;
    }
  }
  return best;
}

// Point just behind the ball, on the side away from the goal, to shoot from.
function behindPoint(ball, G) {
  const [dx, dy] = unit(G.x - ball.x, G.y - ball.y);
  return { x: ball.x - 0.6 * dx, y: ball.y - 0.6 * dy };
}

// Aim at the far post when the ball is high or low, centre otherwise.
function aimY(ball) {
  if (ball.y > 1) return -2;
  if (ball.y < -1) return 2;
  return 0;
}

export default function play(s, memory) {
  memory.tick = (memory.tick || 0) + 1;
  if (memory.lastKick === undefined) memory.lastKick = -100;

  const me = s.me;
  const mate = s.mate;
  const ball = s.ball;
  const foes = s.foes || [];

  const G = { x: GOAL_X, y: aimY(ball) };
  const kickReady = memory.tick - memory.lastKick >= 5; // 0.5 s at 10 ticks/s
  const dMe = dist(me, ball);
  const dMate = dist(mate, ball);

  // Same rule for both teammates, so exactly one of them chases the ball.
  const meChases =
    dMe < dMate - EPS ||
    (Math.abs(dMe - dMate) <= EPS && (me.x < mate.x || (me.x === mate.x && me.y < mate.y)));

  const meSpeed = Math.hypot(me.vx, me.vy);
  const ballSpeed = Math.hypot(ball.vx, ball.vy);
  const nearFoe = (p) => foes.reduce((m, f) => Math.min(m, dist(f, p)), Infinity);

  // 1) Restart: we stand about 0.75 m from a still ball. Kick it to a mate or forward.
  if (dMe > 0.5 && dMe <= 0.9 && meSpeed < 0.2 && ballSpeed < 0.2) {
    const mateLead = { x: mate.x + 0.5 * mate.vx, y: mate.y + 0.5 * mate.vy };
    const forward = { x: clamp(ball.x + 7, -13, 13), y: clamp(ball.y, -8, 8) };
    const target = nearFoe(mate) > 4 && mate.x > ball.x ? mateLead : forward;
    memory.lastKick = memory.tick;
    return { move: aimMove(me, ball, target), kick: 1 };
  }

  // 2) We are in contact with the ball.
  if (dMe <= 0.9) {
    if (!kickReady) {
      return { move: goTo(me, behindPoint(ball, G), 0.2), kick: 0 };
    }

    const toGoal = unit(G.x - ball.x, G.y - ball.y);
    const [ox, oy] = unit(me.x - ball.x, me.y - ball.y);
    const behind = ox * toGoal[0] + oy * toGoal[1] < -0.4;
    const shotDist = dist(ball, G);

    const mateLead = { x: mate.x + 0.4 * mate.vx, y: mate.y + 0.4 * mate.vy };
    const passOK =
      mate.x > ball.x + 2 &&
      nearFoe(mateLead) > 3 &&
      dist(mateLead, G) < shotDist - 2;

    let move = 0;
    let kick = 0;

    if (ball.x > 4 && shotDist < 12) {
      // Shoot hard.
      kick = 2;
      move = aimMove(me, ball, G);
    } else if (passOK) {
      // Pass to the more advanced, open teammate.
      kick = 1;
      move = aimMove(me, ball, mateLead);
    } else if (behind) {
      // Ball is between us and goal: push it forward.
      kick = 1;
      move = aimMove(me, ball, G);
    } else {
      // Get behind the ball first.
      kick = 0;
      move = goTo(me, behindPoint(ball, G), 0.2);
    }

    if (kick === 1 || kick === 2) memory.lastKick = memory.tick;
    return { move, kick };
  }

  // 3) Ball is loose and we are the chaser.
  if (meChases) {
    const lead = { x: ball.x + 0.3 * ball.vx, y: ball.y + 0.3 * ball.vy };
    if (me.wait <= 0 && dMe > 3 && dMe < 9 && nearFoe(ball) > dMe + 1) {
      // Quick sprint to the ball while we are first to it.
      memory.lastKick = memory.tick; // a quick move blocks kicks for 0.5 s
      return { move: steer(lead.x - me.x, lead.y - me.y), kick: 3 };
    }
    return { move: goTo(me, lead, 0.3), kick: 0 };
  }

  // 4) Teammate chases: support ahead of the ball, on our current side.
  const side = me.y >= ball.y ? 1 : -1;
  const support = {
    x: clamp(ball.x + 4, -12, 10),
    y: clamp(ball.y + side * 3.5, -7, 7),
  };
  return { move: goTo(me, support, 0.5), kick: 0 };
}
