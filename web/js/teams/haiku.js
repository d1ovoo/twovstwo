export default function play(s, memory) {
  const m = memory || {};
  m.t = (m.t || 0) + 0.1;

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const dist = (ax, ay, bx, by) => Math.hypot(bx - ax, by - ay);
  const DIR_MOVE = [1, 2, 3, 4, 5, 6, 7, 8];

  // Map a vector to one of the 8 move codes (0 = stand still).
  function dirMove(dx, dy) {
    if (Math.hypot(dx, dy) < 0.15) return 0;
    let k = Math.round(Math.atan2(dy, dx) / (Math.PI / 4));
    k = ((k % 8) + 8) % 8;
    return DIR_MOVE[k];
  }

  // Record kick times so we respect the 0.5 s kick cooldown.
  function act(move, kick) {
    if (kick) m.lastKick = m.t;
    return { move: move, kick: kick };
  }

  const me = s.me;
  const mate = s.mate;
  const ball = s.ball;
  const foes = Array.isArray(s.foes) ? s.foes : [];
  const wait = me.wait || 0;

  // Nearest opponent to me, and nearest opponent to my teammate.
  let nfd = Infinity;
  for (const f of foes) {
    const d = dist(me.x, me.y, f.x, f.y);
    if (d < nfd) nfd = d;
  }
  let mateFoeD = Infinity;
  for (const f of foes) {
    mateFoeD = Math.min(mateFoeD, dist(mate.x, mate.y, f.x, f.y));
  }

  const ballD = dist(me.x, me.y, ball.x, ball.y);
  const mateBallD = dist(mate.x, mate.y, ball.x, ball.y);
  const canKick = m.lastKick === undefined || m.t - m.lastKick >= 0.55;
  const ballSpeed = Math.hypot(ball.vx, ball.vy);
  const meSpeed = Math.hypot(me.vx, me.vy);

  // Exactly one of the two teammates is the chaser; both compute this the same way.
  const isChaser = ballD < mateBallD || (ballD === mateBallD && me.x < mate.x);

  // Restart: ball and I both still, ball close to me. Pass to my teammate, soft.
  if (ballD < 1.0 && ballSpeed < 0.3 && meSpeed < 0.3 && canKick) {
    return act(dirMove(mate.x - me.x, mate.y - me.y), 1);
  }

  // Ball in kicking range: shoot, pass, or dribble toward goal.
  if (ballD <= 0.85) {
    const goalDx = 15 - me.x;
    const pressed = nfd < 2.2;
    const mateForward = mate.x > me.x + 1.5 && mateFoeD > 2.5;

    if (canKick && goalDx < 11) {
      return act(dirMove(15 - me.x, 0 - me.y), 2);
    }
    if (canKick && pressed && mateForward) {
      return act(dirMove(mate.x - me.x, mate.y - me.y), 1);
    }
    return act(dirMove(15 - me.x, 0 - me.y), 0);
  }

  if (isChaser) {
    // Quick burst toward a loose ball that is a few metres away.
    if (wait <= 0.05 && ballD > 1.2 && ballD < 3.5) {
      return act(dirMove(ball.x - me.x, ball.y - me.y), 3);
    }
    // Chase the ball, leading it slightly.
    const px = ball.x + ball.vx * 0.3;
    const py = ball.y + ball.vy * 0.3;
    return act(dirMove(px - me.x, py - me.y), 0);
  }

  // Supporter: stay ahead of the ball for a pass, on the opposite side of the chaser.
  const tx = clamp(ball.x + 4, -12, 12);
  const ty = clamp(ball.y + (me.y >= mate.y ? 3 : -3), -7, 7);
  return act(dirMove(tx - me.x, ty - me.y), 0);
}
