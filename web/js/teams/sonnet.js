export default function play(s, memory) {
  const { me, mate, foes, ball } = s;
  const R = Math.SQRT1_2;
  const DIRS = [[0,0],[1,0],[R,R],[0,1],[-R,R],[-1,0],[-R,-R],[0,-1],[R,-R]];
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

  const ballAt = (t, b = ball) => {
    const k = (1 - Math.exp(-0.6 * t)) / 0.6;
    return { x: b.x + b.vx * k, y: b.y + b.vy * k };
  };
  // positive gap means the player cannot reach point q within time t
  const gap = (p, q, t) => {
    const k = (1 - Math.exp(-3 * t)) / 3;
    let r = 0.8 + 6 * (t - k);
    if (p.wait < t) r += 0.5 * Math.min(1, (t - p.wait) * 3);
    return Math.hypot(q.x - p.x - p.vx * k, q.y - p.y - p.vy * k) - r;
  };
  const intercept = (p) => {
    for (let t = 0; t <= 5; t += 0.1) {
      const q = ballAt(t);
      q.x = clamp(q.x, -14.8, 14.8);
      q.y = clamp(q.y, -9.8, 9.8);
      if (gap(p, q, t) <= 0) return { t, q };
    }
    const q = ballAt(5);
    q.x = clamp(q.x, -14.8, 14.8);
    q.y = clamp(q.y, -9.8, 9.8);
    return { t: 5 + dist(p, q) / 6, q };
  };

  // movement toward a point, correcting for current velocity
  const steer = (target, arrive) => {
    const dx = target.x - me.x, dy = target.y - me.y;
    const d = Math.hypot(dx, dy);
    if (d < 0.25 && arrive) return 0;
    const sp = arrive ? Math.min(6, d * 3) : 6;
    const wx = d > 0 ? dx / d * sp : 0, wy = d > 0 ? dy / d * sp : 0;
    const ax = wx + (wx - me.vx) * 0.9, ay = wy + (wy - me.vy) * 0.9;
    let best = 0, bv = Infinity;
    for (let m = 0; m < 9; m++) {
      const e = Math.hypot(DIRS[m][0] * 6 - ax, DIRS[m][1] * 6 - ay);
      if (e < bv) { bv = e; best = m; }
    }
    return best;
  };
  const dirTo = (target) => {
    let best = 1, bv = -Infinity;
    const dx = target.x - me.x, dy = target.y - me.y;
    for (let m = 1; m < 9; m++) {
      const v = DIRS[m][0] * dx + DIRS[m][1] * dy;
      if (v > bv) { bv = v; best = m; }
    }
    return best;
  };

  const dMe = dist(me, ball);
  const dMate = dist(mate, ball);
  const foeBall = Math.min(dist(foes[0], ball), dist(foes[1], ball));
  const still = Math.hypot(ball.vx, ball.vy) < 0.05;
  const stopped = (p) => Math.hypot(p.vx, p.vy) < 0.05;
  const atRestartSpot = (p) => stopped(p) && Math.abs(dist(p, ball) - 0.75) < 0.04;
  const kickoff = still && Math.abs(ball.x) < 0.1 && Math.abs(ball.y) < 0.1;
  const onEdge = Math.abs(ball.y) > 8.8 || Math.abs(ball.x) > 12;
  const myRestart = still && !kickoff && atRestartSpot(me) && foeBall > 4.5 && (onEdge || (memory.restart || 0) > 0);
  const mateRestart = still && !kickoff && atRestartSpot(mate) && foeBall > 4.5 && onEdge;

  const value = (p) => {
    let v = p.x;
    if (p.x > 5) v += Math.max(0, 7 - Math.hypot(15 - p.x, p.y)) * 1.2;
    if (p.x < -5) v -= Math.max(0, 9 - Math.hypot(p.x + 15, p.y)) * 2;
    return v;
  };

  const evaluateKick = (m, speed, restart) => {
    let ux = ball.x - me.x, uy = ball.y - me.y;
    const ul = Math.hypot(ux, uy) || 1;
    ux /= ul; uy /= ul;
    let dx = ux + 1.5 * DIRS[m][0], dy = uy + 1.5 * DIRS[m][1];
    const back = dx * ux + dy * uy;
    if (back < 0) { dx -= back * ux; dy -= back * uy; }
    let l = Math.hypot(dx, dy);
    if (l < 1e-6) { dx = ux; dy = uy; l = 1; }
    const b = { x: ball.x, y: ball.y, vx: dx / l * speed + 0.3 * me.vx, vy: dy / l * speed + 0.3 * me.vy };
    let prev = b, closest = 3;
    for (let t = 0.08; t <= 3.2; t += 0.08) {
      const q = ballAt(t, b);
      if (Math.abs(q.x) > 15 || Math.abs(q.y) > 10) {
        if (Math.abs(q.x) > 15) {
          const edge = q.x > 0 ? 15 : -15;
          const f = (edge - prev.x) / (q.x - prev.x || 1);
          const y = prev.y + (q.y - prev.y) * f;
          if (Math.abs(y) < 2.85) {
            if (edge < 0) return { score: -2000, goal: false };
            if (!(restart && Math.abs(ball.y) > 9.5))
              return { score: 1000 - 30 * t + 20 * Math.min(closest, 2), goal: true };
            return { score: -15, goal: false };
          }
          return { score: edge > 0 ? -4 : -35, goal: false };
        }
        return { score: value(q) - 11, goal: false };
      }
      let foeGap = Infinity;
      for (const f of foes) foeGap = Math.min(foeGap, gap(f, q, t));
      closest = Math.min(closest, foeGap);
      if (foeGap <= 0) {
        let sc = value(q) - 15;
        // a blocked shot near their goal still has some chance
        if (q.x > 11 && Math.abs(q.y) < 3) sc += 6;
        return { score: sc, goal: false };
      }
      if (gap(mate, q, t) <= 0)
        return { score: value(q) + 7 + Math.min(foeGap, 2) * 2, goal: false };
      if (!restart && t > 0.5 && gap(me, q, t - 0.15) <= 0)
        return { score: value(q) + 3 + Math.min(foeGap, 2) * 2, goal: false };
      prev = q;
    }
    return { score: value(prev), goal: false };
  };

  const bestKick = (restart, power) => {
    let best = null;
    for (let m = 0; m < 9; m++) {
      for (let k = 1; k <= 2; k++) {
        const r = evaluateKick(m, power || (k === 1 ? 13 : 18), restart);
        if (!best || r.score > best.score) best = { move: m, kick: k, score: r.score, goal: r.goal };
      }
    }
    return best;
  };

  if (myRestart) {
    memory.restart = (memory.restart || 0) + 1;
    const best = bestKick(true);
    if (memory.restart > 28 || best.goal || (memory.restart > 6 && best.score > value(ball) + 6)) {
      return { move: best.move, kick: best.kick };
    }
    return { move: 0, kick: 0 };
  }
  memory.restart = 0;

  const dribble = () => {
    const gx = 15 - me.x, gy = clamp(me.y, -2, 2) - me.y;
    const gl = Math.hypot(gx, gy) || 1;
    let best = 1, bv = -Infinity;
    for (let m = 1; m < 9; m++) {
      const p = { x: me.x + DIRS[m][0] * 1.6, y: me.y + DIRS[m][1] * 1.6 };
      let v = (DIRS[m][0] * gx + DIRS[m][1] * gy) / gl * 4;
      for (const f of foes) {
        const fp = { x: f.x + f.vx * 0.25, y: f.y + f.vy * 0.25 };
        v -= Math.max(0, 3.5 - dist(p, fp)) * 2;
      }
      v -= Math.max(0, Math.abs(p.y) - 8.5) * 5;
      if (Math.abs(p.y) > 2.5) v -= Math.max(0, p.x - 13) * 5;
      if (v > bv) { bv = v; best = m; }
    }
    return best;
  };

  // on the ball
  if (dMe <= 0.9 && !mateRestart) {
    const poke = foeBall <= 0.9 && foeBall < dMe;
    const best = bestKick(false, poke ? 3 : 0);
    if (best.goal) return { move: best.move, kick: best.kick };
    const pressure = Math.max(0, 3 - foeBall);
    const keep = value(ball) + 8 - pressure * 7;
    if (best.score > keep) return { move: best.move, kick: best.kick };
    const m = dribble();
    if (foeBall < 1.7 && me.wait <= 0 && !poke) return { move: m, kick: 3 };
    return { move: m, kick: 0 };
  }

  // roles, computed the same way by both players
  const mine = intercept(me), theirs = intercept(mate);
  const foeT = Math.min(intercept(foes[0]).t, intercept(foes[1]).t);
  const cost = (p, i) => i.t + (p.x > i.q.x + 0.5 ? 0.35 : 0) + (dist(p, ball) < 1 ? -0.3 : 0);
  const cMe = cost(me, mine), cMate = cost(mate, theirs);
  let chaser = Math.abs(cMe - cMate) > 0.02 ? cMe < cMate
    : (me.y !== mate.y ? me.y < mate.y : me.x < mate.x);
  if (mateRestart) chaser = false;

  if (chaser) {
    const q = mine.q;
    const target = { x: q.x, y: q.y };
    const d = dist(me, q);
    // get behind the ball, on the side of our own goal
    const gx = 15 - q.x, gy = -q.y;
    const gl = Math.hypot(gx, gy) || 1;
    const room = foeT - mine.t;
    const off = Math.min(0.65, d * 0.3) * (room > 0.2 ? 1 : 0.5);
    target.x -= gx / gl * off;
    target.y -= gy / gl * off;
    if (me.x > q.x + 0.3 && d > 1 && d < 5 && room > 0.4) {
      target.y += me.y >= q.y ? 1 : -1;
      target.x -= 0.6;
    }
    target.x = clamp(target.x, -14.7, 14.7);
    target.y = clamp(target.y, -9.7, 9.7);
    const move = steer(target, false);
    if (me.wait <= 0) {
      const race = dMe > 1.5 && dMe < 9 && Math.abs(mine.t - foeT) < 0.35;
      if (kickoff && dMe > 2) return { move: dirTo(ball), kick: 3 };
      if (race && dMe < 4) return { move: dirTo(q), kick: 3 };
      if (me.x > ball.x + 3 && ball.x < -3 && foeT < mine.t) return { move: dirTo(q), kick: 3 };
    }
    return { move, kick: 0 };
  }

  // off the ball
  const next = theirs.q;
  const attacking = mateRestart || theirs.t < foeT - 0.1 || (dMate < 1.2 && dMate < foeBall);
  let target;
  if (attacking) {
    let bv = -Infinity;
    const from = mateRestart ? ball : next;
    for (let x = -11; x <= 13; x += 2) {
      for (let y = -8; y <= 8; y += 2) {
        const p = { x, y };
        const d = dist(p, from);
        if (d < 4 || d > 14) continue;
        let open = 4, lane = 3;
        const lx = x - from.x, ly = y - from.y;
        for (const f of foes) {
          open = Math.min(open, dist(p, f));
          const h = clamp(((f.x - from.x) * lx + (f.y - from.y) * ly) / (d * d), 0, 1);
          lane = Math.min(lane, Math.hypot(from.x + lx * h - f.x, from.y + ly * h - f.y));
        }
        let v = value(p) * 0.8 + open * 1.5 + lane * 2.5 - dist(p, me) * 0.35;
        v -= Math.max(0, x - from.x - 8) * 1.5;
        // stay back enough to cover a turnover
        if (from.x < -3) v -= Math.abs(y - from.y) < 5 ? 3 : 0;
        if (memory.spot) v -= dist(p, memory.spot) * 0.3;
        if (v > bv) { bv = v; target = p; }
      }
    }
    memory.spot = target;
  }
  if (!target) {
    const threat = ballAt(0.35);
    threat.x = clamp(threat.x, -15, 15);
    const vx = threat.x + 15, vy = threat.y;
    const d = Math.hypot(vx, vy) || 1;
    const out = clamp(d * 0.45, 1.2, 10);
    target = { x: -15 + vx / d * out, y: vy / d * out };
    target.x = clamp(target.x, -14.3, 14);
    // block a ball that is heading into our goal
    if (ball.vx < -3) {
      for (let t = 0.1; t < 2.5; t += 0.1) {
        const q = ballAt(t);
        if (q.x < -14.8) break;
        if (gap(me, q, t) <= 0 && Math.abs(q.y) < 6 && q.x < -7) { target = q; break; }
      }
    }
    if (me.wait <= 0 && me.x > ball.x + 2 && dist(me, target) > 4) {
      return { move: dirTo(target), kick: 3 };
    }
  }
  return { move: steer(target, true), kick: 0 };
}
