export default function play(s, memory) {
  const me = s.me, mate = s.mate, foes = s.foes, ball = s.ball;
  const R = Math.SQRT1_2;
  const DIRS = [[0, 0], [1, 0], [R, R], [0, 1], [-R, R], [-1, 0], [-R, -R], [0, -1], [R, -R]];
  const hyp = (x, y) => Math.sqrt(x * x + y * y);
  const dist = (a, b) => hyp(a.x - b.x, a.y - b.y);
  const clamp = (v, a, b) => v < a ? a : (v > b ? b : v);
  const dirTo = (dx, dy) => {
    if (hyp(dx, dy) < 1e-6) return 0;
    let i = Math.round(Math.atan2(dy, dx) / (Math.PI / 4));
    return ((i % 8) + 8) % 8 + 1;
  };

  // value of having the ball at a point (ours), and danger if they have it there
  const V = (x, y) => {
    const dg = hyp(15 - x, y * 1.2);
    let v = x / 25 + Math.max(0, 1 - dg / 15) * 1.2;
    if (Math.abs(y) > 8.5) v -= 0.15;
    return v;
  };
  const threat = (x, y) => V(-x, y);

  // > 0 means player p cannot get to (x,y) within t seconds
  const gap = (p, x, y, t, radius) => {
    const k = (1 - Math.exp(-3 * t)) / 3;
    return hyp(x - p.x - p.vx * k, y - p.y - p.vy * k) - 6 * (t - k) - radius;
  };

  memory.tick = (memory.tick || 0) + 1;

  const dMe = dist(me, ball), dMate = dist(mate, ball);
  const dF0 = dist(foes[0], ball), dF1 = dist(foes[1], ball);
  const ballSpeed = hyp(ball.vx, ball.vy);

  // who touched last
  const minOurs = Math.min(dMe, dMate), minTheirs = Math.min(dF0, dF1);
  if (Math.min(minOurs, minTheirs) < 0.95) memory.lastTouch = minOurs <= minTheirs ? 'us' : 'them';

  // restart detection
  const isTaker = (p, others) => {
    const d = dist(p, ball);
    return ballSpeed < 0.05 && hyp(p.vx, p.vy) < 0.05 && d > 0.7 && d < 0.8 &&
      others.every(o => dist(o, ball) > 4.8);
  };
  const myRestart = isTaker(me, foes);
  const mateRestart = !myRestart && isTaker(mate, foes);

  if (memory.meBanned && (dMate < 0.95 || minTheirs < 0.95 || (ballSpeed < 0.01 && dMe > 3))) memory.meBanned = false;
  if (memory.mateBanned && (dMe < 0.95 || minTheirs < 0.95 || (ballSpeed < 0.01 && dMate > 3))) memory.mateBanned = false;
  if (mateRestart) { memory.mateBanned = true; memory.meBanned = false; }

  // ---------- kick simulation ----------
  const simulate = (vx, vy, opts) => {
    let oppT = null, oppX = 0, oppY = 0, myT = null, myX = 0, myY = 0;
    let slack = 9, end = null, x = ball.x, y = ball.y, t = 0;
    for (let i = 1; i <= 60; i++) {
      t = i * 0.05;
      const f = (1 - Math.exp(-0.6 * t)) / 0.6;
      x = ball.x + vx * f;
      y = ball.y + vy * f;
      if (x > 15) { end = Math.abs(y) < 2.8 ? 'goal' : 'out'; break; }
      if (x < -15) { end = Math.abs(y) < 3.3 ? 'own' : 'out'; break; }
      if (Math.abs(y) > 10) { end = 'out'; break; }
      const tr = Math.max(0, t - 0.1);
      for (const o of foes) {
        const g = gap(o, x, y, tr, 0.9);
        if (g < slack) slack = g;
        if (g <= 0 && oppT === null) { oppT = t; oppX = x; oppY = y; }
      }
      if (myT === null) {
        if (!memory.mateBanned && gap(mate, x, y, tr, 0.75) <= 0) { myT = t; myX = x; myY = y; }
        else if (!opts.noSelf && t >= 0.55 && gap(me, x, y, t, 0.6) <= 0) { myT = t + 0.15; myX = x; myY = y; }
      }
      if (oppT !== null && (t > oppT + 0.4 || myT !== null)) break;
    }
    return { oppT, oppX, oppY, myT, myX, myY, slack, end, x, y, t };
  };

  const scoreKick = (r, opts) => {
    if (r.end === 'goal' && !opts.noGoal) {
      if (r.oppT === null) return 100 - r.t * 5 + Math.min(r.slack, 2) * 5;
      if (r.slack > -0.55) return 2.6 + r.slack * 2;
    }
    if (r.end === 'own') return r.oppT === null ? -100 : -40;
    const a = r.myT, b = r.oppT;
    if (a !== null && (b === null || a < b - 0.12)) {
      const margin = b === null ? 0.6 : Math.min(0.6, b - a);
      return 0.95 + V(r.myX, r.myY) + margin * 0.6;
    }
    if (a !== null && b !== null && a < b + 0.12) {
      return 0.25 + 0.6 * (V(r.myX, r.myY) - threat(r.myX, r.myY));
    }
    if (b !== null) return -0.5 - 1.4 * threat(r.oppX, r.oppY);
    const ex = clamp(r.x, -15, 15), ey = clamp(r.y, -10, 10);
    if (r.end === 'out' || r.end === 'goal') return -0.15 - threat(ex, ey);
    return 0.4 + 0.5 * (V(ex, ey) - threat(ex, ey));
  };

  const bestKick = (opts) => {
    let ux = ball.x - me.x, uy = ball.y - me.y;
    const l = hyp(ux, uy) || 1;
    ux /= l; uy /= l;
    let best = null;
    for (let m = 0; m <= 8; m++) {
      const dot = DIRS[m][0] * ux + DIRS[m][1] * uy;
      if (dot < -0.2) continue;
      let dx = ux + 1.5 * DIRS[m][0], dy = uy + 1.5 * DIRS[m][1];
      const n = hyp(dx, dy) || 1;
      dx /= n; dy /= n;
      for (let k = 1; k <= 2; k++) {
        const sp = k === 1 ? 13 : 18;
        const r = simulate(dx * sp + 0.3 * me.vx, dy * sp + 0.3 * me.vy, opts);
        const score = scoreKick(r, opts);
        if (!best || score > best.score) best = { move: m, kick: k, score };
      }
    }
    return best;
  };

  // ---------- my restart ----------
  if (myRestart) {
    memory.restartTicks = (memory.restartTicks || 0) + 1;
    const kickIn = Math.abs(ball.y) > 9 && Math.abs(ball.x) < 14.3;
    const best = bestKick({ noSelf: true, noGoal: kickIn });
    const n = memory.restartTicks;
    if (best && (best.score > 50 || (n > 6 && best.score > 1.2) || (n > 18 && best.score > 0.4) || n > 30)) {
      memory.meBanned = true;
      memory.mateBanned = false;
      memory.restartTicks = 0;
      return { move: best.move, kick: best.kick };
    }
    return { move: 0, kick: 0 };
  }
  memory.restartTicks = 0;

  // ---------- ball in reach ----------
  const inReach = dMe <= 0.9 && !memory.meBanned;
  const oppNearer = foes.some(o => { const d = dist(o, ball); return d <= 0.9 && d < dMe; });
  const mateOwns = dMate <= 0.9 && dMate < dMe && !memory.mateBanned;

  if (inReach && oppNearer) {
    let ux = ball.x - me.x, uy = ball.y - me.y;
    const l = hyp(ux, uy) || 1;
    ux /= l; uy /= l;
    let best = null;
    for (let m = 0; m <= 8; m++) {
      if (DIRS[m][0] * ux + DIRS[m][1] * uy < -0.2) continue;
      let dx = ux + 1.5 * DIRS[m][0], dy = uy + 1.5 * DIRS[m][1];
      const n = hyp(dx, dy) || 1;
      const px = ball.x + (dx / n * 3 + 0.3 * me.vx) * 0.5;
      const py = ball.y + (dy / n * 3 + 0.3 * me.vy) * 0.5;
      const df = Math.min(hyp(px - foes[0].x, py - foes[0].y), hyp(px - foes[1].x, py - foes[1].y));
      const dm = Math.min(hyp(px - me.x, py - me.y), hyp(px - mate.x, py - mate.y));
      const score = Math.min(df, 3) - 0.7 * dm + 0.4 * (V(px, py) - threat(px, py));
      if (!best || score > best.score) best = { move: m, score };
    }
    return { move: best.move, kick: 1 };
  }

  if (inReach && !mateOwns) {
    // choose dribble direction
    const T = 0.7, k = (1 - Math.exp(-3 * T)) / 3;
    let drib = null;
    for (let m = 0; m <= 8; m++) {
      const nx = me.x + me.vx * k + DIRS[m][0] * 4.2 * (T - k);
      const ny = me.y + me.vy * k + DIRS[m][1] * 4.2 * (T - k);
      const bx = nx + DIRS[m][0] * 0.6, by = ny + DIRS[m][1] * 0.6;
      let score = V(bx, by);
      for (const o of foes) {
        const fx = o.x + o.vx * 0.4, fy = o.y + o.vy * 0.4;
        score -= Math.max(0, 3 - hyp(bx - fx, by - fy)) * 0.3;
        score -= Math.max(0, 1.8 - hyp(bx - o.x, by - o.y)) * 0.2;
      }
      if (Math.abs(by) > 9.3) score -= 1;
      if (bx < -14.3) score -= 1;
      if (bx > 14.5 && Math.abs(by) > 2.6) score -= 0.8;
      if (!drib || score > drib.score) drib = { move: m, score, x: bx, y: by };
    }
    let pressure = 99;
    for (const o of foes) {
      pressure = Math.min(pressure, hyp(o.x + o.vx * 0.25 - ball.x, o.y + o.vy * 0.25 - ball.y));
    }
    let keep;
    if (pressure > 3) keep = 1.35 + drib.score;
    else if (pressure > 1.8) keep = 1.0 + drib.score;
    else keep = 0.35 + 0.6 * drib.score;

    const best = bestKick({});
    if (best && (best.score > 50 || best.score > keep + 0.1)) {
      return { move: best.move, kick: best.kick };
    }
    if (me.wait <= 0 && pressure < 2.2 && pressure > 0.9 && drib.move > 0 && me.x < 10) {
      const nx = ball.x + DIRS[drib.move][0] * 1.6, ny = ball.y + DIRS[drib.move][1] * 1.6;
      const clear = foes.every(o => hyp(o.x + o.vx * 0.3 - nx, o.y + o.vy * 0.3 - ny) > 1.8);
      if (clear && Math.abs(ny) < 9 && Math.abs(nx) < 14) return { move: drib.move, kick: 3 };
    }
    return { move: drib.move, kick: 0 };
  }

  // ---------- off the ball ----------
  // who carries the ball
  let carrier = null;
  if (minTheirs <= 0.95 && minTheirs < minOurs) carrier = dF0 <= dF1 ? foes[0] : foes[1];

  const path = [];
  let pathEnd = null;
  if (mateRestart) {
    path.push({ t: 0, x: ball.x, y: ball.y });
  } else {
    for (let i = 0; i <= 80; i++) {
      const t = i * 0.05;
      let x, y;
      if (carrier) {
        const tt = Math.min(t, 1);
        x = clamp(ball.x + carrier.vx * tt, -14.8, 14.8);
        y = clamp(ball.y + carrier.vy * tt, -9.8, 9.8);
      } else {
        const f = (1 - Math.exp(-0.6 * t)) / 0.6;
        x = ball.x + ball.vx * f;
        y = ball.y + ball.vy * f;
        if (Math.abs(x) > 15 || Math.abs(y) > 10) {
          pathEnd = (x < -15 && Math.abs(y) < 3.4) ? 'own' : (x > 15 && Math.abs(y) < 3 ? 'goal' : 'out');
          break;
        }
      }
      path.push({ t, x, y });
    }
    if (!path.length) path.push({ t: 0, x: clamp(ball.x, -15, 15), y: clamp(ball.y, -10, 10) });
  }

  const intercept = (p, goalSide) => {
    let last = null;
    for (const q of path) {
      let x = q.x, y = q.y;
      if (goalSide) {
        const gx = -15 - x, gy = -y, n = hyp(gx, gy) || 1;
        x += gx / n * 0.6;
        y += gy / n * 0.6;
      }
      last = { t: q.t, x, y, bx: q.x, by: q.y };
      if (gap(p, x, y, q.t, goalSide ? 0.45 : 0.8) <= 0) return last;
    }
    return { t: last.t + Math.max(0, gap(p, last.x, last.y, last.t, 0.8)) / 6, x: last.x, y: last.y, bx: last.bx, by: last.by };
  };

  const iMe = intercept(me, !!carrier), iMate = intercept(mate, !!carrier);
  const tOpp = carrier ? 0 : Math.min(intercept(foes[0], false).t, intercept(foes[1], false).t);

  let chaser;
  if (memory.meBanned) chaser = false;
  else if (memory.mateBanned) chaser = true;
  else if (mateRestart) chaser = false;
  else if (mateOwns) chaser = false;
  else if (Math.abs(iMe.t - iMate.t) > 0.051) chaser = iMe.t < iMate.t;
  else if (Math.abs(dMe - dMate) > 0.1) chaser = dMe < dMate;
  else chaser = me.x < mate.x || (me.x === mate.x && me.y < mate.y);

  const attacking = mateRestart || mateOwns || memory.mateBanned || memory.meBanned
    ? (mateRestart || mateOwns || !carrier)
    : (!carrier && Math.min(iMe.t, iMate.t) <= tOpp + 0.1);

  const goTo = (tx, ty) => {
    tx = clamp(tx, -14.5, 14.3);
    ty = clamp(ty, -9.4, 9.4);
    const dx = tx - me.x - me.vx * 0.3, dy = ty - me.y - me.vy * 0.3;
    if (hyp(dx, dy) < 0.25) return { move: 0, kick: 0 };
    const m = dirTo(dx, dy);
    let kick = 0;
    const far = hyp(tx - me.x, ty - me.y);
    if (!attacking && me.wait <= 0 && far > 4.5 && me.x > ball.x + 1 && dMe > 2) kick = 3;
    return { move: m, kick };
  };

  const chase = () => {
    let tx = iMe.x, ty = iMe.y;
    let t = iMe.t;
    if (carrier) {
      const goalSide = me.x < ball.x + 0.2;
      if (dMe < 1.9 && goalSide) {
        tx = ball.x + carrier.vx * 0.15;
        ty = ball.y + carrier.vy * 0.15;
        t = 0.2;
      }
    } else if (tOpp - iMe.t > 0.6) {
      // time to spare: arrive from behind the ball
      const gx = 15 - iMe.bx, gy = -iMe.by, n = hyp(gx, gy) || 1;
      tx = iMe.bx - gx / n * 0.55;
      ty = iMe.by - gy / n * 0.55;
    }
    const k = (1 - Math.exp(-3 * Math.max(t, 0.15))) / 3;
    let dx = tx - me.x - me.vx * k, dy = ty - me.y - me.vy * k;
    if (hyp(dx, dy) < 0.15) { dx = ball.x - me.x; dy = ball.y - me.y; }
    const m = dirTo(dx, dy);
    let kick = 0;
    if (me.wait <= 0 && m > 0) {
      const ex = tx - me.x, ey = ty - me.y, d = hyp(ex, ey);
      const aligned = d > 0 && (ex * DIRS[m][0] + ey * DIRS[m][1]) / d > 0.95;
      if (aligned && !carrier) {
        const race = tOpp - iMe.t;
        if (race < 0.25 && race > -0.4 && d > 1.3 && d < 6) kick = 3;
        if (pathEnd === 'own' && d > 0.9) kick = 3;
      } else if (aligned && carrier) {
        if (d > 1.1 && d < 2.4 && (ball.x < -5 || me.x > ball.x - 0.5)) kick = 3;
      }
    }
    return { move: m, kick };
  };

  // let the ball run out when it is our restart
  if (!carrier && pathEnd === 'out' && memory.lastTouch === 'them') {
    const lastT = path[path.length - 1].t;
    if (lastT < 1.6 && tOpp > lastT + 0.2) {
      const q = path[path.length - 1];
      const tx = q.x - (chaser ? 1.8 : 6), ty = q.y * 0.6;
      return goTo(tx, ty);
    }
  }

  if (chaser) return chase();

  // shot on our goal: help to block it
  if (pathEnd === 'own' && !carrier && !memory.meBanned) return chase();

  if (attacking) {
    let best = null;
    const bx = ball.x, by = ball.y;
    for (let ox = -6; ox <= 10; ox += 2) {
      for (let cy = -7.5; cy <= 7.5; cy += 1.5) {
        const cx = clamp(bx + ox, -12, 13);
        const lx = cx - bx, ly = cy - by, len2 = lx * lx + ly * ly || 1;
        let lane = 3, space = 4;
        for (const o of foes) {
          const u = clamp(((o.x - bx) * lx + (o.y - by) * ly) / len2, 0, 1);
          lane = Math.min(lane, hyp(o.x - bx - lx * u, o.y - by - ly * u));
          space = Math.min(space, hyp(o.x - cx, o.y - cy));
        }
        const d = Math.sqrt(len2);
        let score = V(cx, cy) * 0.8 + lane * 0.3 + space * 0.12;
        score -= Math.abs(d - 7) * 0.07;
        score -= hyp(cx - me.x, cy - me.y) * 0.035;
        if (d < 4) score -= (4 - d) * 0.3;
        // stay able to defend
        if (bx > 4 && cx > bx) score -= (cx - bx) * 0.07;
        if (bx < -5 && cx > bx + 8) score -= 0.2;
        if (cx > 11) score -= (cx - 11) * 0.2;
        // keep out of the mate's shooting lane
        if (bx > 3 && cx > bx && Math.abs(cy) < 3 && Math.abs(by) < 4) score -= 0.5;
        if (memory.support && hyp(cx - memory.support.x, cy - memory.support.y) < 2) score += 0.15;
        if (!best || score > best.score) best = { x: cx, y: cy, score };
      }
    }
    memory.support = best;
    return goTo(best.x, best.y);
  }

  // cover: stand between the ball and our goal
  const lead = carrier || ball;
  const fx = clamp(ball.x + lead.vx * 0.3, -15, 15), fy = clamp(ball.y + lead.vy * 0.3, -10, 10);
  const gx = fx + 15, gy = fy, gd = hyp(gx, gy) || 1;
  const depth = clamp(gd * 0.42, 1.3, 8);
  let tx = -15 + gx / gd * depth, ty = gy / gd * depth;
  const other = carrier ? (carrier === foes[0] ? foes[1] : foes[0]) : foes[1];
  if (gd > 9 && other.x < 3) {
    const mx = other.x - 1.5, my = other.y * 0.8;
    tx = tx * 0.65 + mx * 0.35;
    ty = ty * 0.65 + my * 0.35;
  }
  // if the presser has been beaten, step up to the ball
  if (carrier && mate.x > ball.x + 1 && dMe < 6 && me.x < ball.x) return chase();
  return goTo(Math.max(tx, -14.1), ty);
}
