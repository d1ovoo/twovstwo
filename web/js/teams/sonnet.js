export default function play(s, memory) {
  const me = s.me, mate = s.mate, foes = s.foes, ball = s.ball;
  const DT = 0.05, N = 70;
  const DIRS = [[0, 0]];
  for (let i = 0; i < 8; i++) DIRS.push([Math.cos(i * Math.PI / 4), Math.sin(i * Math.PI / 4)]);

  const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
  const hyp = (x, y) => Math.sqrt(x * x + y * y);
  const dist = (a, b) => hyp(a.x - b.x, a.y - b.y);
  const norm = (x, y) => { const l = hyp(x, y) || 1; return [x / l, y / l]; };
  const acc = t => (1 - Math.exp(-3 * t)) / 3;
  const sig = v => 1 / (1 + Math.exp(-clamp(v, -30, 30)));
  const dirTo = (dx, dy) => ((Math.round(Math.atan2(dy, dx) / (Math.PI / 4)) + 8) % 8) + 1;

  memory.tick = (memory.tick || 0) + 1;
  const tick = memory.tick;

  // ---------- restarts and the no-second-touch rule ----------
  const still = p => hyp(p.vx, p.vy) < 0.05;
  const takes = p => still(p) && still(ball) && Math.abs(dist(p, ball) - 0.75) < 0.03;
  const myRestart = takes(me);
  const mateRestart = !myRestart && takes(mate);
  const foeRestart = !myRestart && !mateRestart && (takes(foes[0]) || takes(foes[1]));

  if (myRestart) {
    if (memory.banned !== 'me') memory.restartAt = tick;
    memory.banned = 'me';
    memory.bannedAt = tick;
  } else if (mateRestart) {
    memory.banned = 'mate';
    memory.bannedAt = tick;
  } else if (memory.banned) {
    const other = memory.banned === 'me' ? mate : me;
    if (foeRestart || dist(foes[0], ball) < 0.92 || dist(foes[1], ball) < 0.92 ||
        dist(other, ball) < 0.92 || tick - memory.bannedAt > 40 ||
        (still(ball) && ball.x === 0 && ball.y === 0)) memory.banned = null;
  }
  const iAmBanned = memory.banned === 'me' && !myRestart;
  const mateBanned = memory.banned === 'mate' && !mateRestart;

  // ---------- ball prediction ----------
  const held = [me, mate, foes[0], foes[1]].some(p => dist(p, ball) < 0.95);
  const path = [];
  for (let i = 0; i <= N; i++) {
    const t = i * DT;
    const k = held ? Math.min(t, 0.7) : (1 - Math.exp(-0.6 * t)) / 0.6;
    path.push({
      x: clamp(ball.x + ball.vx * k, -14.8, 14.8),
      y: clamp(ball.y + ball.vy * k, -9.8, 9.8)
    });
  }

  function intercept(p) {
    for (let i = 0; i <= N; i++) {
      const t = i * DT, a = acc(t), b = path[i];
      if (hyp(b.x - p.x - p.vx * a, b.y - p.y - p.vy * a) - 0.8 <= 6 * (t - a)) return t;
    }
    return N * DT + hyp(path[N].x - p.x, path[N].y - p.y) / 6;
  }

  const tMe = intercept(me), tMate = intercept(mate);
  const tThem = Math.min(intercept(foes[0]), intercept(foes[1]));

  // ---------- position values ----------
  const central = y => clamp(1 - (Math.abs(y) - 2) / 6, 0, 1);
  const valUs = (x, y) => 15 + x + 16 * clamp((x - 2) / 9, 0, 1) * central(y);
  const valThem = (x, y) => 13 - 0.9 * x + 32 * clamp((-x - 3) / 9, 0, 1) * central(y);

  // ---------- kick evaluation ----------
  function evalKick(vx, vy, selfAllowed, noGoal) {
    let kExit = Infinity, type = null;
    const consider = (k, ty) => { if (k >= 0 && k < kExit) { kExit = k; type = ty; } };
    if (vx > 0.01) consider((15 - ball.x) / vx, 'right');
    if (vx < -0.01) consider((-15 - ball.x) / vx, 'left');
    if (vy > 0.01) consider((10 - ball.y) / vy, 'side');
    if (vy < -0.01) consider((-10 - ball.y) / vy, 'side');
    const tExit = 0.6 * kExit < 0.999 ? -Math.log(1 - 0.6 * kExit) / 0.6 : Infinity;
    const exitY = ball.y + vy * (kExit === Infinity ? 0 : kExit);
    const goal = type === 'right' && Math.abs(exitY) < 2.8 && tExit < 4 && !noGoal;
    const ownGoal = type === 'left' && Math.abs(exitY) < 3.2 && tExit < 4;

    let tF = Infinity, tU = Infinity, slack = 9;
    let fx = 0, fy = 0, ux = 0, uy = 0;
    const limit = Math.min(tExit, 3.5);
    for (let t = DT; t <= limit; t += DT) {
      const k = (1 - Math.exp(-0.6 * t)) / 0.6;
      const bx = ball.x + vx * k, by = ball.y + vy * k;
      const a = acc(t);
      if (tF === Infinity || goal) {
        for (const f of foes) {
          const s2 = hyp(bx - f.x - f.vx * a, by - f.y - f.vy * a) - 0.95 - 6 * (t - a);
          if (s2 < slack) slack = s2;
          if (s2 <= 0 && tF === Infinity) { tF = t; fx = bx; fy = by; }
        }
      }
      if (tU === Infinity) {
        const td = Math.max(0, t - 0.1), am = acc(td);
        const mateOk = !mateBanned &&
          hyp(bx - mate.x - mate.vx * a, by - mate.y - mate.vy * a) - 0.85 <= 6 * (td - am);
        const selfOk = selfAllowed && t > 0.55 &&
          hyp(bx - me.x - me.vx * a, by - me.y - me.vy * a) - 0.8 <= 6 * (td - am);
        if (mateOk || selfOk) { tU = t; ux = bx; uy = by; }
      }
      if (!goal && tF !== Infinity && tU !== Infinity) break;
    }

    const k = (1 - Math.exp(-0.6 * limit)) / 0.6;
    const endX = clamp(ball.x + vx * k, -15, 15), endY = clamp(ball.y + vy * k, -10, 10);

    if (goal) {
      const p = sig((slack - 0.05) / 0.28);
      const px = tF === Infinity ? 12 : fx, py = tF === Infinity ? 0 : fy;
      return { val: p * (110 - 4 * tExit) + (1 - p) * (0.4 * valUs(px, py) - 0.6 * valThem(px, py)), p: p, goal: p > 0.65 };
    }
    if (tF === Infinity && tU === Infinity) {
      if (ownGoal) return { val: -120, p: 0, goal: false };
      if (tExit <= 3.5) return { val: -valThem(endX, endY) - 4, p: 0, goal: false };
      tF = 4; fx = endX; fy = endY;
    }
    let p = sig((Math.min(tF, 4.5) - Math.min(tU, 4.5)) / 0.17);
    if (tU === Infinity) p = Math.min(p, 0.05);
    const usX = tU === Infinity ? endX : ux, usY = tU === Infinity ? endY : uy;
    const thX = tF === Infinity ? usX : fx, thY = tF === Infinity ? usY : fy;
    let val = p * valUs(usX, usY) - (1 - p) * valThem(thX, thY) - 1.5 * Math.min(tU, tF, 3);
    if (ownGoal) val -= 100 * (1 - p) + 15;
    return { val: val, p: p, goal: false };
  }

  function bestKick(selfAllowed, noGoal, poked) {
    const u = norm(ball.x - me.x, ball.y - me.y);
    let best = null;
    for (let m = 0; m <= 8; m++) {
      const dm = DIRS[m];
      if (u[0] * dm[0] + u[1] * dm[1] < -0.15) continue;
      const d = norm(u[0] + 1.5 * dm[0], u[1] + 1.5 * dm[1]);
      for (let power = 1; power <= (poked ? 1 : 2); power++) {
        const sp = poked ? 3 : power === 1 ? 13 : 18;
        const r = evalKick(d[0] * sp + 0.3 * me.vx, d[1] * sp + 0.3 * me.vy, selfAllowed, noGoal);
        if (!best || r.val > best.val) best = { val: r.val, p: r.p, goal: r.goal, move: m, kick: power };
      }
    }
    return best;
  }

  // ---------- movement ----------
  function goTo(tx, ty, T, stop) {
    const h = T === undefined ? clamp(hyp(tx - me.x, ty - me.y) / 6 + 0.2, 0.25, 1.5) : clamp(T, 0.15, 2);
    const a = acc(h);
    const dx = tx - me.x - me.vx * a, dy = ty - me.y - me.vy * a;
    if (hyp(dx, dy) < (stop === undefined ? 0.25 : stop)) return 0;
    return dirTo(dx, dy);
  }

  // ---------- my restart ----------
  if (myRestart) {
    const waited = tick - memory.restartAt;
    const best = bestKick(false, Math.abs(ball.y) > 9.3, false);
    if (best.goal || (waited >= 7 && best.p > 0.75 && best.val > valUs(ball.x, ball.y) - 3) || waited >= 22) {
      memory.kickT = tick;
      return { move: best.move, kick: best.kick };
    }
    return { move: best.move, kick: 0 };
  }

  // ---------- I can touch the ball ----------
  const myDist = dist(me, ball);
  if (myDist <= 0.9 && !iAmBanned) {
    const poked = foes.some(f => dist(f, ball) <= 0.9 && dist(f, ball) < myDist);
    const canKick = memory.kickT === undefined || tick - memory.kickT >= 5;
    const u = norm(ball.x - me.x, ball.y - me.y);
    let press = Infinity;
    for (const f of foes) press = Math.min(press, hyp(f.x + f.vx * 0.3 - me.x, f.y + f.vy * 0.3 - me.y));
    const speed = hyp(me.vx, me.vy);

    let drib = null;
    for (let m = 1; m <= 8; m++) {
      const dm = DIRS[m];
      const px = me.x + dm[0] * 2.5, py = me.y + dm[1] * 2.5;
      let sc = valUs(clamp(px, -15, 15), clamp(py, -10, 10)) - 0.6 * hyp(15 - px, py);
      for (const f of foes) {
        sc -= 6 * Math.max(0, 3 - hyp(px - f.x - f.vx * 0.4, py - f.y - f.vy * 0.4));
      }
      if (Math.abs(py) > 9.3) sc -= 25;
      if (px > 14.5 && Math.abs(py) > 2.6) sc -= 20;
      if (px < -13.5 && dm[0] < 0.1) sc -= 45;
      if (speed > 0.5) sc += 1.5 * (dm[0] * me.vx + dm[1] * me.vy) / speed;
      const side = u[0] * dm[0] + u[1] * dm[1];
      sc += (press < 3 ? 4 : 1.5) * side;
      if (!drib || sc > drib.sc) drib = { sc: sc, move: m, x: px, y: py };
    }

    if (canKick) {
      const best = bestKick(true, false, poked);
      const keep = clamp((press - 0.9) / 2.6, 0.05, 0.95);
      const hx = clamp(drib.x, -15, 15), hy = clamp(drib.y, -10, 10);
      const hold = keep * valUs(hx, hy) - (1 - keep) * valThem(ball.x, ball.y);
      const danger = ball.x < -8 && press < 2.5;
      if (best.goal || best.val > hold + 1 || (danger && best.val > -valThem(ball.x, ball.y))) {
        memory.kickT = tick;
        return { move: best.move, kick: best.kick };
      }
    }
    if (me.wait <= 0 && press < 1.8 && !poked && me.x < 12) return { move: drib.move, kick: 3 };
    return { move: drib.move, kick: 0 };
  }

  // ---------- roles ----------
  const attacking = mateRestart || (!foeRestart && Math.min(tMe, tMate) < tThem + 0.1);
  const roleCost = (p, t, wasChaser) => {
    let c = t - (wasChaser ? 0.15 : 0);
    if (!attacking && p.x > ball.x + 0.3) c += 0.3;
    return c;
  };
  const cMe = roleCost(me, tMe, memory.chaser === true);
  const cMate = roleCost(mate, tMate, memory.chaser === false);
  let chaser = cMe < cMate || (cMe === cMate && (me.x < mate.x || (me.x === mate.x && me.y < mate.y)));
  if (mateRestart || mateBanned) chaser = mateBanned;
  if (iAmBanned) chaser = false;
  memory.chaser = chaser;

  // ---------- save a shot ----------
  if (!held && !iAmBanned && ball.vx < -1) {
    const k = (-15 - ball.x) / ball.vx;
    const y = ball.y + ball.vy * k;
    if (0.6 * k < 0.99 && Math.abs(y) < 3.4) {
      const tGoal = -Math.log(1 - 0.6 * k) / 0.6;
      if (chaser || tMe < tGoal) {
        const i = Math.min(N, Math.round(Math.min(tMe, tGoal) / DT));
        const b = path[i];
        const mv = goTo(b.x, b.y, i * DT, 0.1);
        const late = tMe > tGoal - 0.15;
        return { move: mv, kick: late && me.wait <= 0 && mv && myDist > 1.2 ? 3 : 0 };
      }
    }
  }

  // ---------- chaser ----------
  if (chaser) {
    if (foeRestart) {
      const d = norm(-15 - ball.x, -ball.y);
      return { move: goTo(ball.x + d[0] * 5.1, ball.y + d[1] * 5.1), kick: 0 };
    }
    const P = path[Math.min(N, Math.round(tMe / DT))];
    const aim = P.x < -7 ? norm(P.x + 15, P.y) : norm(15 - P.x, clamp(P.y * 0.3, -2, 2) - P.y);
    const carrier = foes.find(f => dist(f, ball) < 1);
    let tx, ty, T = tMe;
    const spare = tThem - tMe;
    const ahead = (me.x - P.x) * aim[0] + (me.y - P.y) * aim[1];
    if (carrier) {
      const g = norm(-15 - ball.x, -ball.y);
      tx = P.x + g[0] * 0.4 + carrier.vx * 0.1;
      ty = P.y + g[1] * 0.4 + carrier.vy * 0.1;
    } else if (spare > 0.5 && ahead > 0.1) {
      const side = aim[0] * (me.y - P.y) - aim[1] * (me.x - P.x) >= 0 ? 1 : -1;
      tx = P.x - aim[0] * 1.1 - aim[1] * side * 1.2;
      ty = P.y - aim[1] * 1.1 + aim[0] * side * 1.2;
      T = undefined;
    } else {
      const off = spare > 0.2 ? 0.55 : 0.3;
      tx = P.x - aim[0] * off;
      ty = P.y - aim[1] * off;
    }
    let mv = goTo(tx, ty, T, 0.1);
    if (!mv) mv = dirTo(ball.x - me.x, ball.y - me.y);

    let kick = 0;
    if (me.wait <= 0) {
      const d = hyp(tx - me.x, ty - me.y);
      const toward = d > 0 ? (me.vx * (tx - me.x) + me.vy * (ty - me.y)) / d : 0;
      const race = !carrier && d > 1.8 && d < 7 && spare < 0.35 && spare > -0.5 && toward < 4;
      const tackle = carrier && myDist > 1.2 && myDist < 2.3 && toward < 4.5;
      if (race || tackle) kick = 3;
    }
    return { move: mv, kick: kick };
  }

  // ---------- support ----------
  let tx, ty;
  if (attacking && (mateRestart || tThem - tMate > 0.25 || ball.x > 6)) {
    let best = -Infinity;
    const xs = [-6, -2.5, 1, 4, 7];
    const ys = [-7, -4, -1.5, 1.5, 4, 7];
    for (const ox of xs) {
      for (const cy of ys) {
        const cx = clamp(ball.x + ox, -11, 12.5);
        const lx = cx - ball.x, ly = cy - ball.y;
        const len = hyp(lx, ly);
        let lane = 3, space = 5, shot = 3;
        for (const f of foes) {
          const fx = f.x + f.vx * 0.3, fy = f.y + f.vy * 0.3;
          const q = clamp(((fx - ball.x) * lx + (fy - ball.y) * ly) / (len * len || 1), 0, 1);
          lane = Math.min(lane, hyp(fx - ball.x - lx * q, fy - ball.y - ly * q));
          space = Math.min(space, hyp(fx - cx, fy - cy));
          const gx = 15 - cx, gy = -cy;
          const r = clamp(((fx - cx) * gx + (fy - cy) * gy) / (gx * gx + gy * gy || 1), 0, 1);
          shot = Math.min(shot, hyp(fx - cx - gx * r, fy - cy - gy * r));
        }
        let sc = 0.5 * valUs(cx, cy) + 4 * lane + 1.5 * space - 0.9 * Math.abs(len - 6.5)
          - 0.35 * hyp(cx - me.x, cy - me.y);
        if (cx > 5) sc += 2 * shot;
        if (ball.x < -2 && ox > 4) sc -= 6;
        if (memory.spot) sc -= 0.4 * Math.min(6, hyp(cx - memory.spot[0], cy - memory.spot[1]));
        if (sc > best) { best = sc; tx = cx; ty = cy; }
      }
    }
    memory.spot = [tx, ty];
  } else {
    memory.spot = null;
    const gx = -15, gy = 0;
    const d = hyp(ball.x - gx, ball.y - gy);
    const r = clamp(d * 0.45, 1.5, 9);
    const n = norm(ball.x - gx, ball.y - gy);
    tx = gx + n[0] * r;
    ty = gy + n[1] * r;
    const other = foes[1];
    if (other.x < 3 && d > 6) {
      tx = 0.65 * tx + 0.35 * (other.x + (gx - other.x) * 0.2);
      ty = 0.65 * ty + 0.35 * (other.y * 0.8);
    }
    tx = Math.max(tx, -14);
  }
  if (iAmBanned && hyp(tx - ball.x, ty - ball.y) < 2) tx = ball.x - 2.5;
  return { move: goTo(tx, ty), kick: 0 };
}
