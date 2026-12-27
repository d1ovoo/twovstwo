export default function play(s, memory) {
  const R = Math.SQRT1_2;
  const M = [[0, 0], [1, 0], [R, R], [0, 1], [-R, R], [-1, 0], [-R, -R], [0, -1], [R, -R]];
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const hyp = (x, y) => Math.sqrt(x * x + y * y);
  const dist = (a, b) => hyp(a.x - b.x, a.y - b.y);

  // Value of having the ball at x, y when attacking to the right
  function pv(x, y) {
    const d = hyp(13.5 - x, y * 1.2);
    return 0.08 + 0.55 * Math.exp(-d / 6) + 0.004 * (x + 15);
  }

  // How far inside reach (positive) a point is for player p at time t
  function slack(p, x, y, t, delay, rad) {
    const k = (1 - Math.exp(-3 * t)) / 3;
    const u = Math.max(0, t - delay);
    const ku = (1 - Math.exp(-3 * u)) / 3;
    return 6 * (u - ku) + rad - hyp(p.x + p.vx * k - x, p.y + p.vy * k - y);
  }

  function intercept(p, b) {
    let best = -1e9, bx = b.x, by = b.y;
    for (let t = 0; t <= 3.5; t += 0.05) {
      const f = (1 - Math.exp(-0.6 * t)) / 0.6;
      const x = b.x + b.vx * f, y = b.y + b.vy * f;
      if (t > 0 && (Math.abs(x) > 15.1 || Math.abs(y) > 10.1)) break;
      const sl = slack(p, x, y, t, 0, 0.5);
      if (sl > 0) return { t: t, x: x, y: y, ok: true };
      if (sl > best) { best = sl; bx = x; by = y; }
    }
    return { t: 3.5 - best * 0.2, x: bx, y: by, ok: false };
  }

  function steer(p, tx, ty) {
    const d = hyp(tx - p.x, ty - p.y);
    const T = clamp(d / 6, 0.15, 0.6);
    const k = (1 - Math.exp(-3 * T)) / 3;
    let best = 1e9, bm = 0;
    for (let m = 0; m < 9; m++) {
      const x = p.x + p.vx * k + M[m][0] * 6 * (T - k);
      const y = p.y + p.vy * k + M[m][1] * 6 * (T - k);
      const e = hyp(tx - x, ty - y);
      if (e < best - 1e-9) { best = e; bm = m; }
    }
    return bm;
  }

  function dirMove(dx, dy) {
    let best = -1e9, bm = 1;
    for (let m = 1; m < 9; m++) {
      const e = dx * M[m][0] + dy * M[m][1];
      if (e > best) { best = e; bm = m; }
    }
    return bm;
  }

  function kickVel(p, b, m, speed) {
    let dx = b.x - p.x, dy = b.y - p.y;
    const l = hyp(dx, dy);
    if (l < 1e-6) { dx = 1; dy = 0; } else { dx /= l; dy /= l; }
    let x = dx + 1.5 * M[m][0], y = dy + 1.5 * M[m][1];
    const dot = x * dx + y * dy;
    if (dot < 0) { x -= dot * dx; y -= dot * dy; }
    let n = hyp(x, y);
    if (n < 1e-6) { x = dx; y = dy; n = 1; }
    return { vx: x / n * speed + 0.3 * p.vx, vy: y / n * speed + 0.3 * p.vy };
  }

  // Follow a kicked ball: chance of a goal and value of the likely outcome
  function evalKick(v, b, foes, mate, self, goalAllowed) {
    let tf = 99, fx = 0, fy = 0, tm = 99, mx = 0, my = 0, maxS = -99;
    let out = false, goal = false, own = false, ex = b.x, ey = b.y;
    const sp0 = hyp(v.vx, v.vy);
    for (let t = 0.05; t <= 3.5; t += 0.05) {
      const f = (1 - Math.exp(-0.6 * t)) / 0.6;
      const x = b.x + v.vx * f, y = b.y + v.vy * f;
      if (x >= 15 || x <= -15 || Math.abs(y) >= 10) {
        out = true;
        let yc = y;
        if (Math.abs(x) >= 15 && Math.abs(v.vx) > 1e-6) {
          const line = x > 0 ? 15 : -15;
          yc = b.y + v.vy * (line - b.x) / v.vx;
        }
        ex = clamp(x, -15, 15); ey = clamp(yc, -10, 10);
        if (x >= 15 && Math.abs(yc) < 2.95) goal = true;
        if (x <= -15 && Math.abs(yc) < 3.3) own = true;
        break;
      }
      ex = x; ey = y;
      for (const q of foes) {
        const sl = slack(q, x, y, t, 0.1, 0.75);
        if (sl > maxS) maxS = sl;
        if (sl > 0 && tf > 90) { tf = t; fx = x; fy = y; }
      }
      if (tm > 90) {
        if (mate && slack(mate, x, y, t, 0.1, 0.6) > 0) { tm = t; mx = x; my = y; }
        else if (self && t > 0.6 && slack(self, x, y, t, 0.1, 0.5) > 0) { tm = t; mx = x; my = y; }
      }
    }
    let pg = 0;
    if (goal && goalAllowed) {
      pg = clamp(0.95 - (maxS + 0.3) * 0.76, 0.03, 0.95);
      if (Math.abs(ey) > 2.75) pg *= 0.7;
    }
    let val;
    if (tm < tf) {
      let p = clamp(0.55 + (tf - tm) * 0.9, 0, 0.93);
      if (sp0 * Math.exp(-0.6 * tm) > 11) p *= 0.8;
      val = p * pv(mx, my) - (1 - p) * pv(-mx, my);
    } else if (tf < 90) {
      val = -0.9 * pv(-fx, fy);
    } else if (own) {
      val = -1;
    } else if (out) {
      val = -0.7 * pv(-ex, ey);
    } else {
      val = -0.05;
    }
    val -= 0.03;
    if (pg > 0) val = Math.max(val, pg - (1 - pg) * 0.12);
    return { val: val, pg: pg };
  }

  function segDist(p, ax, ay, bx, by) {
    const dx = bx - ax, dy = by - ay;
    const l2 = dx * dx + dy * dy;
    const t = l2 > 1e-9 ? clamp(((p.x - ax) * dx + (p.y - ay) * dy) / l2, 0, 1) : 0;
    return hyp(p.x - ax - dx * t, p.y - ay - dy * t);
  }

  function run() {
    const me = s.me, mate = s.mate, foes = s.foes, ball = s.ball;
    memory.n = (memory.n || 0) + 1;
    const n = memory.n;
    if (memory.last === undefined) memory.last = -100;
    const canKick = n - memory.last >= 5;

    const dMe = dist(me, ball), dMate = dist(mate, ball);
    const dF = foes.map(q => dist(q, ball));
    const dFoe = Math.min(dF[0], dF[1]);
    const nearFoe = dF[0] <= dF[1] ? foes[0] : foes[1];
    const otherFoe = nearFoe === foes[0] ? foes[1] : foes[0];
    const bs = hyp(ball.vx, ball.vy);

    // ---------- restarts ----------
    const still = (p, d) => bs < 0.03 && hyp(p.vx, p.vy) < 0.03 && Math.abs(d - 0.75) < 0.03;
    const myRestart = still(me, dMe) && dFoe > 3;
    const mateRestart = !myRestart && still(mate, dMate) && dFoe > 3;
    const foeRestart = !myRestart && !mateRestart && still(nearFoe, dFoe) &&
      dMe > 3.5 && dMate > 3.5;

    if (myRestart) { memory.rs = 'me'; memory.rsN = n; }
    else if (mateRestart) { memory.rs = 'mate'; memory.rsN = n; }
    else if (memory.rs) {
      const o = memory.rs === 'me' ? dMate : dMe;
      if (o < 1 || dFoe < 1 || n - memory.rsN > 40 ||
          (bs < 0.01 && hyp(ball.x, ball.y) < 0.05)) memory.rs = null;
    }

    if (myRestart) {
      memory.hold = (memory.hold || 0) + 1;
      const kickIn = Math.abs(ball.y) > 9 && Math.abs(ball.x) < 14.5;
      let bv = -9, bm = 0, bk = 2;
      for (let k = 1; k <= 2; k++) {
        for (let m = 0; m < 9; m++) {
          const v = kickVel(me, ball, m, k === 1 ? 13 : 18);
          const e = evalKick(v, ball, foes, mate, null, !kickIn);
          if (e.val > bv) { bv = e.val; bm = m; bk = k; }
        }
      }
      if ((memory.hold > 5 && bv > 0.1) || memory.hold > 20) {
        memory.last = n;
        return { move: bm, kick: bk };
      }
      return { move: 0, kick: 0 };
    }
    memory.hold = 0;

    const iMe = intercept(me, ball), iMate = intercept(mate, ball);
    const tF = Math.min(intercept(foes[0], ball).t, intercept(foes[1], ball).t);
    const foeHas = dFoe < 0.9 && dFoe < dMe && dFoe < dMate;
    const mateHas = mateRestart || (dMate < 0.9 && dMate <= dFoe && dMate < dMe);
    const barred = memory.rs === 'me';

    // ---------- I have the ball ----------
    if (dMe < 0.9 && !barred && !mateHas && dMe <= dFoe) {
      let kv = -9, km = 1, kk = 0;
      if (canKick) {
        for (let k = 1; k <= 2; k++) {
          for (let m = 0; m < 9; m++) {
            const v = kickVel(me, ball, m, k === 1 ? 13 : 18);
            const e = evalKick(v, ball, foes, mate, me, true);
            if (e.val > kv) { kv = e.val; km = m; kk = k; }
          }
        }
      }
      const T = 0.5, k = (1 - Math.exp(-3 * T)) / 3;
      const reach = 6 * (T - k);
      const fp = foes.map(q => {
        const dx = ball.x - q.x, dy = ball.y - q.y, l = hyp(dx, dy) || 1;
        const st = Math.min(reach * 0.6, Math.max(0, l - 0.8));
        return {
          x: q.x + q.vx * k * 0.5 + dx / l * st,
          y: q.y + q.vy * k * 0.5 + dy / l * st,
          vx: q.vx * 0.5, vy: q.vy * 0.5
        };
      });
      let dv = -9, dm = 1, dRisk = 0;
      for (let m = 1; m < 9; m++) {
        const u = M[m];
        const px = me.x + me.vx * k + u[0] * 4.2 * (T - k);
        const py = me.y + me.vy * k + u[1] * 4.2 * (T - k);
        let ox = ball.x - me.x, oy = ball.y - me.y;
        if (dFoe > 2.5) { ox = 0.3 * ox + 0.45 * u[0]; oy = 0.3 * oy + 0.45 * u[1]; }
        const b2 = { x: px + ox, y: py + oy };
        let val, risk = 0;
        if (b2.x >= 15 && Math.abs(b2.y) < 2.8) {
          val = 0.95;
        } else if (Math.abs(b2.y) > 9.5 || Math.abs(b2.x) > 14.6) {
          val = -0.5;
        } else {
          for (const q of foes) {
            const sl = slack(q, b2.x, b2.y, T, 0, 0.9);
            let r = clamp(0.15 + 0.4 * sl, 0, 0.75);
            if (dist(q, ball) > dist(q, me)) r *= 0.7;
            risk = Math.max(risk, r);
          }
          const p2 = {
            x: px, y: py,
            vx: me.vx * 0.22 + u[0] * 3.3, vy: me.vy * 0.22 + u[1] * 3.3
          };
          let sh = 0;
          if (b2.x > -3) {
            for (let j = 0; j < 9; j++) {
              const e = evalKick(kickVel(p2, b2, j, 18), b2, fp, null, null, true);
              if (e.pg > sh) sh = e.pg;
            }
          }
          const stay = Math.max(pv(b2.x, b2.y), 0.85 * sh);
          val = (1 - risk) * stay - risk * pv(-b2.x, b2.y);
        }
        // small preference for keeping the current direction
        val += 0.0015 * (u[0] * me.vx + u[1] * me.vy);
        if (val > dv) { dv = val; dm = m; dRisk = risk; }
      }
      if (kk > 0 && kv > dv) {
        memory.last = n;
        return { move: km, kick: kk };
      }
      if (me.wait <= 0 && dRisk > 0.25) {
        const fd = dist(nearFoe, me);
        const ahead = ((nearFoe.x - me.x) * M[dm][0] + (nearFoe.y - me.y) * M[dm][1]) / (fd || 1);
        const ex = ball.x + M[dm][0] * 2.5, ey = ball.y + M[dm][1] * 2.5;
        if (fd < 2.2 && ahead < 0.3 && Math.abs(ey) < 9.3 && Math.abs(ex) < 14.3) {
          memory.last = n;
          return { move: dm, kick: 3 };
        }
      }
      return { move: dm, kick: 0 };
    }

    // ---------- ball in reach, but an opponent is nearer to it ----------
    if (dMe < 0.88 && !barred && !mateHas && canKick && dFoe < dMe - 0.1) {
      let bv = -1e9, bm = 0;
      for (let m = 0; m < 9; m++) {
        const v = kickVel(me, ball, m, 3);
        const x = ball.x + v.vx * 0.35, y = ball.y + v.vy * 0.35;
        const fxp = nearFoe.x + nearFoe.vx * 0.3, fyp = nearFoe.y + nearFoe.vy * 0.3;
        let e = hyp(x - fxp, y - fyp) + 0.4 * (x - ball.x);
        e -= 0.5 * hyp(x - me.x - me.vx * 0.3, y - me.y - me.vy * 0.3);
        if (x < -14.8 && Math.abs(y) < 3.3) e -= 10;
        if (e > bv) { bv = e; bm = m; }
      }
      memory.last = n;
      return { move: bm, kick: 1 };
    }

    // ---------- a shot is rolling towards our goal ----------
    if (bs > 6 && ball.vx < -4 && !barred && !mateHas) {
      const yc = ball.y + ball.vy * (-15 - ball.x) / ball.vx;
      const rolls = (ball.x + 15) < Math.abs(ball.vx) / 0.6;
      if (rolls && Math.abs(yc) < 3.5 && (iMe.t <= iMate.t + 0.25 || !iMate.ok)) {
        const dx = iMe.x - me.x, dy = iMe.y - me.y;
        if (!iMe.ok && me.wait <= 0 && hyp(dx, dy) > 1) {
          memory.last = n;
          return { move: dirMove(dx, dy), kick: 3 };
        }
        return { move: steer(me, iMe.x, iMe.y), kick: 0 };
      }
    }

    function coverMove() {
      const gx = -15, gy = 0;
      const bx = ball.x + ball.vx * 0.2, by = ball.y + ball.vy * 0.2;
      const dx = bx - gx, dy = by - gy, D = hyp(dx, dy) || 1;
      const r = Math.min(clamp(0.35 * D, 1, 5), Math.max(0.6, D - 0.5));
      let tx = gx + dx / D * r, ty = gy + dy / D * r;
      if (otherFoe.x < 0) ty += clamp(otherFoe.y - ty, -4, 4) * 0.1;
      tx = Math.max(tx, -14.5);
      return { move: steer(me, tx, ty), kick: 0 };
    }

    function supportMove() {
      const pressed = dFoe < 2 && !mateRestart;
      let best = -1e9, tx = me.x, ty = me.y;
      for (let x = -12; x <= 13; x += 2.5) {
        for (let y = -8; y <= 8; y += 2) {
          const d = hyp(x - ball.x, y - ball.y);
          if (d < 3) continue;
          let lane = 3, open = 4;
          for (const q of foes) {
            lane = Math.min(lane, segDist(q, ball.x, ball.y, x, y));
            open = Math.min(open, hyp(q.x - x, q.y - y));
          }
          let v = pv(x, y) + 0.12 * lane + 0.04 * open;
          v -= 0.02 * Math.abs(d - 7);
          v -= 0.015 * hyp(x - me.x, y - me.y);
          v -= 0.04 * Math.max(0, x - ball.x - 7);
          if (pressed) v -= 0.025 * Math.max(0, x - ball.x + 3);
          if (ball.x > 0 && segDist({ x: x, y: y }, ball.x, ball.y, 15, 0) < 1.2) v -= 0.12;
          if (v > best) { best = v; tx = x; ty = y; }
        }
      }
      return { move: steer(me, tx, ty), kick: 0 };
    }

    // ---------- the opponents take a restart ----------
    if (foeRestart) {
      const a = hyp(me.x + 15, me.y), b = hyp(mate.x + 15, mate.y);
      const keeper = a < b || (a === b && me.y < mate.y);
      if (keeper) return coverMove();
      const dx = ball.x - otherFoe.x, dy = ball.y - otherFoe.y, l = hyp(dx, dy) || 1;
      let tx = otherFoe.x + dx / l * 1.3 - 0.4, ty = otherFoe.y + dy / l * 1.3;
      const away = hyp(tx - ball.x, ty - ball.y);
      if (away < 5.2) {
        const gx = -15 - ball.x, gy = -ball.y, g = hyp(gx, gy) || 1;
        tx = ball.x + gx / g * 5.3; ty = ball.y + gy / g * 5.3;
      }
      return { move: steer(me, clamp(tx, -14.5, 14.5), clamp(ty, -9.5, 9.5)), kick: 0 };
    }

    if (mateHas) return supportMove();

    // ---------- who goes to the ball ----------
    let cMe = iMe.t, cMate = iMate.t;
    if (foeHas) {
      if (me.x > ball.x + 0.5) cMe += 0.3;
      if (mate.x > ball.x + 0.5) cMate += 0.3;
    }
    if (memory.rs === 'me') cMe = 99;
    if (memory.rs === 'mate') cMate = 99;
    let chase = cMe < cMate;
    if (Math.abs(cMe - cMate) < 1e-9) {
      chase = dMe < dMate || (dMe === dMate && me.y < mate.y);
    }

    if (chase) {
      let tx = iMe.x, ty = iMe.y;
      if (foeHas && dMe > 1.2) {
        // arrive slightly on our goal's side of the ball
        const gx = -15 - tx, gy = -ty, g = hyp(gx, gy) || 1;
        tx += gx / g * 0.35; ty += gy / g * 0.35;
      }
      const dx = tx - me.x, dy = ty - me.y, l = hyp(dx, dy);
      if (!foeHas && me.wait <= 0 && l > 1.6 && Math.abs(iMe.t - tF) < 0.35) {
        const along = (me.vx * dx + me.vy * dy) / l;
        const m = dirMove(dx, dy);
        const fit = (dx * M[m][0] + dy * M[m][1]) / l;
        if (along < 3.5 && fit > 0.95) {
          memory.last = n;
          return { move: m, kick: 3 };
        }
      }
      return { move: steer(me, tx, ty), kick: 0 };
    }

    if (!foeHas && cMate + 0.25 < tF) return supportMove();
    return coverMove();
  }

  try {
    const a = run();
    if (a && a.move >= 0 && a.move <= 8 && a.kick >= 0 && a.kick <= 3) return a;
  } catch (e) {
    // fall through to the simple behaviour below
  }
  const near = hyp(s.ball.x - s.me.x, s.ball.y - s.me.y) < 0.9;
  return { move: near ? 1 : dirMove(s.ball.x - s.me.x, s.ball.y - s.me.y), kick: near ? 2 : 0 };
}
