const HALF_W = 15;
const HALF_H = 10;
const GOAL_HALF = 3;
const GOAL_SAFE = 2.66;
const KICK_RANGE = 0.9;
const V_RUN = 6.0;
const V_DRIBBLE = 4.2;
const ACCEL = 3.0;
const DRAG = 0.6;
const INV_DRAG = 1 / DRAG;
const KICK_SOFT = 13.0;
const KICK_HARD = 18.0;
const KICK_POKE = 3.0;
const VEL_CARRY = 0.3;
const KICK_BIAS = 1.5;
const DT = 0.1;
const C = Math.SQRT1_2;

// 0 still, 1 R, 2 RU, 3 U, 4 LU, 5 L, 6 LD, 7 D, 8 RD (y points up)
const DIRS = [
  [0, 0],
  [1, 0],
  [C, C],
  [0, 1],
  [-C, C],
  [-1, 0],
  [-C, -C],
  [0, -1],
  [C, -C],
];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function dist(ax, ay, bx, by) {
  return Math.hypot(bx - ax, by - ay);
}

function distToSeg(px, py, ax, ay, bx, by) {
  const vx = bx - ax;
  const vy = by - ay;
  const len2 = vx * vx + vy * vy;
  if (len2 < 1e-9) return Math.hypot(px - ax, py - ay);
  const t = clamp(((px - ax) * vx + (py - ay) * vy) / len2, 0, 1);
  return Math.hypot(px - (ax + vx * t), py - (ay + vy * t));
}

function ballAt(b, t) {
  const e = Math.exp(-DRAG * t);
  const k = (1 - e) * INV_DRAG;
  return {
    x: b.x + b.vx * k,
    y: b.y + b.vy * k,
    vx: b.vx * e,
    vy: b.vy * e,
    t,
  };
}

function boundaryTime(p0, v0, limit, dir) {
  if (dir * v0 <= 1e-6) return Infinity;
  if (dir * (p0 - limit) >= 0) return 0;
  const k = (DRAG * (limit - p0)) / v0;
  if (k <= 0 || k >= 1) return Infinity;
  return -Math.log(1 - k) * INV_DRAG;
}

function getOutInfo(bx, by, bvx, bvy) {
  const tRight = boundaryTime(bx, bvx, HALF_W, 1);
  const tLeft = boundaryTime(bx, bvx, -HALF_W, -1);
  const tTop = boundaryTime(by, bvy, HALF_H, 1);
  const tBot = boundaryTime(by, bvy, -HALF_H, -1);
  const tOut = Math.min(tRight, tLeft, tTop, tBot);
  if (!Number.isFinite(tOut)) {
    return { tOut: Infinity, kind: 'none', xAt: bx + bvx * INV_DRAG, yAt: by + bvy * INV_DRAG };
  }
  const k = (1 - Math.exp(-DRAG * tOut)) * INV_DRAG;
  const xAt = bx + bvx * k;
  const yAt = by + bvy * k;
  if (tRight <= tLeft && tRight <= tTop && tRight <= tBot) {
    return {
      tOut,
      kind: Math.abs(yAt) <= 2.72 ? 'goal' : 'goalkick',
      xAt: HALF_W,
      yAt,
    };
  }
  if (tLeft <= tTop && tLeft <= tBot) {
    return {
      tOut,
      kind: Math.abs(yAt) <= 3.4 ? 'own' : 'corner',
      xAt: -HALF_W,
      yAt,
    };
  }
  return { tOut, kind: 'side', xAt, yAt: tTop <= tBot ? HALF_H : -HALF_H };
}

function playerClearance(p, tx, ty, radius, t, vMax = V_RUN) {
  if (t <= 0) return Math.hypot(tx - p.x, ty - p.y) - radius;
  const e = Math.exp(-ACCEL * t);
  const drift = (1 - e) / ACCEL;
  const cx = p.x + p.vx * drift;
  const cy = p.y + p.vy * drift;
  const reach = vMax * (t - drift) + radius;
  return Math.hypot(tx - cx, ty - cy) - reach;
}

function playerCanReach(p, tx, ty, radius, t, vMax = V_RUN) {
  return playerClearance(p, tx, ty, radius, t, vMax) <= 0;
}

function buildBallTraj(b, tMax = 2.6, step = 0.05) {
  const out = getOutInfo(b.x, b.y, b.vx, b.vy);
  const end = Math.min(tMax, out.tOut);
  const traj = [];
  for (let t = 0.05; t <= end + 1e-6; t += step) {
    const tt = Math.min(t, end);
    traj.push(ballAt(b, tt));
    if (tt >= end) break;
  }
  if (traj.length === 0) {
    traj.push(ballAt(b, 0));
  }
  return { traj, out };
}

function estimateTti(p, traj, out, radius = 0.85, vMax = V_RUN) {
  for (let i = 0; i < traj.length; i++) {
    const bp = traj[i];
    if (playerCanReach(p, bp.x, bp.y, radius, bp.t, vMax)) {
      return { t: bp.t, x: bp.x, y: bp.y, out: false };
    }
  }
  const last = traj[traj.length - 1];
  const d = Math.hypot(last.x - p.x, last.y - p.y);
  const extra = Math.max(0, d - radius) / vMax;
  return {
    t: last.t + extra + (Number.isFinite(out.tOut) && out.tOut <= 2.6 ? 0.5 : 0.0),
    x: last.x,
    y: last.y,
    out: Number.isFinite(out.tOut) && out.tOut <= 2.6,
  };
}

function minFoeTti(foes, traj, out, radius = 0.85) {
  let best = { t: 99, x: 0, y: 0, out: false, foe: foes[0] };
  for (let i = 0; i < foes.length; i++) {
    const r = estimateTti(foes[i], traj, out, radius, V_RUN);
    if (r.t < best.t) {
      best = { t: r.t, x: r.x, y: r.y, out: r.out, foe: foes[i] };
    }
  }
  return best;
}

function nextPlayerPos(p, mx, my, T, vMax) {
  const e = Math.exp(-ACCEL * T);
  const drift = (1 - e) / ACCEL;
  return {
    x: p.x + p.vx * drift + mx * vMax * (T - drift),
    y: p.y + p.vy * drift + my * vMax * (T - drift),
  };
}

function steerTo(me, tx, ty, arrive = false, vMax = V_RUN) {
  const dx = tx - me.x;
  const dy = ty - me.y;
  const d = Math.hypot(dx, dy);
  const speed = Math.hypot(me.vx, me.vy);
  if (arrive && d < 0.14 && speed < 0.6) return 0;

  const T = arrive ? 0.36 : 0.20;
  let bestMove = 0;
  let bestDist = Infinity;
  for (let m = 0; m < 9; m++) {
    const dir = DIRS[m];
    const np = nextPlayerPos(me, dir[0], dir[1], T, vMax);
    const nd = Math.hypot(tx - np.x, ty - np.y);
    if (nd < bestDist - 1e-6) {
      bestDist = nd;
      bestMove = m;
    }
  }
  return bestMove;
}

function isRestartState(p, b, foes) {
  const bSpd = Math.hypot(b.vx, b.vy);
  const pSpd = Math.hypot(p.vx, p.vy);
  if (bSpd > 0.08 || pSpd > 0.08) return false;
  const d = dist(p.x, p.y, b.x, b.y);
  if (d < 0.62 || d > 0.88) return false;
  if (Math.abs(b.x) < 9.0 && Math.abs(b.y) < 7.5) return false;
  for (let i = 0; i < foes.length; i++) {
    if (dist(foes[i].x, foes[i].y, b.x, b.y) < 3.8) return false;
  }
  return true;
}

function shouldDash(me, move, tx, ty, urgent) {
  if (!urgent || move === 0 || me.wait > 0.001) return false;
  const dir = DIRS[move];
  const dx = tx - me.x;
  const dy = ty - me.y;
  const dl = Math.hypot(dx, dy);
  if (dl < 0.2) return false;
  const align = (dir[0] * dx + dir[1] * dy) / dl;
  return align > 0.7;
}

function computeKick(me, b, move, speed) {
  let dx = b.x - me.x;
  let dy = b.y - me.y;
  let dl = Math.hypot(dx, dy);
  const ux = dl > 1e-6 ? dx / dl : 1;
  const uy = dl > 1e-6 ? dy / dl : 0;
  const dir = DIRS[move];
  let rx = ux + KICK_BIAS * dir[0];
  let ry = uy + KICK_BIAS * dir[1];
  const dotRawU = rx * ux + ry * uy;
  const dotMU = dir[0] * ux + dir[1] * uy;
  let clamped = false;
  if (dotRawU < 0) {
    clamped = true;
    rx -= dotRawU * ux;
    ry -= dotRawU * uy;
  }
  const rl = Math.hypot(rx, ry);
  const kx = rl > 1e-6 ? rx / rl : ux;
  const ky = rl > 1e-6 ? ry / rl : uy;
  return {
    bvx: speed * kx + VEL_CARRY * me.vx,
    bvy: speed * ky + VEL_CARRY * me.vy,
    dotRawU,
    dotMU,
    clamped,
    ux,
    uy,
  };
}

function evalBestKick(me, mate, foes, b, opts) {
  const { isRestart, isKickIn, isMateLocked, isDesperateDef, foeWithinPoke } = opts;
  const dMeBall = dist(me.x, me.y, b.x, b.y);
  let best = {
    score: -1e9,
    move: 0,
    kick: 0,
    isGoal: false,
    isCleanPass: false,
    passMargin: -9,
    minClearance: -9,
    receiveDistToGoal: 99,
  };

  for (let m = 0; m < 9; m++) {
    for (let kick = 1; kick <= 2; kick++) {
      if (foeWithinPoke && kick === 2) continue;
      const spd = foeWithinPoke ? KICK_POKE : kick === 2 ? KICK_HARD : KICK_SOFT;
      const ko = computeKick(me, b, m, spd);
      // Avoid relying on ambiguous backward clamping unless desperate
      if (ko.clamped || ko.dotRawU < 0.04) {
        if (!isDesperateDef && !foeWithinPoke) continue;
        if (ko.clamped) continue;
      }

      const shot = { x: b.x, y: b.y, vx: ko.bvx, vy: ko.bvy };
      const out = getOutInfo(shot.x, shot.y, shot.vx, shot.vy);

      let score = 0;
      let isGoal = false;
      let isCleanPass = false;
      let passMargin = -9;
      let minClearance = 9;
      let receiveDistToGoal = 99;

      // Never shoot straight into our own goal or cede a cheap corner
      if (out.kind === 'own') {
        score = -10000;
      } else if (out.kind === 'corner') {
        score = isDesperateDef ? -280 : -650;
      } else if (out.kind === 'goal' && !(isKickIn)) {
        isGoal = true;
        const tG = Math.max(0.01, out.tOut);
        const step = Math.max(0.04, tG / 14);
        let mateBlocks = false;
        for (let t = step; t <= tG + 1e-6; t += step) {
          const tt = Math.min(t, tG);
          const bp = ballAt(shot, tt);
          for (let i = 0; i < foes.length; i++) {
            const f = foes[i];
            const dashBonus = f.wait <= 0.05 && tt > 0.14 && tt < 0.72 ? 0.3 : 0;
            const c = playerClearance(f, bp.x, bp.y, 0.85 + dashBonus, tt, V_RUN);
            if (c < minClearance) minClearance = c;
          }
          if (!isMateLocked && dist(mate.x, mate.y, bp.x, bp.y) < 0.68 && tt > 0.08) {
            mateBlocks = true;
          }
          if (tt >= tG) break;
        }
        const postMargin = Math.max(0, GOAL_SAFE - Math.abs(out.yAt));
        const edgePenalty = Math.abs(out.yAt) > 2.58 ? (Math.abs(out.yAt) - 2.58) * 140 : 0;
        if (minClearance > 0.08 && !mateBlocks) {
          score = 1250 + Math.min(minClearance, 2.0) * 120 - tG * 25 + postMargin * 18 - edgePenalty;
        } else {
          score =
            620 +
            Math.max(-2.4, minClearance) * 200 -
            tG * 20 +
            postMargin * 12 -
            edgePenalty -
            (mateBlocks ? 190 : 0);
        }
        if (ko.dotMU < -0.15) score -= 20;
      } else {
        // Evaluate pass / through-ball / clearance / poke
        const tLimit = Math.min(out.tOut, 1.85);
        let tMate = 99;
        let tFoe = 99;
        let mateBp = null;
        let earlyBlock = 9;
        let tLast = 0;

        for (let t = 0.06; t <= tLimit + 1e-6; t += 0.06) {
          const tt = Math.min(t, tLimit);
          tLast = tt;
          const bp = ballAt(shot, tt);
          if (tt <= 0.30) {
            for (let i = 0; i < foes.length; i++) {
              const c = playerClearance(foes[i], bp.x, bp.y, 0.85, tt, V_RUN);
              if (c < earlyBlock) earlyBlock = c;
            }
          }
          if (tFoe > 90) {
            for (let i = 0; i < foes.length; i++) {
              if (playerCanReach(foes[i], bp.x, bp.y, 0.86, tt, V_RUN)) {
                tFoe = tt;
                break;
              }
            }
          }
          if (!isMateLocked && tMate > 90) {
            if (playerCanReach(mate, bp.x, bp.y, 0.82, tt, V_RUN)) {
              tMate = tt;
              mateBp = bp;
            }
          }
          if (tt >= tLimit) break;
        }

        // Clean pass to teammate inside the pitch
        if (!isMateLocked && mateBp && tMate < tFoe - 0.10 && tMate < out.tOut) {
          isCleanPass = true;
          passMargin = tFoe - tMate;
          const rx = mateBp.x;
          const ry = mateBp.y;
          receiveDistToGoal = dist(rx, ry, HALF_W, 0);
          const recSpd = Math.hypot(mateBp.vx, mateBp.vy);
          const nearEdge = Math.abs(ry) > 8.2 || rx > 13.5 || rx < -13.5;

          score = 190 + Math.min(passMargin, 1.2) * 165;
          score += rx * 4.8 + (20 - receiveDistToGoal) * 11.5;

          // Reward open sightline to goal from receiver spot
          if (rx > 2 && rx < 14.5 && Math.abs(ry) < 7.5) {
            let laneClear = 9;
            for (let i = 0; i < foes.length; i++) {
              const dl = distToSeg(foes[i].x, foes[i].y, rx, ry, HALF_W, 0);
              if (dl < laneClear) laneClear = dl;
            }
            if (laneClear > 1.2) score += Math.min(130, laneClear * 42);
          }

          if (nearEdge && recSpd > 10) score -= 55;
          if (recSpd <= 12.5) score += 16; // soft controllable pass bonus
          if (rx < -9 && Math.abs(ry) < 4.5) score -= 110;
          if (isRestart && rx < -11 && Math.abs(ry) < 5) score -= 90;
        } else {
          // Clearance / knock-on / poke into space
          const evalT = Math.min(tFoe < 90 ? tFoe : 1.45, Math.max(0.06, tLast || 0.06));
          const endBp = ballAt(shot, evalT);
          const advance = endBp.x - b.x;
          score = advance * 4.5 + endBp.x * 2.2;

          // Reward escaping danger in front of our goal
          if (b.x < -5 && endBp.x > -2) score += 65;
          if (endBp.x < -7 && Math.abs(endBp.y) < 4.5 && tFoe < 1.0) score -= 220;
          if (endBp.x < b.x - 1.0 && b.x < 4 && !isRestart) score -= 110;
          // Corner kick aiming inward toward penalty spot
          if (isRestart && b.x > 13 && Math.abs(b.y) > 7.5) {
            score = 80 - dist(endBp.x, endBp.y, 10.5, 0) * 14 + (tFoe - 0.5) * 60;
          }
          // Immediate poke away from opponent when stuck in 50/50
          if (foeWithinPoke) {
            score += (Math.abs(endBp.y) > Math.abs(b.y) ? 18 : 0) + (endBp.x > b.x ? 35 : -25);
          }
          // Prefer kicking around close blockers
          if (!foeWithinPoke && earlyBlock < -0.1) score -= 210;
          // Penalize kicking straight out of bounds
          if (out.kind === 'goalkick') score -= isRestart ? 400 : 185;
          if (out.kind === 'side') score -= isDesperateDef ? 35 : isRestart ? 450 : 135;
          if (out.kind === 'goal' && isKickIn) score -= 320;
        }
        if (ko.dotMU < -0.2) score -= 18;
      }

      if (foeWithinPoke && kick === 1 && !isGoal && dMeBall < 0.9) {
        score += 0.1;
      }

      if (score > best.score) {
        best = {
          score,
          move: m,
          kick,
          isGoal,
          isCleanPass,
          passMargin,
          minClearance,
          receiveDistToGoal,
        };
      }
    }
  }
  return best;
}

function chooseDribbleTarget(me, foes, b) {
  // Choose side of goal furthest from the nearest defender ahead
  let bestKeeper = null;
  let bestKx = -99;
  for (let i = 0; i < foes.length; i++) {
    if (foes[i].x > b.x + 0.5 && foes[i].x > bestKx) {
      bestKx = foes[i].x;
      bestKeeper = foes[i];
    }
  }
  let aimY = 0;
  if (bestKeeper) {
    // Steer slightly toward the open half of goal relative to keeper
    aimY = bestKeeper.y >= 0 ? -1.6 : 1.6;
  } else {
    aimY = clamp(-me.y * 0.25, -1.8, 1.8);
  }

  // Dodge sharply away from an oncoming nearby defender in front
  for (let i = 0; i < foes.length; i++) {
    const f = foes[i];
    const df = dist(me.x, me.y, f.x, f.y);
    if (df < 3.4 && f.x > me.x - 0.3) {
      const side = me.y >= f.y ? 1 : -1;
      // Avoid steering right into the sideline
      let targetY = f.y + side * 2.8;
      if (Math.abs(targetY) > 8.4) targetY = f.y - side * 2.8;
      const targetX = clamp(me.x + 5.0, -10, 15.2);
      return { x: targetX, y: clamp(targetY, -8.3, 8.3) };
    }
  }

  // Keep in bounds and push toward goal mouth
  let tx = me.x > 11 && Math.abs(me.y) < 2.3 ? 15.8 : clamp(me.x + 6.5, -10, 15.2);
  let ty = clamp(aimY, -8.2, 8.2);
  // If near sidelines, angle back inside
  if (Math.abs(b.y) > 7.8) {
    ty = clamp(b.y * 0.45, -4.5, 4.5);
    tx = clamp(me.x + 5.0, -10, 14.2);
  }
  // Never dribble backward into our own goal area
  if (tx < me.x + 1.5 && me.x < 12) tx = me.x + 3.0;
  return { x: tx, y: ty };
}

function pickApproachTarget(me, b, intercept, foeTti, myTti) {
  const ix = clamp(intercept.x, -14.2, 14.4);
  const iy = clamp(intercept.y, -9.2, 9.2);
  const dMeBall = dist(me.x, me.y, b.x, b.y);

  // Emergency shot coming right at our goal mouth -> intercept straight on path
  const out = getOutInfo(b.x, b.y, b.vx, b.vy);
  if (out.kind === 'own' && b.vx < -0.5 && out.tOut < 2.6) {
    return { x: clamp(ix, -14.5, 14.0), y: clamp(iy, -3.5, 3.5), urgent: dMeBall > 1.0 };
  }

  // In a tight defensive race, get straight to ball / goal-side edge
  if (foeTti < myTti + 0.25 && ix < 2.5) {
    const gdx = -HALF_W - ix;
    const gdy = 0 - iy;
    const gl = Math.hypot(gdx, gdy) || 1;
    return {
      x: clamp(ix + (gdx / gl) * 0.35, -14.4, 14.2),
      y: clamp(iy + (gdy / gl) * 0.35, -9.2, 9.2),
      urgent: dMeBall >= 3.0,
    };
  }

  // If already behind the ball (ready to hit right), attack the intercept point directly
  if (me.x <= ix - 0.1 || dMeBall > 4.2) {
    return { x: ix, y: iy, urgent: dMeBall >= 3.2 };
  }

  // Ahead of the ball and close: curve cleanly around it to the left (attacking) side
  let gx = HALF_W - ix;
  let gy = 0 - iy;
  const gl = Math.hypot(gx, gy) || 1;
  gx /= gl;
  gy /= gl;
  const bx = ix - gx * 0.72;
  const by = iy - gy * 0.72;

  const vmx = me.x - ix;
  const vmy = me.y - iy;
  const vbx = bx - ix;
  const vby = by - iy;
  if (vmx * vbx + vmy * vby < 0.05 && dMeBall < 2.4) {
    // Bypass above or below so we don't knock it toward our own goal
    let px = -gy;
    let py = gx;
    if (vmx * px + vmy * py < 0) {
      px = -px;
      py = -py;
    }
    let tx = ix + px * 1.05 - gx * 0.35;
    let ty = iy + py * 1.05 - gy * 0.35;
    if (Math.abs(ty) > 9.3) {
      ty = iy - py * 1.05 - gy * 0.35;
    }
    return { x: clamp(tx, -14.2, 14.2), y: clamp(ty, -9.2, 9.2), urgent: false };
  }

  return { x: clamp(bx, -14.2, 14.2), y: clamp(by, -9.2, 9.2), urgent: false };
}

function chooseRestartRecvSpot(me, b, foes) {
  let cands = [];
  if (b.x > 7) {
    // Corner or high attacking kick-in
    cands = [
      [10.8, -2.6], [10.8, 0], [10.8, 2.6],
      [8.2, -3.5], [8.2, 0], [8.2, 3.5],
      [5.5, -2.5], [5.5, 2.5],
    ];
  } else if (b.x > -3) {
    const opp = b.y >= 0 ? -1 : 1;
    cands = [
      [b.x + 5, opp * 4.5], [b.x + 6, 0], [b.x + 3, opp * 2.5],
      [b.x + 8, opp * 2.8], [b.x + 4, -opp * 3.0], [b.x + 7, opp * 5.2],
    ];
  } else {
    // Defensive kick-in or goal kick
    const x1 = clamp(b.x + 6.5, -9.5, 2);
    const x2 = clamp(b.x + 10.5, -6, 6);
    cands = [
      [x1, -6.0], [x1, -3.2], [x1, 3.2], [x1, 6.0],
      [x2, -5.0], [x2, 0], [x2, 5.0],
    ];
  }

  let best = { x: clamp(b.x + 6, -8, 10), y: b.y >= 0 ? -3.5 : 3.5 };
  let bestScore = -1e9;
  for (let i = 0; i < cands.length; i++) {
    const cx = clamp(cands[i][0], -12.0, 12.6);
    const cy = clamp(cands[i][1], -8.0, 8.0);
    if (dist(cx, cy, b.x, b.y) < 2.6) continue;
    let minFoe = 99;
    let laneClear = 99;
    for (let j = 0; j < foes.length; j++) {
      const fd = dist(foes[j].x, foes[j].y, cx, cy);
      if (fd < minFoe) minFoe = fd;
      const ld = distToSeg(foes[j].x, foes[j].y, b.x, b.y, cx, cy);
      if (ld < laneClear) laneClear = ld;
    }
    let sc = Math.min(minFoe, 6.0) * 14 + Math.min(laneClear, 4.5) * 18;
    sc += cx * 2.2 - dist(cx, cy, HALF_W, 0) * 1.4 - dist(me.x, me.y, cx, cy) * 2.0;
    if (sc > bestScore) {
      bestScore = sc;
      best = { x: cx, y: cy };
    }
  }
  return best;
}

function chooseSupportSpot(me, mate, foes, threat, adv) {
  // Check if an opponent is hanging back near midfield / our half
  let backFoe = null;
  for (let i = 0; i < foes.length; i++) {
    if (!backFoe || foes[i].x < backFoe.x) backFoe = foes[i];
  }
  const counterThreat = backFoe && backFoe.x < threat.x - 3.5 && backFoe.x < 3;

  // Defensive anchor / midfield cover
  if (threat.x <= -2.5 || adv < -0.10 || mate.x > threat.x + 1.4) {
    const gx = -HALF_W;
    const gy = 0;
    const vx = threat.x - gx;
    const vy = threat.y - gy;
    const vl = Math.hypot(vx, vy) || 1;
    let depth = clamp(2.0 + (threat.x + HALF_W) * 0.24, 1.8, 6.8);
    if (threat.x < -7) depth = Math.min(depth, 2.5);
    let tx = gx + (vx / vl) * depth;
    let ty = gy + (vy / vl) * depth;
    tx = clamp(tx, -14.1, -6.0);
    ty = clamp(ty, -2.75, 2.75);
    // Avoid overlapping our teammate if they dropped deep too
    if (dist(tx, ty, mate.x, mate.y) < 1.8) {
      ty = clamp(ty + (me.y >= mate.y ? 1.4 : -1.4), -3.0, 3.0);
    }
    return { x: tx, y: ty, urgent: threat.x < -4 && adv < -0.15 };
  }

  // Attacking support / square pass option
  const opp = threat.y >= 0 ? -1 : 1;
  let cands;
  if (threat.x > 4.0 && !counterThreat) {
    // Deep box / back-post tap-in positions
    cands = [
      [10.8, opp * 2.4],
      [9.2, opp * 3.0],
      [9.5, 0],
      [11.6, opp * 1.4],
      [7.2, opp * 3.8],
      [6.5, 0],
    ];
  } else {
    // Balanced diagonal support keeping rest defense
    const xBase = counterThreat
      ? clamp(Math.min(threat.x - 1.5, (threat.x + backFoe.x) * 0.5), -9.0, 3.5)
      : clamp(threat.x + 2.0, -5.0, 5.5);
    cands = [
      [xBase, opp * 4.4],
      [xBase + 1.5, opp * 2.4],
      [xBase - 2.0, opp * 1.8],
      [xBase - 3.5, 0],
      [xBase, 0],
    ];
  }

  let best = { x: clamp(threat.x - 4.0, -10.5, 4.0), y: opp * 2.5, urgent: false };
  let bestScore = -1e9;
  for (let i = 0; i < cands.length; i++) {
    const cx = clamp(cands[i][0], -12.0, 12.2);
    const cy = clamp(cands[i][1], -7.8, 7.8);
    if (dist(cx, cy, mate.x, mate.y) < 3.5) continue;
    let minFoe = 99;
    let laneClear = 99;
    for (let j = 0; j < foes.length; j++) {
      const fd = dist(foes[j].x, foes[j].y, cx, cy);
      if (fd < minFoe) minFoe = fd;
      const ld = distToSeg(foes[j].x, foes[j].y, threat.x, threat.y, cx, cy);
      if (ld < laneClear) laneClear = ld;
    }
    let sc = Math.min(minFoe, 5.5) * 10 + Math.min(laneClear, 4.0) * 12;
    sc += cx * 1.8 - dist(me.x, me.y, cx, cy) * 1.6;
    if (threat.x > 4 && !counterThreat) sc -= dist(cx, cy, HALF_W, 0) * 2.2;
    if (sc > bestScore) {
      bestScore = sc;
      best = { x: cx, y: cy, urgent: false };
    }
  }
  return best;
}

export default function play(s, memory) {
  const me = s.me;
  const mate = s.mate;
  const foes = s.foes;
  const b = s.ball;

  // Initialize per-player memory
  if (!memory.init) {
    memory.init = true;
    memory.prevBall = null;
    memory.prevChaserPos = null;
    memory.pendingRestart = null;
    memory.restartLock = null;
    memory.restartHold = 0;
    memory.kickCd = 0;
    memory.holdTicks = 0;
    memory.prevKickAttempt = false;
    memory.prevMeBallDist = 99;
  }

  // Decay kick cooldown estimate and detect kickoff / teleport
  if (memory.kickCd > 0) memory.kickCd = Math.max(0, memory.kickCd - DT);
  if (memory.prevBall) {
    const pred = ballAt(memory.prevBall, DT);
    const jump = dist(b.x, b.y, pred.x, pred.y);
    const dv = Math.hypot(b.vx - pred.vx, b.vy - pred.vy);
    if (jump > 2.5) {
      // Goal kickoff or restart teleport
      memory.prevChaserPos = null;
      memory.pendingRestart = null;
      memory.restartLock = null;
      memory.restartHold = 0;
      memory.kickCd = 0;
      memory.holdTicks = 0;
    } else {
      if (memory.prevKickAttempt && memory.prevMeBallDist <= KICK_RANGE + 0.04 && dv > 1.5) {
        memory.kickCd = 0.4;
      }
      if (memory.restartLock) {
        memory.restartLock.ticks += 1;
        // Identify locked player and check if anyone else touched the ball
        const dMeL = dist(me.x, me.y, memory.restartLock.px, memory.restartLock.py);
        const dMateL = dist(mate.x, mate.y, memory.restartLock.px, memory.restartLock.py);
        const lockedIsMe = dMeL <= dMateL;
        const lockedP = lockedIsMe ? me : mate;
        const otherP = lockedIsMe ? mate : me;
        memory.restartLock.px = lockedP.x;
        memory.restartLock.py = lockedP.y;

        let touchedByOther = dist(otherP.x, otherP.y, b.x, b.y) <= 0.94;
        for (let i = 0; i < foes.length; i++) {
          if (dist(foes[i].x, foes[i].y, b.x, b.y) <= 0.94) touchedByOther = true;
        }
        if (memory.restartLock.ticks >= 2 && dv > 1.2) touchedByOther = true;
        if (touchedByOther || memory.restartLock.ticks > 35) {
          memory.restartLock = null;
        }
      }
    }
  }

  // Canonical symmetric ordering of our two players (zero communication)
  const swap = mate.x < me.x || (mate.x === me.x && mate.y < me.y);
  const p0 = swap ? mate : me;
  const p1 = swap ? me : mate;
  const p0IsMe = !swap;

  // Track restarts symmetrically
  const p0Restart = isRestartState(p0, b, foes);
  const p1Restart = isRestartState(p1, b, foes);
  if (p0Restart || p1Restart) {
    const taker = p0Restart ? p0 : p1;
    memory.pendingRestart = { px: taker.x, py: taker.y, bx: b.x, by: b.y };
  } else if (memory.pendingRestart) {
    const pr = memory.pendingRestart;
    const moved = dist(b.x, b.y, pr.bx, pr.by) > 0.1 || Math.hypot(b.vx, b.vy) > 0.35;
    if (moved) {
      const d0 = dist(p0.x, p0.y, pr.px, pr.py);
      const d1 = dist(p1.x, p1.y, pr.px, pr.py);
      const lp = d0 <= d1 ? p0 : p1;
      memory.restartLock = { px: lp.x, py: lp.y, ticks: 0 };
      memory.pendingRestart = null;
    } else if (Math.hypot(b.vx, b.vy) > 0.08) {
      memory.pendingRestart = null;
    }
  }

  const iTakeRestart = p0IsMe ? p0Restart : p1Restart;
  const mateTakesRestart = p0IsMe ? p1Restart : p0Restart;
  let foeTakesRestart = false;
  let restartFoe = null;
  if (!iTakeRestart && !mateTakesRestart) {
    for (let i = 0; i < foes.length; i++) {
      if (isRestartState(foes[i], b, [me, mate])) {
        foeTakesRestart = true;
        restartFoe = foes[i];
        break;
      }
    }
  }

  let isMeLocked = false;
  let isMateLocked = false;
  if (memory.restartLock) {
    const dMeL = dist(me.x, me.y, memory.restartLock.px, memory.restartLock.py);
    const dMateL = dist(mate.x, mate.y, memory.restartLock.px, memory.restartLock.py);
    isMeLocked = dMeL <= dMateL;
    isMateLocked = !isMeLocked;
  }

  const dMeBall = dist(me.x, me.y, b.x, b.y);
  memory.holdTicks = dMeBall <= KICK_RANGE ? memory.holdTicks + 1 : 0;

  let move = 0;
  let kick = 0;

  // --- BRANCH 1: Our own restart (taker) ---
  if (iTakeRestart) {
    memory.restartHold += 1;
    const isKickIn = Math.abs(b.y) > 8.8 && b.x > -14.2 && b.x < 14.2;
    const res = evalBestKick(me, mate, foes, b, {
      isRestart: true,
      isKickIn,
      isMateLocked: false,
      isDesperateDef: false,
      foeWithinPoke: false,
    });
    const goodPassNow = res.isCleanPass && res.passMargin >= 0.30 && memory.restartHold >= 3;
    const forceKick = memory.restartHold >= 27;
    if (goodPassNow || forceKick || (memory.restartHold >= 18 && res.score > 140)) {
      move = res.move;
      kick = res.kick;
      memory.restartHold = 0;
    } else {
      move = 0;
      kick = 0;
    }
  }
  // --- BRANCH 2: Our teammate is taking a restart (get open!) ---
  else if (mateTakesRestart) {
    memory.restartHold = 0;
    const spot = chooseRestartRecvSpot(me, b, foes);
    move = steerTo(me, spot.x, spot.y, true, V_RUN);
    const urgent = dist(me.x, me.y, spot.x, spot.y) > 2.6 && Math.hypot(me.vx, me.vy) < 3.2;
    if (shouldDash(me, move, spot.x, spot.y, urgent)) kick = 3;
  }
  // --- BRANCH 3: Opponent restart (must keep >= 5 m away) ---
  else if (foeTakesRestart) {
    memory.restartHold = 0;
    const d0G = dist(p0.x, p0.y, -HALF_W, 0);
    const d1G = dist(p1.x, p1.y, -HALF_W, 0);
    const iAmDef = p0IsMe ? d0G <= d1G : d1G < d0G;
    if (iAmDef) {
      let tx, ty;
      if (b.x < -12 && Math.abs(b.y) > 7.5) {
        tx = -13.3;
        ty = b.y >= 0 ? 1.5 : -1.5;
      } else {
        const vx = b.x - -HALF_W;
        const vy = b.y;
        const vl = Math.hypot(vx, vy) || 1;
        const r = clamp(dist(b.x, b.y, -HALF_W, 0) * 0.45, 2.0, 7.0);
        tx = -HALF_W + (vx / vl) * r;
        ty = (vy / vl) * r;
      }
      // Guarantee >= 5.35 m away from ball
      if (dist(tx, ty, b.x, b.y) < 5.35) {
        const ax = -HALF_W - b.x;
        const ay = 0 - b.y;
        const al = Math.hypot(ax, ay) || 1;
        tx = b.x + (ax / al) * 5.45;
        ty = b.y + (ay / al) * 5.45;
      }
      move = steerTo(me, clamp(tx, -14.1, -2.0), clamp(ty, -8.5, 8.5), true, V_RUN);
    } else {
      const otherFoe = foes[0] === restartFoe && foes.length > 1 ? foes[1] : foes[0];
      let tx = otherFoe.x;
      let ty = otherFoe.y;
      if (dist(tx, ty, b.x, b.y) < 5.4) {
        const bx = (otherFoe.x + -HALF_W) * 0.5 - b.x;
        const by = otherFoe.y * 0.5 - b.y;
        const bl = Math.hypot(bx, by) || 1;
        tx = b.x + (bx / bl) * 5.5;
        ty = b.y + (by / bl) * 5.5;
      } else {
        const lx = otherFoe.x - b.x;
        const ly = otherFoe.y - b.y;
        const ll = Math.hypot(lx, ly) || 1;
        const stay = Math.max(5.45, Math.min(ll - 1.0, 7.5));
        tx = b.x + (lx / ll) * stay;
        ty = b.y + (ly / ll) * stay;
      }
      move = steerTo(me, clamp(tx, -14.0, 12.0), clamp(ty, -8.5, 8.5), true, V_RUN);
    }
  }
  // --- BRANCH 4: Open play ---
  else {
    memory.restartHold = 0;
    const { traj, out } = buildBallTraj(b, 2.6, 0.05);
    const tti0 = estimateTti(p0, traj, out, 0.85, V_RUN);
    const tti1 = estimateTti(p1, traj, out, 0.85, V_RUN);
    const fTtiObj = minFoeTti(foes, traj, out, 0.85);
    const foeTti = fTtiObj.t;

    // Symmetric role cost with hysteresis and restart-lock compliance
    let cost0 = tti0.t;
    let cost1 = tti1.t;
    if (p0.x > tti0.x + 0.6 && b.x < 11) cost0 += 0.32;
    if (p1.x > tti1.x + 0.6 && b.x < 11) cost1 += 0.32;
    if (memory.prevChaserPos) {
      const dh0 = dist(p0.x, p0.y, memory.prevChaserPos.x, memory.prevChaserPos.y);
      const dh1 = dist(p1.x, p1.y, memory.prevChaserPos.x, memory.prevChaserPos.y);
      if (dh0 + 0.05 < dh1) cost0 -= 0.18;
      else if (dh1 + 0.05 < dh0) cost1 -= 0.18;
    }
    const p0Locked = p0IsMe ? isMeLocked : isMateLocked;
    const p1Locked = p0IsMe ? isMateLocked : isMeLocked;
    if (p0Locked) cost0 += 100;
    if (p1Locked) cost1 += 100;

    // Emergency shot blocker: whoever intercepts an incoming shot fastest defends goal line
    const incomingShot = out.kind === 'own' && b.vx < -1.0 && out.tOut < 2.4;
    if (incomingShot) {
      cost0 = tti0.t + (p0Locked ? 100 : 0);
      cost1 = tti1.t + (p1Locked ? 100 : 0);
    }

    const chaserIs0 = cost0 <= cost1;
    const chaserP = chaserIs0 ? p0 : p1;
    memory.prevChaserPos = {
      x: chaserP.x + chaserP.vx * DT,
      y: chaserP.y + chaserP.vy * DT,
    };

    const iAmChaser = chaserIs0 ? p0IsMe : !p0IsMe;
    const myTti = p0IsMe ? tti0 : tti1;
    const mateTti = p0IsMe ? tti1 : tti0;

    if (isMeLocked) {
      // Recently took restart: stay off ball and drop into cover
      const threat = myTti.t <= foeTti ? mateTti : fTtiObj;
      const spot = chooseSupportSpot(me, mate, foes, threat, foeTti - mateTti.t);
      let tx = spot.x;
      let ty = spot.y;
      if (dMeBall < 1.5) {
        const ax = me.x - b.x;
        const ay = me.y - b.y;
        const al = Math.hypot(ax, ay) || 1;
        tx = b.x + (ax / al) * 2.2;
        ty = b.y + (ay / al) * 2.2;
      }
      move = steerTo(me, clamp(tx, -14.1, 13.0), clamp(ty, -8.5, 8.5), true, V_RUN);
      kick = 0;
    } else if (iAmChaser) {
      if (dMeBall <= KICK_RANGE) {
        // On-ball decision: shoot / pass / clear / poke vs dribble
        let foeWithinPoke = false;
        let minFoeBall = 99;
        for (let i = 0; i < foes.length; i++) {
          const fd = dist(foes[i].x, foes[i].y, b.x, b.y);
          if (fd < minFoeBall) minFoeBall = fd;
          if (fd <= KICK_RANGE && fd < dMeBall + 0.01) foeWithinPoke = true;
        }
        const postDashLocked = me.wait > 4.5;
        const isDesperateDef = b.x < -6.5 && (minFoeBall < 2.8 || foeTti < 0.45);
        const pressured = foeWithinPoke || minFoeBall < 2.3 || foeTti < 0.42 || isDesperateDef;

        const bestK = evalBestKick(me, mate, foes, b, {
          isRestart: false,
          isKickIn: false,
          isMateLocked,
          isDesperateDef,
          foeWithinPoke,
        });

        let shouldKick = false;
        if (!postDashLocked && bestK.kick > 0) {
          if (bestK.isGoal && bestK.minClearance > 0.04) {
            shouldKick = true;
          } else if (bestK.isGoal && (pressured || (b.x > 6.5 && bestK.minClearance > -0.35))) {
            shouldKick = true;
          } else if (
            bestK.isCleanPass &&
            bestK.passMargin > 0.25 &&
            bestK.score > 335 &&
            bestK.receiveDistToGoal < dist(me.x, me.y, HALF_W, 0) - 2.0
          ) {
            shouldKick = true;
          } else if (foeWithinPoke && bestK.score > -70) {
            shouldKick = true;
          } else if (isDesperateDef && bestK.score > -180) {
            shouldKick = true;
          } else if (pressured && bestK.score > 15) {
            shouldKick = true;
          }
        }

        if (shouldKick) {
          move = bestK.move;
          kick = bestK.kick;
        } else {
          const dTarget = chooseDribbleTarget(me, foes, b);
          move = steerTo(me, dTarget.x, dTarget.y, false, V_DRIBBLE);
          kick = 0;
        }
      } else {
        // Off-ball chasing / intercepting / wrapping around ball
        const app = pickApproachTarget(me, b, myTti, foeTti, myTti.t);
        move = steerTo(me, app.x, app.y, false, V_RUN);
        const speedAlong =
          DIRS[move][0] * me.vx + DIRS[move][1] * me.vy;
        const tightRace = foeTti < myTti.t + 0.55 && myTti.t < 2.2;
        const emergencySave = incomingShot && dMeBall > 0.95;
        const kickOffOrTurn = dMeBall >= 3.2 && (speedAlong < 3.1 || tightRace || b.x < -3);
        if (shouldDash(me, move, app.x, app.y, emergencySave || kickOffOrTurn)) {
          kick = 3;
        }
      }
    } else {
      // Second Man: anchor defense or attacking support slot
      const adv = foeTti - mateTti.t;
      const threat = adv >= -0.05 ? mateTti : fTtiObj;
      // Only take over emergency shot line if ball passes teammate toward net
      if (incomingShot && b.x < 2 && playerCanReach(me, out.xAt, out.yAt, 0.85, out.tOut + 0.1, V_RUN)) {
        const tgt = pickApproachTarget(me, b, myTti, foeTti, myTti.t);
        move = steerTo(me, tgt.x, tgt.y, false, V_RUN);
        if (shouldDash(me, move, tgt.x, tgt.y, dMeBall > 1.0)) kick = 3;
      } else {
        const spot = chooseSupportSpot(me, mate, foes, threat, adv);
        move = steerTo(me, spot.x, spot.y, true, V_RUN);
        const dSpot = dist(me.x, me.y, spot.x, spot.y);
        const speedAlong = DIRS[move][0] * me.vx + DIRS[move][1] * me.vy;
        const urgentRec = spot.urgent && dSpot > 2.2 && speedAlong < 3.4;
        if (shouldDash(me, move, spot.x, spot.y, urgentRec)) kick = 3;
      }
    }
  }

  // Persist frame state
  memory.prevBall = { x: b.x, y: b.y, vx: b.vx, vy: b.vy };
  memory.prevMeBallDist = dMeBall;
  memory.prevKickAttempt = kick === 1 || kick === 2;

  move = move >= 0 && move <= 8 ? move | 0 : 0;
  kick = kick >= 0 && kick <= 3 ? kick | 0 : 0;
  return { move, kick };
}
