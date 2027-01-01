/** The browser's side of tests/test_web.py: node tests/web_check.mjs FOLDER, or node tests/web_check.mjs keys, or benchmark, or replay */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Game, RULES, SEES } from "../web/js/game.js";
import { Bot, Net } from "../web/js/players.js";

if (process.argv[2] === "keys") { console.log(JSON.stringify(await keys())); process.exit(); }
if (process.argv[2] === "benchmark") { console.log(JSON.stringify(await benchmark())); process.exit(); }
if (process.argv[2] === "replay") { console.log(JSON.stringify(await replay())); process.exit(); }
const folder = process.argv[2], job = JSON.parse(readFileSync(join(folder, "job.json"), "utf8"));
const floats = (name) => { const b = readFileSync(join(folder, name)); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
const size = Object.values(job.fields).reduce((a, b) => a + b, 0);

function read(row) {
  const s = {};
  let at = 0;
  for (const [name, n] of Object.entries(job.fields)) { s[name] = Array.from(row.subarray(at, at + n)); at += n; }
  return s;
}
const pairs = (v) => v.reduce((out, x, n) => (n % 2 ? out.at(-1).push(x) : out.push([x]), out), []);

function put(game, s) {
  Object.assign(game, {
    ball: s.ball, ballVel: s.ball_vel, pos: pairs(s.pos), vel: pairs(s.vel), score: s.score, used: s.used[0], touch: s.touch[0], holder: s.holder[0], near: s.near,
    rest: s.rest, quick: s.quick, piece: s.piece[0], wait: s.wait[0], taker: s.taker[0], passer: s.passer[0], passAge: s.pass_age[0], passStart: s.pass_start,
    passRestart: s.pass_restart[0], passSpoiled: s.pass_spoiled[0], lastFrom: s.last_from[0], lastTo: s.last_to[0], lastAge: s.last_age[0], chain: s.chain[0], cover: s.cover,
    stats: [s.stats.slice(0, s.stats.length / 2), s.stats.slice(s.stats.length / 2)],
  });
}
const take = (g) => ({
  ball: g.ball, ball_vel: g.ballVel, pos: g.pos.flat(), vel: g.vel.flat(), score: g.score, used: [g.used], goal: [g.goal], over: [+g.over], out: [g.out], touch: [g.touch],
  holder: [g.holder], near: g.near, rest: g.rest, quick: g.quick, piece: [g.piece], wait: [g.wait], taker: [g.taker], passer: [g.passer], pass_age: [g.passAge],
  pass_start: g.passStart, pass_restart: [g.passRestart], pass_spoiled: [g.passSpoiled], last_from: [g.lastFrom], last_to: [g.lastTo], last_age: [g.lastAge],
  chain: [g.chain], cover: g.cover, stats: [...g.stats[0], ...g.stats[1]],
});
// The start after a goal is drawn at random, and times that no longer mean anything may differ.
const AFTER_GOAL = ["score", "goal", "over", "stats"];

if (job.kind === "steps") {
  const states = floats("states.bin"), acts = floats("acts.bin"), g = new Game(RULES[job.rules]);
  const found = { steps: 0, different: 0, goals: 0, restarts: 0, fields: {}, examples: [] };
  for (let t = 0; t < job.steps; t++) for (let m = 0; m < job.matches; m++) {
    const row = (n) => read(states.subarray((n * job.matches + m) * size, (n * job.matches + m + 1) * size)), before = row(t), after = row(t + 1);
    const act = acts.subarray((t * job.matches + m) * 9, (t * job.matches + m + 1) * 9);
    put(g, before);
    g.step(Array.from(act.subarray(0, 4)), Array.from(act.subarray(4, 8)), 2, act[8] === 1);
    const mine = take(g), bad = [];
    for (const name of after.over[0] ? AFTER_GOAL : Object.keys(job.fields)) {
      const near = name.endsWith("vel") ? 2e-3 : 5e-4;
      if (after[name].some((v, n) => !(Math.abs(v - mine[name][n]) <= near + 1e-6 * Math.abs(v)))) bad.push(name);
    }
    found.steps++;
    found.goals += after.over[0];
    found.restarts += after.out[0] > 0;
    if (bad.length) {
      found.different++;
      for (const b of bad) found.fields[b] = (found.fields[b] ?? 0) + 1;
      if (found.examples.length < 3) found.examples.push({ t, m, field: bad[0], want: after[bad[0]], mine: Array.from(mine[bad[0]]) });
    }
  }
  console.log(JSON.stringify(found));
} else {
  const states = floats("states.bin"), seen = floats("seen.bin"), want = floats("want.bin"), g = new Game(RULES.quick);
  const found = { players: 0, different: 0, seen_off: 0, worst: 0 };
  const file = job.shape && readFileSync(job.file);
  const mind = job.shape ? new Net(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength), job.shape, 1) : new Bot();
  const wide = want.length / (job.matches * 4);
  for (let m = 0; m < job.matches; m++) {
    put(g, read(states.subarray(m * size, (m + 1) * size)));
    for (let k = 0; k < 4; k++) {
      const n = m * 4 + k, theirs = seen.subarray(n * SEES, (n + 1) * SEES), mine = g.see(k), wish = want.subarray(n * wide, (n + 1) * wide);
      theirs.forEach((v, i) => { found.seen_off = Math.max(found.seen_off, Math.abs(v - mine[i])); });
      const act = job.shape ? null : mind.act(theirs), got = act ? [act.move, act.kick] : mind.run(theirs)[3];
      const off = Math.max(...wish.map((v, i) => Math.abs(v - got[i])));
      found.worst = Math.max(found.worst, off);
      found.players++;
      if (off > 2e-3) found.different++;
    }
  }
  console.log(JSON.stringify(found));
}

/** What a person's key presses turn into. Everything else stands still. */
async function keys() {
  globalThis.matchMedia = () => ({ matches: false });
  const { Match } = await import("../web/js/arena.js"), still = { act: () => ({ move: 0, kick: 0, mind: {} }) };
  const make = (mode, rules) => new Match({ mode, minds: [still, still, still, still], rules, seed: 1 });
  const parked = { mine: [-14, 9], theirs: [14, 9] }, no = { x: 0, y: 0, kick: 0 };
  const put = (g, pos, ball) => Object.assign(g, { pos, vel: pos.map(() => [0, 0]), ball, ballVel: [0, 0], piece: 0, rest: [0, 0, 0, 0], quick: [0, 0, 0, 0], holder: 0 });
  const quick = (rules, nearAfter, hold) => { // how many quick moves come from the key, with the wait for the next one always over
    const m = make("solo", rules);
    for (let t = 0; t < 40; t++) {
      put(m.game, [[0, 0], parked.mine, [t >= nearAfter ? 1.6 : 6, 0], parked.theirs], [0, 0.75]);
      m.tick([{ x: 0, y: 1, kick: hold || t === nearAfter ? 3 : 0 }]);
    }
    return m.bursts[0];
  };
  const far = make("solo", "quick"); // the ball far away
  put(far.game, [[0, 0], parked.mine, [9, -8], parked.theirs], [5, 5]);
  far.tick([{ x: 1, y: 0, kick: 3 }]);
  const wait = [...far.game.quick];
  for (let t = 0; t < 300; t++) far.tick([{ x: 1, y: 0, kick: 3 }]);
  const went = (mode, n, key) => { // which way each person's right is
    const m = make(mode, "quick"), who = m.humans[n], from = [...m.game.pos[who]];
    for (let t = 0; t < 20; t++) m.tick(m.humans.map((_, i) => (i === n ? key : no)));
    return m.game.pos[who].map((v, i) => Math.round((v - from[i]) * 10) / 10);
  };
  return {
    timed: { classic: quick("classic", 0, true), held: quick("quick", 0, true), tapped: quick("quick", 20, false), late: quick("quick", 20, true) },
    wait, heldFor6s: far.bursts, ready: far.game.quick[0],
    right: [went("solo", 0, { ...no, x: 1 }), went("versus", 1, { ...no, x: 1 })], up: [went("coop", 1, { ...no, y: 1 }), went("versus", 1, { ...no, y: 1 })],
  };
}

/** The challenges and the players that follow written code. */
async function benchmark() {
  globalThis.matchMedia = () => ({ matches: false });
  const { CHALLENGES, seats, Try } = await import("../web/js/challenges.js"), { Coded, readable } = await import("../web/js/coded.js"), still = { act: () => ({ move: 0, kick: 0, mind: null }) };
  const ai = (name) => JSON.parse(readFileSync(new URL("../web/data/site.json", import.meta.url), "utf8")).ais.find((a) => a.name === name);
  const nets = ({ nets, chance }) => nets.map(({ file, shape }) => { const b = readFileSync(new URL(`../web/data/nets/${file}`, import.meta.url)); return new Net(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), shape, chance); });
  const mates = nets(ai("Hydra")), rivals = nets(ai("Panther"));
  const found = { still: {}, longest: {}, parked: 0, off: 0, seconds: {} };
  for (const [key, { seconds }] of Object.entries(CHALLENGES)) {
    let won = 0, longest = 0;
    for (let n = 0; n < 60; n++) { // the person does nothing, the others play as on the page
      const t = new Try({ challenge: key, seed: n, minds: seats(n, still, mates, rivals) }), at = t.game.pos.map((p) => [...p]);
      let steps = 0;
      while (!t.over) {
        t.tick([]); steps++;
        if (!t.over) for (const k of t.absent) found.parked = Math.max(found.parked, Math.hypot(t.game.pos[k][0] - at[k][0], t.game.pos[k][1] - at[k][1]));
      }
      won += t.won; longest = Math.max(longest, steps * 0.02);
    }
    found.still[key] = won / 60; found.longest[key] = longest; found.seconds[key] = seconds;
  }
  const g = new Game(RULES.quick, 7); // what written code sees has to be the pitch, for both teams
  for (let t = 0; t < 300; t++) {
    g.step([1 + t % 8, 3, 5, 1 + (t >> 2) % 8], [t % 4, 2, 1, 3]);
    for (let k = 0; k < 4; k++) {
      const s = readable(g.see(k)), way = k < 2 ? 1 : -1, foes = [0, 1, 2, 3].filter((j) => j >> 1 !== k >> 1).sort((a, b) => g.gap(a) - g.gap(b));
      const check = (p, [x, y], [vx, vy]) => { found.off = Math.max(found.off, Math.abs(p.x - way * x), Math.abs(p.y - way * y), Math.abs(p.vx - way * vx), Math.abs(p.vy - way * vy)); };
      check(s.me, g.pos[k], g.vel[k]); check(s.mate, g.pos[k ^ 1], g.vel[k ^ 1]); check(s.ball, g.ball, g.ballVel);
      foes.forEach((j, n) => { check(s.foes[n], g.pos[j], g.vel[j]); found.off = Math.max(found.off, Math.abs(s.foes[n].wait - g.quick[j])); });
    }
  }
  const act = (play) => { const c = new Coded(play), { move, kick } = c.act(g.see(0)); return [move, kick, c.failed]; };
  found.wrong = [act(() => { throw new Error("no"); }), act(() => ({ move: 12, kick: 7 })), act(() => undefined), act(() => ({ move: 3, kick: 2 }))];
  return found;
}

/** Whole matches with somebody at the keys, and the same matches as they are kept. */
async function replay() {
  globalThis.matchMedia = () => ({ matches: false });
  const { Match } = await import("../web/js/arena.js"), { Film, Replay } = await import("../web/js/replay.js"), bot = new Bot();
  const found = { off: 0, goals: 0, outs: 0, bursts: 0, steps: [], wrong: 0, size: 0 };
  const apart = (a, b) => { [a.ball, ...a.pos].forEach((p, n) => p.forEach((v, i) => { found.off = Math.max(found.off, Math.abs(v - [b.ball, ...b.pos][n][i])); })); };
  for (let seed = 1; seed <= 12; seed++) {
    const real = new Match({ mode: "solo", minds: [bot, bot, bot, bot], rules: "quick", seed, film: new Film() }), steps = [];
    while (!real.over) {
      const t = steps.length, seen = real.tick([{ x: (t >> 6) % 3 - 1, y: (t >> 7) % 3 - 1, kick: (t >> 4) % 4 }]);
      steps.push({ seen, ball: [...real.game.ball], pos: real.game.pos.map((p) => [...p]), score: [...real.game.score], left: real.left, piece: real.piece });
    }
    const text = real.film.text(), kept = new Replay(text, { mode: "solo", rules: "quick" });
    found.size = text.length;
    let n = 0, fresh = false;
    while (!kept.over) {
      const want = steps[n++], seen = kept.tick();
      if (!want.seen.goal) apart(kept.game, want); // after a goal the next moment stands in for the kick-off
      else apart(seen.goal.from, want.seen.goal.from);
      if (!fresh) apart(seen.before, want.seen.before);
      fresh = Boolean(want.seen.goal);
      found.goals += fresh; found.outs += Boolean(want.seen.out); found.bursts += want.seen.burst > 0;
      found.wrong += String([seen.goal?.team, seen.out?.kind, seen.struck, seen.burst, kept.game.score, kept.left, kept.piece]) !== String([want.seen.goal?.team, want.seen.out?.kind, want.seen.struck, want.seen.burst, want.score, want.left, want.piece]);
    }
    found.steps.push(n - steps.length);
  }
  return found;
}
