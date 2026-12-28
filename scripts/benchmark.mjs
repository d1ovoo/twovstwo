/**
 * Fills web/data/benchmark.json for the benchmark page. It plays the browser's own game on the processor, so it needs no graphics card.
 *
 *   node scripts/benchmark.mjs challenges [TRIES]   how often the AIs solve each challenge, in the place where a person plays
 *   node scripts/benchmark.mjs teams [MATCHES]      an Elo for every team in web/js/teams, from matches against AIs whose Elo is known
 *   node scripts/benchmark.mjs add                  the same, but only for teams without a result yet
 *   node scripts/benchmark.mjs check [MATCHES]      the same for Turtle and Rabbit, whose Elo we know: is the measurement right?
 *
 * Run `challenges` and `teams` after scripts/site.py whenever there is a new AI.
 */

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { isMainThread, parentPort, Worker } from "node:worker_threads";

globalThis.matchMedia ??= () => ({ matches: false });
const WEB = new URL("../web/", import.meta.url), OUT = new URL("data/benchmark.json", WEB);
const read = (path) => JSON.parse(readFileSync(new URL(path, WEB), "utf8"));
const { CHALLENGES, seats, Try } = await import("../web/js/challenges.js");
const { Match } = await import("../web/js/arena.js"), { Bot, Net } = await import("../web/js/players.js"), { Coded } = await import("../web/js/coded.js");

const WORKERS = 6, SCALE = Math.log(10) / 400;
const AGAINST = ["Panther", "newest"], SHOWN = ["newest", "Griffin", "Rhino", "Rabbit"]; // challenges: the two opponents, and who takes the test
const RIVALS = ["Snail", "Turtle", "Duck", "Rabbit", "Lynx", "Viper", "Bear", "Shark", "Panther"]; // for teams: spread over the lower ladder
const site = read("data/site.json"), real = (name) => (name === "newest" ? site.ais[0].name : name), nets = new Map();

function players(name) {
  if (!nets.has(name)) {
    const ai = site.ais.find((a) => a.name === name);
    nets.set(name, ai.nets.length ? ai.nets.map(({ file, shape }) => { const b = readFileSync(new URL(`data/nets/${file}`, WEB)); return new Net(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), shape, ai.chance); }) : [new Bot()]);
  }
  return nets.get(name);
}

const jobs = {
  challenge({ challenge, against, name, from, to }) {
    const mine = players(name), mates = players(site.ais[0].name), rivals = players(against);
    let won = 0;
    for (let n = from; n < to; n++) {
      const t = new Try({ challenge, seed: 50_000 + n, minds: seats(n, mine.at((n >> 1) % mine.length), mates, rivals) });
      while (!t.over) t.tick([]);
      won += t.won;
    }
    return { won, tries: to - from };
  },
  async match({ team, rival, from, to }) {
    const play = team.file && (await import(new URL(`js/teams/${team.file}`, WEB))).default, theirs = players(rival), result = { games: [0, 0, 0], goals: [0, 0], failed: 0 };
    for (let n = from; n < to; n++) {
      const us = team.file ? [new Coded(play), new Coded(play)] : [0, 1].map(() => players(team.name).at(n % 2 ? -1 : 0)), them = theirs.at(n % 2 ? 0 : -1);
      const m = new Match({ mode: "watch", rules: "quick", seed: 90_000 + n, minds: n % 4 < 2 ? [...us, them, them] : [them, them, ...us] });
      while (!m.over) m.tick([]);
      const [a, b] = n % 4 < 2 ? m.game.score : [...m.game.score].reverse();
      result.games[a > b ? 0 : a === b ? 1 : 2]++;
      result.goals[0] += a; result.goals[1] += b;
      for (const p of us) result.failed += p.failed ?? 0;
    }
    return result;
  },
};

if (!isMainThread) {
  parentPort.on("message", async ({ n, kind, job }) => parentPort.postMessage({ n, found: await jobs[kind](job) }));
} else {
  const [what, count] = process.argv.slice(2), started = Date.now();
  const save = (part) => writeFileSync(OUT, `${JSON.stringify({ ...(existsSync(OUT) ? read("data/benchmark.json") : {}), code: site.code, ...part })}\n`);
  if (what === "challenges") save({ challenges: await challenges(Number(count ?? 1000)) });
  else if (what === "teams") save({ teams: await rate(read("js/teams/teams.json"), Number(count ?? 120)) });
  else if (what === "add") {
    const { code, teams: old } = read("data/benchmark.json");
    if (code !== site.code) throw new Error("The game has changed since the last ratings, so rate every team: node scripts/benchmark.mjs teams");
    const listed = read("js/teams/teams.json"), had = (team) => old.find((t) => t.file === team.file);
    const fresh = await rate(listed.filter((t) => !had(t)), 120);
    save({ teams: listed.map((t) => ({ ...(had(t) ?? fresh.find((f) => f.file === t.file)), ...t })) });
  }
  else if (what === "check") await rate([{ name: "Turtle" }, { name: "Rabbit" }], Number(count ?? 120));
  else { console.log(readFileSync(new URL(import.meta.url), "utf8").split("*/")[0]); process.exit(1); }
  console.log(`${((Date.now() - started) / 1000).toFixed(0)} s`);
  process.exit();
}

/** Spreads the jobs over several threads and returns the results in the same order. */
function spread(kind, list) {
  return new Promise((done, failed) => {
    const found = Array(list.length);
    let next = 0, open = list.length;
    for (let w = 0; w < Math.min(WORKERS, list.length); w++) {
      const worker = new Worker(new URL(import.meta.url)), give = () => { if (next < list.length) worker.postMessage({ n: next, kind, job: list[next++] }); else worker.terminate(); };
      worker.on("message", (r) => { found[r.n] = r.found; if (--open === 0) done(found); give(); });
      worker.on("error", failed);
      give();
    }
  });
}
/** The same work in pieces, so that no thread is left with a long one at the end. */
function pieces(all, size) { return Array.from({ length: Math.ceil(all / size) }, (_, n) => ({ from: n * size, to: Math.min(all, (n + 1) * size) })); }

async function challenges(tries) {
  const list = Object.keys(CHALLENGES).flatMap((challenge) => AGAINST.map(real).flatMap((against) => SHOWN.map(real).flatMap((name) => pieces(tries, 100).map((p) => ({ challenge, against, name, ...p })))));
  const found = await spread("challenge", list), out = { tries, against: AGAINST.map(real), names: SHOWN.map(real), solved: {} };
  list.forEach(({ challenge, against, name }, n) => {
    const row = ((out.solved[challenge] ??= {})[against] ??= {});
    row[name] = (row[name] ?? 0) + found[n].won / tries;
  });
  for (const [key, by] of Object.entries(out.solved)) for (const [against, row] of Object.entries(by)) {
    for (const name in row) row[name] = Math.round(1000 * row[name]) / 1000;
    console.log(CHALLENGES[key].name.padEnd(18), `against ${against}`.padEnd(17), Object.entries(row).map(([name, v]) => `${name} ${(100 * v).toFixed(0)}%`.padEnd(14)).join(""));
  }
  return out;
}

/** The most likely Elo against opponents with a known one, as `fit` in scripts/elo.py finds it, and the range that holds it with 95% probability. */
function elo(rows) {
  const slope = (r) => rows.reduce((sum, { games: [w, d, l], elo: e }) => sum + (w + d / 2 + 0.5) - (w + d + l + 1) / (1 + Math.exp((e - r) * SCALE)), 0);
  let low = -2000, high = 6000;
  while (high - low > 0.1) { const mid = (low + high) / 2; if (slope(mid) > 0) low = mid; else high = mid; }
  const sure = rows.reduce((sum, { games: [w, d, l], elo: e }) => { const p = 1 / (1 + Math.exp((e - low) * SCALE)); return sum + (w + d + l + 1) * p * (1 - p); }, 0) * SCALE ** 2;
  return { elo: Math.round(low), margin: Math.ceil(1.96 / Math.sqrt(sure)) };
}

async function rate(teams, matches) {
  const list = teams.flatMap((team) => RIVALS.filter((r) => r !== team.name).flatMap((rival) => pieces(matches, 20).map((p) => ({ team, rival, ...p }))));
  const found = await spread("match", list);
  return teams.map((team) => {
    const against = {};
    let failed = 0;
    list.forEach((job, n) => {
      if (job.team !== team) return;
      const row = (against[job.rival] ??= { games: [0, 0, 0], goals: [0, 0] });
      found[n].games.forEach((v, i) => { row.games[i] += v; });
      found[n].goals.forEach((v, i) => { row.goals[i] += v; });
      failed += found[n].failed;
    });
    const rating = elo(Object.entries(against).map(([name, { games }]) => ({ games, elo: site.ais.find((a) => a.name === name).elo })));
    console.log(`\n${team.name}${team.file ? ` (${team.file})` : ""}: Elo ${rating.elo}, give or take ${rating.margin}${failed ? `, ${failed} decisions failed` : ""}`);
    for (const [name, { games, goals }] of Object.entries(against)) console.log(`  against ${name.padEnd(8)} won ${games[0]} drew ${games[1]} lost ${games[2]}, goals ${goals.map((g) => (g / matches).toFixed(1)).join(" : ")}`);
    return { ...team, ...rating, matches, failed, against: Object.fromEntries(Object.entries(against).map(([name, { games }]) => [name, games])) };
  });
}
