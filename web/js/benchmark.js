/** The benchmark page: short challenges for people, and a ranking of teams that language models wrote. All numbers come from scripts/benchmark.mjs. */

import { animal } from "./animals.js";
import { Arena, Match, TEAM } from "./arena.js";
import { CHALLENGES, seats, TRIES, Try } from "./challenges.js";
import { Coded } from "./coded.js";
import { load } from "./players.js";
import { track } from "./track.js";
import { $, calm, COLOURS, h, keys, whole } from "./ui.js";

const [site, bench] = await Promise.all(["data/site.json", "data/benchmark.json"].map((file) => fetch(file).then((r) => r.json())));
site.ais.find((a) => a.kind === "final").kind = "newest";
const by = Object.fromEntries(site.ais.map((a) => [a.name, a])), best = bench.challenges.names[0], solved = bench.challenges.solved;
const ranked = [...bench.teams].sort((a, b) => b.elo - a.elo);
/** Every model once: of a model that wrote several teams, the middle one, neither its luckiest nor its unluckiest. */
const teams = [...new Set(ranked.map((t) => t.name))].map((name) => ranked.filter((t) => t.name === name)).map((own) => own[own.length >> 1]).sort((a, b) => b.elo - a.elo);
const percent = (v) => `${Math.round(100 * v)}%`;

// --- your results, kept on this device -----------------------------------------------------------------------------------

const KEY = "twovstwo challenges";
let mine = {};
try { mine = JSON.parse(localStorage.getItem(KEY)) ?? {}; } catch { /* private window: the results last until the page closes */ }
if (mine.code !== bench.code) mine = { code: bench.code }; // other rules, so another test
const yours = (key = now.key, against = now.against) => mine[`${key} ${against}`];
function keep(won) {
  const had = yours() ?? { won: 0, tries: 0 };
  mine[`${now.key} ${now.against}`] = { won: had.won + won, tries: had.tries + 1 };
  try { localStorage.setItem(KEY, JSON.stringify(mine)); } catch { /* as above */ }
}

// --- the pitch -----------------------------------------------------------------------------------------------------------

const now = { view: location.hash === "#teams" ? "teams" : "challenges", key: "two", against: bench.challenges.against[0], team: teams[0], rival: null };
let serial = 0, round = null, demo = 0;

const arena = new Arena({
  score(score) { if (now.view === "teams") $("middle").replaceChildren(h("output", { class: "score" }, `${score[0]} : ${score[1]}`)); },
  clock(left) { $("clock").textContent = Math.ceil(left / 10); $("timeline").style.setProperty("--gone", 1 - left / (arena.match?.limit ?? 600)); },
  thought() {},
  pick() {},
  over(match) {
    const turn = serial, next = (ms, go) => setTimeout(() => turn === serial && go(), ms);
    if (!match.short) return next(2600, watchTeam);
    if (!round) return next(1300, showChallenge);
    round.done.push(match.won);
    keep(match.won);
    dots();
    arena.say(match.challenge.win === "stop" ? (match.won ? "Stopped" : "Goal") : match.won ? "Goal" : "Missed", 900);
    next(1100, round.done.length < TRIES ? nextTry : finish);
  },
});

function sides(a, b, name) {
  const side = (id, text, picture, colour) => { $(id).style.setProperty("--mark", colour); $(id).replaceChildren(picture ? animal(picture) : "", h("span", {}, text)); };
  side("sideA", a, name, TEAM[0]);
  side("sideB", b, b, "#8f8b7f");
}
const both = (name) => Promise.all([load(by[name], 0), load(by[name], 1)]);
const seed = () => crypto.getRandomValues(new Uint32Array(1))[0];

/** Runs `go` unless something else was started while the networks were loading. */
async function when(ready, go) {
  const turn = ++serial;
  try { const found = await ready; if (turn === serial) go(...found); } catch (problem) { $("call").classList.add("note"); $("call").textContent = `${problem.message} Check your connection and reload the page.`; }
}

/** Without a person: the strongest AI takes the chosen challenge, over and over. */
function showChallenge() {
  round = null;
  when(Promise.all([both(best), both(now.against)]), (mates, rivals) => {
    sides(best, now.against, best);
    $("middle").replaceChildren();
    const match = new Try({ challenge: now.key, seed: seed(), minds: seats(demo, mates.at(demo++ % 2), mates, rivals) });
    arena.start({ mode: "watch", match });
    arena.paused = false;
  });
}

function dots() {
  const { done } = round;
  $("middle").replaceChildren(h("span", { class: "tries", role: "img", "aria-label": `${done.filter(Boolean).length} of ${done.length}` }, Array.from({ length: TRIES }, (_, n) => h("i", { class: done[n] === undefined ? "" : done[n] ? "won" : "lost" }))));
}
function nextTry() {
  when(Promise.all([both(best), both(now.against)]), (mates, rivals) => {
    const n = round.done.length, { call } = CHALLENGES[now.key];
    arena.start({ mode: "solo", call, match: new Try({ challenge: now.key, human: true, seed: seed(), minds: seats(n, null, mates, rivals) }) });
    $("pitch").focus({ preventScroll: true });
  });
}
function begin() {
  const go = () => {
    round = { done: [] };
    track("challenge", { key: now.key, them: now.against });
    document.body.classList.add("playing");
    $("result").hidden = true;
    $("leave").hidden = false;
    $("touch").hidden = !matchMedia("(pointer: coarse)").matches;
    $("keysBar").replaceChildren(...keys("solo", "quick"));
    sides(CHALLENGES[now.key].who.includes(1) ? `You and ${best}` : "You", now.against);
    dots();
    scrollTo({ top: 0, behavior: "instant" });
    nextTry();
  };
  if (!document.body.classList.contains("playing") && document.startViewTransition && !calm.matches) document.startViewTransition(go); else go();
}
function finish() {
  const won = round.done.filter(Boolean).length;
  track("challenge end", { key: now.key, them: now.against, won });
  arena.stop();
  const again = h("button", { type: "button", class: "go", onclick: begin }, "Play again");
  $("result").replaceChildren(h("h2", {}, `${won} of ${TRIES}`), compare(won / TRIES), h("div", { class: "choices" }, again, h("button", { type: "button", class: "small", onclick: leave }, "Leave")));
  $("result").hidden = false;
  setTimeout(() => { if (!$("result").hidden) again.focus({ preventScroll: true }); }, 900); // later, or a kick with Space would press it
}
function leave() {
  arena.stop();
  document.body.classList.remove("playing");
  for (const id of ["result", "leave", "touch"]) $(id).hidden = true;
  show();
}

/** The chosen team against the chosen AI, or against the one with the nearest Elo. */
function watchTeam() {
  const { team } = now, rival = now.rival ?? nearest(team);
  when(Promise.all([import(`./teams/${team.file}`), both(rival)]), (code, [a, b]) => {
    sides(team.name, rival);
    arena.start({ mode: "watch", match: new Match({ mode: "watch", rules: "quick", seed: seed(), minds: [new Coded(code.default), new Coded(code.default), a, b] }) });
    arena.paused = false;
  });
}
const nearest = (team) => Object.keys(team.against).reduce((a, b) => (Math.abs(by[b].elo - team.elo) < Math.abs(by[a].elo - team.elo) ? b : a));

// --- the lists -------------------------------------------------------------------------------------------------------------

/** You next to the AIs, in the challenge that is chosen. */
function compare(value, tries) {
  const list = Object.entries(solved[now.key][now.against]).map(([name, v]) => ({ name, v }));
  if (value !== undefined) list.push({ name: "You", v: value, you: true });
  list.sort((a, b) => b.v - a.v || (b.you ? 1 : 0) - (a.you ? 1 : 0));
  return h("table", { class: "ranking" }, h("tbody", {}, list.map(({ name, v, you }) => h("tr", { style: { "--mark": you ? "var(--orange)" : "var(--ink)" } },
    h("td", { class: "name" }, h("div", {}, you ? h("i", { class: "dot" }) : animal(name), name)), h("td", {}, h("div", { class: "bar" }, h("i", { style: { "--share": v } }), h("b", {}, percent(v)), you && tries && h("span", { class: "quiet" }, `${tries} tries`)))))));
}

function challenges() {
  const rows = Object.entries(CHALLENGES).map(([key, { name }]) => {
    const own = yours(key);
    return h("label", {}, h("input", { type: "radio", name: "key", value: key, checked: key === now.key }), h("span", {}, name, h("b", {}, own ? percent(own.won / own.tries) : "–"), h("b", {}, percent(solved[key][now.against][best]))));
  });
  const chips = bench.challenges.against.map((name) => h("button", { type: "button", "aria-pressed": String(name === now.against), onclick: () => { now.against = name; show(); $("panel").querySelector(".chips [aria-pressed=true]").focus(); } }, name));
  $("panel").replaceChildren(h("fieldset", { class: "tests" }, h("legend", { class: "unseen" }, "Challenge"), h("div", {}, h("span"), h("b", {}, "You"), h("b", {}, best)), rows),
    h("div", { class: "against" }, "Against", h("div", { class: "chips", role: "group", "aria-label": "Against" }, chips)), h("button", { type: "submit", class: "go" }, "Play"),
    h("div", { class: "keys" }, matchMedia("(pointer: coarse)").matches ? [] : keys("solo", "quick")));
  below();
}
function below() {
  const own = yours();
  $("below").replaceChildren(h("div", { class: "head" }, h("h2", {}, CHALLENGES[now.key].name)), compare(own && own.won / own.tries, own?.tries));
}

function ranking() {
  const task = async (e) => {
    const button = e.currentTarget;
    track("copy task");
    try { await navigator.clipboard.writeText(await fetch("js/teams/task.txt").then((r) => r.text())); button.textContent = "Copied"; } catch { button.textContent = "Could not copy"; }
    setTimeout(() => { button.textContent = "Copy the task"; }, 1800);
  };
  $("panel").replaceChildren(h("p", {}, "Every model gets the same task."), h("button", { type: "button", class: "go", onclick: task }, "Copy the task"),
    h("p", { class: "links" }, h("a", { href: "js/teams/task.txt" }, "Read the task"), h("a", { href: `js/teams/${now.team.file}` }, `${now.team.name}'s code`)));

  const known = [...new Set([best, ...teams.flatMap((t) => Object.keys(t.against))])].map((name) => by[name]);
  const list = [...teams.map((t) => ({ ...t, team: t })), ...known].sort((a, b) => b.elo - a.elo), most = list[0].elo;
  const see = (row) => { track("watch team", { name: row.name }); if (row.team) Object.assign(now, { team: row.team, rival: null }); else now.rival = row.name; show(); $("stage").scrollIntoView({ block: "nearest" }); };
  $("below").replaceChildren(h("table", { class: "ranking" }, h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Team"), h("th", { scope: "col" }, "Elo"), h("th", { class: "act" }, h("span", { class: "unseen" }, "Watch")))),
    h("tbody", {}, list.map((row) => h("tr", { class: row.team ? "marked" : "", style: { "--mark": row.team ? "var(--orange)" : COLOURS[row.kind === "newest" ? "final" : row.kind] } },
      h("td", { class: "name" }, h("div", {}, row.team ? h("i", { class: "dot" }) : animal(row.name), row.name)),
      h("td", {}, h("div", { class: "bar" }, h("i", { style: { "--share": Math.max(0, row.elo) / most } }), h("b", {}, whole(row.elo), row.team && h("span", { class: "plus" }, ` ± ${row.margin}`)))),
      h("td", { class: "act" }, h("button", { type: "button", class: "small", "aria-label": `Watch ${row.team ? row.name : `${now.team.name} against ${row.name}`}`, onclick: () => see(row) }, "Watch")))))));
}

function show() {
  const people = now.view === "challenges";
  $("setup").elements.view.value = now.view;
  $("title").textContent = people ? "Take their test." : "Which AI model writes the best team?";
  $("keysBar").replaceChildren();
  if (people) { challenges(); showChallenge(); } else { ranking(); watchTeam(); }
}

$("setup").addEventListener("change", (e) => {
  if (e.target.name === "view") { now.view = e.target.value; if (now.view === "teams") track("teams"); history.replaceState(null, "", now.view === "teams" ? "#teams" : location.pathname); show(); }
  else if (e.target.name === "key") { now.key = e.target.value; below(); showChallenge(); }
});
$("setup").addEventListener("submit", (e) => { e.preventDefault(); if (now.view === "challenges") begin(); });
$("leave").addEventListener("click", leave);
addEventListener("keydown", (e) => { if (e.key === "Escape" && document.body.classList.contains("playing")) leave(); });
show();
