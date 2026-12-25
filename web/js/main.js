import { animal } from "./animals.js";
import { Arena, TEAM } from "./arena.js";
import { Brain } from "./brain.js";
import { coach, duels, ladder, training } from "./numbers.js";
import { Bot, Net } from "./players.js";
import { keepMatch, loadMatches, rival, you } from "./rating.js";
import { $, calm, COLOURS, h, whole } from "./ui.js";

const data = await fetch("data/site.json").then((r) => r.json());
await loadMatches();
data.ais.find((a) => a.kind === "final").kind = "newest"; // the strongest of the current rules is the latest one
const by = Object.fromEntries(data.ais.map((a) => [a.name, a])), me = () => you(data);

// --- networks, loaded when they are first needed -------------------------------------------------------------------------

const loaded = new Map();
function mind(name, side) {
  const ai = by[name], file = ai.nets.at(side ? -1 : 0); // trained twice: one plays for orange and the other for black, so nobody meets an exact copy
  if (!file) return new Bot();
  if (!loaded.has(file.file)) {
    const net = fetch(`data/nets/${file.file}`).then((r) => { if (!r.ok) throw new Error(`${name} could not be loaded.`); return r.arrayBuffer(); }).then((b) => new Net(b, file.shape, ai.chance));
    net.catch(() => loaded.delete(file.file));
    loaded.set(file.file, net);
  }
  return loaded.get(file.file);
}

// --- choosing who plays ----------------------------------------------------------------------------------------------------

const chosen = { us: data.ais[0].name, them: data.ais[1].name }; // what the next match will be
let active = "them", showing = null;
const mode = () => new FormData($("setup")).get("mode");
const picked = () => { if (mode() !== "ranked") return { ...chosen }; const r = rival(data); return { us: r, them: r }; };

function person() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 18 14"); svg.setAttribute("shape-rendering", "crispEdges"); svg.setAttribute("aria-hidden", "true"); svg.classList.add("person");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", "M7 0h4v4h-4zM5 5h8v5h-8zM6 10h2v4h-2zM10 10h2v4h-2z");
  svg.append(path);
  return svg;
}

const KEYS = {
  one: [[["KeyW", "W"], ["KeyA", "A"], ["KeyS", "S"], ["KeyD", "D"], "Run"], [["KeyF", "F"], "Soft"], [["KeyG", "G"], "Hard"], [["KeyH", "H"], "Quick"]],
  two: [[["ArrowUp", "↑"], ["ArrowLeft", "←"], ["ArrowDown", "↓"], ["ArrowRight", "→"], "Run"], [["KeyK", "K"], "Soft"], [["KeyL", "L"], "Hard"], [["KeyJ", "J"], "Quick"]],
};
function keys(how, rules) {
  const list = (set) => set.filter((k) => rules === "quick" || k.at(-1) !== "Quick").map((k) => h("span", {}, k.slice(0, -1).map(([code, text]) => h("kbd", { "data-key": code }, text)), h("b", {}, k.at(-1))));
  if (how === "watch") return [];
  if (["solo", "ranked"].includes(how)) return [h("div", {}, list(KEYS.one.map((k) => (k.at(-1) === "Hard" ? [["Space", "Space"], ...k] : k))))];
  return [h("div", {}, "Player 1", list(KEYS.one)), h("div", {}, "Player 2", list(KEYS.two))];
}

function choices() {
  const how = mode(), now = picked(), rated = how === "ranked", rules = $("rules").value;
  const ai = (name, side) => h("span", { style: { "--mark": TEAM[side] } }, animal(name), name), human = (text, side) => h("span", { style: { "--mark": TEAM[side] } }, person(), text);
  const us = { solo: [human("You", 0), ai(now.us, 0)], ranked: [human("You", 0), ai(now.us, 0)], coop: [human("Player 1", 0), human("Player 2", 0)], versus: [human("Player 1", 0), ai(now.us, 0)], watch: [ai(now.us, 0), ai(now.us, 0)] }[how];
  const them = how === "versus" ? [human("Player 2", 1), ai(now.them, 1)] : [ai(now.them, 1), ai(now.them, 1)];
  if (how === "coop") active = "them";
  const team = (id, inside, open) => (open ? h("button", { type: "button", class: "team", "aria-pressed": String(active === id), "aria-label": `Change ${id === "us" ? "the orange" : "the black"} AI, now ${now[id]}`, onclick: () => { active = id; choices(); } }, inside) : h("div", { class: "team" }, inside));
  $("lineup").replaceChildren(team("us", us, !rated && how !== "coop"), h("span", {}, "v"), team("them", them, !rated));
  $("picker").hidden = rated;
  for (const b of $("picker").children) { b.setAttribute("aria-checked", String(b.dataset.name === chosen[active])); b.tabIndex = b.dataset.name === chosen[active] ? 0 : -1; }
  $("rank").hidden = !rated;
  if (rated) {
    const r = me();
    $("rank").replaceChildren(h("span", { class: "quiet" }, "Your Elo"), h("strong", {}, r ? whole(r.rating) : "None yet"), h("span", { class: "quiet" }, !r ? "Play to get one" : r.high - r.low > 1200 ? "It settles after a few matches" : `Probably ${whole(r.low)} to ${whole(r.high)}`));
    $("rules").value = "quick";
  }
  $("rules").parentElement.hidden = rated;
  $("keysSetup").replaceChildren(...(matchMedia("(pointer: coarse)").matches ? [] : keys(how, rules)));
  $("start").textContent = how === "watch" ? "Watch" : "Play";
}

for (const ai of data.ais) {
  $("picker").append(h("button", {
    type: "button", role: "radio", "data-name": ai.name, style: { "--mark": COLOURS[ai.kind] }, onclick: () => { chosen[active] = ai.name; choices(); },
    onkeydown: (e) => {
      const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key], all = [...$("picker").children];
      if (step) { e.preventDefault(); const next = all[(all.indexOf(e.currentTarget) + step + all.length) % all.length]; next.click(); next.focus(); }
    },
  }, animal(ai.name), ai.name, h("small", {}, whole(ai.elo))));
}
$("setup").addEventListener("change", choices);

// --- the match on the page ---------------------------------------------------------------------------------------------------

const brain = new Brain();
const LIVE = [["possession", "Possession", (v) => `${Math.round(v)}%`], ["shots", "Shots"], ["passes", "Passes"], ["cut", "Passes cut out"], ["bursts", "Quick moves"]];
function compare(stats) {
  return LIVE.map(([key, name, text = String]) => {
    const [a, b] = stats[key];
    return h("div", { class: "versus" }, h("span", {}, text(a)), h("span", {}, name), h("span", {}, text(b)), h("div", {}, h("i", { hidden: !a, style: { "--mark": TEAM[0], "flex-grow": a } }), h("i", { hidden: !b, style: { "--mark": TEAM[1], "flex-grow": b } })));
  });
}
const rowsNow = compare({ possession: [50, 50], shots: [0, 0], passes: [0, 0], cut: [0, 0], bursts: [0, 0] });
$("liveRows").append(...rowsNow);
function updateLive(stats) {
  LIVE.forEach(([key, , text = String], n) => {
    const row = rowsNow[n].children, bars = row[3].children;
    [0, 1].forEach((t) => { row[2 * t].textContent = text(stats[key][t]); bars[t].style.flexGrow = stats[key][t]; bars[t].hidden = !stats[key][t]; });
  });
}

let minds = [], serial = 0;
const arena = new Arena({
  score(score, scorer) {
    $("score").textContent = `${score[0]} : ${score[1]}`;
    if (scorer !== undefined) { $("score").classList.remove("bump"); void $("score").offsetWidth; $("score").classList.add("bump"); }
  },
  clock(left) {
    $("clock").textContent = Math.ceil(left / 10);
    $("timeline").style.setProperty("--gone", 1 - left / 600);
    if (left % 5 === 0 && arena.match && !arena.playing) updateLive(arena.match.stats());
  },
  thought(k, thought) {
    const net = minds[k], name = k > 1 ? showing.them : showing.us;
    if (brain.title !== name) { brain.title = name; $("brainName").textContent = `Inside ${name}`; }
    const has = Boolean(net.layers);
    $("net").hidden = !has; $("noNet").hidden = has;
    if (has) brain.show(k, thought, net); else $("noNet").textContent = `${name} follows a script. It has no network.`;
  },
  pick(k) { follow(k); },
  over(match) {
    if (match.mode === "watch") { const mine = serial; return void setTimeout(() => mine === serial && begin("watch", showing, showing.rules), 2600); }
    finish(match);
  },
});

function follow(k) {
  arena.follow = k;
  for (const b of $("who").children) b.setAttribute("aria-pressed", String(b.dataset.k === String(k ?? "")));
}
$("who").append(h("button", { type: "button", "data-k": "", "aria-pressed": "true", onclick: () => follow(null) }, "At the ball"),
  ...[0, 1, 2, 3].map((k) => h("button", { type: "button", "data-k": k, "aria-pressed": "false", "aria-label": `${k > 1 ? "Black" : "Orange"} player ${k % 2 + 1}`, style: { "--mark": TEAM[k >> 1] }, onclick: () => follow(k) }, h("i"))));

function sides(how, { us, them }) {
  const label = { solo: `You and ${us}`, ranked: `You and ${us}`, coop: "Players 1 and 2", versus: `Player 1 and ${us}`, watch: us }[how];
  const side = (id, name, text, colour) => { $(id).style.setProperty("--mark", colour); $(id).replaceChildren(name ? animal(name) : "", h("span", {}, text)); };
  side("sideA", how === "coop" ? null : us, label, TEAM[0]);
  side("sideB", them, how === "versus" ? `Player 2 and ${them}` : them, "#8f8b7f");
}

async function begin(how, pair, rules) {
  const mine = ++serial;
  try {
    const [a, b] = await Promise.all([mind(pair.us, 0), mind(pair.them, 1)]);
    if (mine !== serial) return;
    minds = [a, a, b, b];
    showing = { ...pair, rules };
    $("result").hidden = true;
    follow(null);
    const go = () => {
      const play = how !== "watch";
      document.body.classList.toggle("playing", play);
      $("leave").hidden = !play;
      $("touch").hidden = !play || !matchMedia("(pointer: coarse)").matches || ["coop", "versus"].includes(how);
      $("keysBar").replaceChildren(...keys(how, rules));
      sides(how, pair);
      if (play) scrollTo({ top: 0, behavior: "instant" });
      arena.speed = play ? 1 : Number(document.querySelector("#speed [aria-pressed=true]").dataset.speed);
      arena.start({ mode: how, minds, rules, seed: crypto.getRandomValues(new Uint32Array(1))[0] });
      $("pause").textContent = arena.paused ? "Resume" : "Pause";
      if (play) $("pitch").focus({ preventScroll: true });
    };
    const changes = document.body.classList.contains("playing") !== (how !== "watch");
    if (changes && document.startViewTransition && !calm.matches) document.startViewTransition(go); else go();
  } catch (problem) { $("call").classList.add("note"); $("call").textContent = `${problem.message} Check your connection and press ${$("start").textContent}.`; }
}

function leave() {
  arena.stop();
  begin("watch", { us: chosen.us, them: chosen.them }, $("rules").value);
  choices();
  refresh();
}

function finish(match) {
  const [a, b] = match.game.score, how = match.mode, alone = ["solo", "ranked"].includes(how), pair = showing;
  if (alone) {
    const now = new Date(), pad = (v) => String(v).padStart(2, "0");
    keepMatch({ when: `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())} ${pad(now.getHours())}:${pad(now.getMinutes())}`, mode: "with_ai", yellow: pair.us, blue: pair.them,
      rules: pair.rules === "quick" ? "dribbling" : "original", ...(pair.rules === "quick" ? { code: data.code, with: pair.us, against: pair.them, ranked: how === "ranked" } : {}), score: [a, b] });
  }
  const title = a === b ? "Draw" : a > b ? (alone ? "You win" : how === "coop" ? "You both win" : "Player 1 wins") : how === "versus" ? "Player 2 wins" : `${pair.them} wins`;
  const r = alone && pair.rules === "quick" ? me() : null;
  const again = h("button", { type: "button", class: "go", onclick: () => begin(how, how === "ranked" ? picked() : pair, pair.rules) }, how === "ranked" ? "Next match" : "Play again");
  $("result").replaceChildren(h("h2", {}, `${title}, ${a} : ${b}`), h("div", {}, compare(match.stats())),
    r && h("p", {}, r.high - r.low > 1200 ? `Your Elo is ${whole(r.rating)} for now. It settles after a few matches.` : `Your Elo is ${whole(r.rating)}, probably ${whole(r.low)} to ${whole(r.high)}.`),
    h("div", { class: "choices" }, again, h("button", { type: "button", class: "small", onclick: leave }, "Leave")));
  $("result").hidden = false;
  setTimeout(() => { if (!$("result").hidden) again.focus({ preventScroll: true }); }, 900); // later, or a kick with Space would press it
}

$("setup").addEventListener("submit", (e) => { e.preventDefault(); begin(mode(), picked(), $("rules").value); if (mode() === "watch") $("stage").scrollIntoView({ block: "nearest" }); });
$("leave").addEventListener("click", leave);
addEventListener("keydown", (e) => { if (e.key === "Escape" && document.body.classList.contains("playing")) leave(); });
$("pause").addEventListener("click", () => { arena.paused = !arena.paused; $("pause").textContent = arena.paused ? "Resume" : "Pause"; });
$("speed").addEventListener("click", (e) => {
  const speed = e.target.dataset.speed;
  if (!speed) return;
  arena.speed = Number(speed);
  for (const b of $("speed").children) b.setAttribute("aria-pressed", String(b === e.target));
});

/** From anywhere on the page: show these two playing. */
function watch(a, b = a) {
  Object.assign(chosen, { us: a, them: b });
  $("setup").elements.mode.value = "watch";
  choices();
  begin("watch", { us: a, them: b }, "quick");
  $("play").scrollIntoView();
}
function play(name) {
  Object.assign(chosen, { us: data.ais[0].name, them: name });
  $("setup").elements.mode.value = "solo";
  $("rules").value = "quick";
  choices();
  begin("solo", picked(), "quick");
}

const refresh = ladder(data, me, play);
training(data, watch);
duels(data, watch);
coach(data);
$("parade").append(...data.ais.map((ai) => h("button", { type: "button", "aria-label": `Watch ${ai.name}`, title: ai.name, style: { "--mark": COLOURS[ai.kind] }, onclick: () => watch(ai.name) }, animal(ai.name))));
choices();
begin("watch", { ...chosen }, "quick");
document.fonts.ready.then(() => brain.resize());
