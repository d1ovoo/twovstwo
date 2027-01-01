/** The private page with the visits. It opens with the key in the link (stats.html#key), which this device then remembers. */

import { animal } from "./animals.js";
import { Arena, TEAM } from "./arena.js";
import { CHALLENGES } from "./challenges.js";
import { Replay } from "./replay.js";
import { call, OWN } from "./track.js";
import { $, h, noTip, tip, whole } from "./ui.js";

const KEY = "twovstwo stats key", box = $("stats");
const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private window */ } } };
let key = decodeURIComponent(location.hash.slice(1)) || store.get(KEY), days = 30, turn = 0;
history.replaceState(null, "", location.pathname); // so that the key is not on screen

const regions = new Intl.DisplayNames("en", { type: "region" });
const country = (code) => { try { return code && !["XX", "T1"].includes(code) ? regions.of(code) : "Unknown"; } catch { return "Unknown"; } };
const time = (s) => (s < 60 ? `${Math.floor(s)}s` : s < 3600 ? `${Math.floor(s / 60)}m ${Math.floor(s % 60)}s` : `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`);
const date = (day) => new Date(`${day}T12:00`).toLocaleDateString("en", { day: "numeric", month: "short" });
const count = (n, one, many = `${one}s`) => `${whole(n)} ${n === 1 ? one : many}`;
const MODES = { solo: "Solo", ranked: "Ranked", coop: "Co-op", versus: "Versus" };
const DID = { play: "Played a match", watch: "Chose a match to watch", challenge: "Took a challenge", teams: "Opened the AI model ranking", "watch team": "Watched an AI model's team", "copy task": "Copied the task", github: "Opened GitHub",
  "section ladder": "Scrolled to the ladder", "section training": "Scrolled to training", "section duels": "Scrolled to duels" };
const challenge = (id) => (Object.hasOwn(CHALLENGES, id) ? CHALLENGES[id].name : String(id));
const say = (map, id) => (Object.hasOwn(map, id) ? map[id] : String(id));

const low = (text) => text[0].toLowerCase() + text.slice(1);

/** One thing somebody did, in words. */
function words({ name, data: d }) {
  switch (name) {
    case "play": return `${say(MODES, d.mode)} v ${d.them}`;
    case "end": return `${d.result} ${d.score}`;
    case "watch": return `watched ${d.us} v ${d.them}`;
    case "challenge": return `${challenge(d.key)} v ${d.them}`;
    case "challenge end": return `${d.won} of 10`;
    case "section": return low(say(DID, `section ${d.id}`));
    case "watch team": return `watched ${d.name}`;
    default: return low(say(DID, name));
  }
}

function list(title, rows, name = (r) => r.name, more = [], unit = "Visits") {
  const most = Math.max(1, ...rows.map((r) => r.n));
  return h("section", {}, h("h2", {}, title), !rows.length ? h("p", { class: "quiet" }, "Nothing yet") : h("table", { class: "list" },
    h("thead", {}, h("tr", {}, h("th", { scope: "col" }, h("span", { class: "unseen" }, title)), h("th", { scope: "col" }, unit), more.map(([head]) => h("th", { scope: "col" }, head)))),
    h("tbody", {}, rows.map((r) => h("tr", {}, h("td", { style: { "--share": r.n / most } }, name(r)), h("td", {}, whole(r.n)), more.map(([, value]) => h("td", {}, value(r))))))));
}

const when = (at) => new Date(at).toLocaleString("en", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23" });

// --- a kept win on the pitch ---------------------------------------------------------------------------------------------

let arena = null, again = null;
function pauseText() { $("pause").textContent = arena.match?.over ? "Again" : arena.paused ? "Resume" : "Pause"; }

async function watch(win) {
  const side = (id, name, text, colour) => { $(id).style.setProperty("--mark", colour); $(id).replaceChildren(animal(name), h("span", {}, text)); };
  side("sideA", win.data.us, win.data.mode === "coop" ? "Players 1 and 2" : `Person and ${win.data.us}`, TEAM[0]);
  side("sideB", win.data.them, win.data.them, TEAM[1]);
  $("play").showModal();
  arena ??= new Arena({
    score: (score) => { $("score").textContent = `${score[0]} : ${score[1]}`; },
    clock: (left) => { $("clock").textContent = Math.ceil(left / 10); $("timeline").style.setProperty("--gone", 1 - left / 600); },
    thought() {}, pick() {}, over: pauseText,
  });
  const mine = again = async () => {
    try {
      const answer = await (win.film ??= call("wins", { key, id: win.id }).then((r) => { if (!r.ok) throw new Error(); return r.json(); }));
      if (again !== mine || !$("play").open) return;
      arena.start({ mode: "watch", match: new Replay(answer, win.data) });
      pauseText();
    } catch { win.film = null; if (again === mine) arena.say("The match did not load", 0, true); }
  };
  arena.say("");
  mine();
}
$("play").addEventListener("close", () => { again = null; arena?.stop(); });
$("close").addEventListener("click", () => $("play").close());
$("pause").addEventListener("click", () => { if (!arena?.match) return; if (arena.match.over) again(); else { arena.paused = !arena.paused; pauseText(); } });
$("speed").addEventListener("click", (e) => {
  if (!e.target.dataset.speed) return;
  arena.speed = Number(e.target.dataset.speed);
  for (const b of $("speed").children) b.setAttribute("aria-pressed", String(b === e.target));
});

function draw(d, wins) {
  const most = Math.max(1, ...d.days.map((x) => x.visitors));
  const tile = (name, value) => h("div", {}, h("span", {}, name), h("strong", {}, value));
  box.replaceChildren(
    h("div", { class: "tiles" }, tile("On the site now", whole(d.now)), tile("Visitors", whole(d.visitors)), tile("Visits", whole(d.visits)), tile("Typical visit", time(d.time ?? 0)),
      tile("Visits with play", d.visits ? `${Math.round(100 * d.played / d.visits)}%` : "–"), tile("Matches", whole(d.matches)), tile("Played to the end", d.matches ? `${Math.round(100 * d.ended / d.matches)}%` : "–")),
    h("section", {}, h("h2", {}, "Visitors per day"),
      h("div", { class: "columns" }, d.days.map((x) => {
        const show = (e) => tip(e, date(x.day), count(x.visitors, "visitor"), count(x.matches, "match", "matches"));
        return h("button", { type: "button", "aria-label": `${date(x.day)}: ${count(x.visitors, "visitor")}, ${count(x.matches, "match", "matches")}`, onpointermove: show, onfocus: show, onpointerleave: noTip, onblur: noTip }, h("i", { style: { "--share": x.visitors / most } }));
      })),
      h("div", { class: "ends" }, h("span", {}, date(d.days[0].day)), h("span", {}, `Most: ${whole(Math.max(...d.days.map((x) => x.visitors)))}`), h("span", {}, "Today"))),
    h("div", { class: "lists" },
      list("What they did", d.did, (r) => say(DID, r.name)),
      list("Played against", d.against, undefined, [["Finished", (r) => whole(r.ended)], ["Won", (r) => (r.ended ? `${Math.round(100 * r.won / r.ended)}%` : "–")]], "Matches"),
      list("Mode", d.modes, (r) => say(MODES, r.name), [], "Matches"),
      list("Challenges", d.challenges, (r) => challenge(r.name), [], "Times"),
      list("Came from", d.sources, (r) => r.name ?? "Directly"),
      list("Country", d.countries, (r) => country(r.name)),
      list("Device", d.devices, (r) => r.name ?? "Unknown")),
    h("section", {}, h("h2", {}, "Wins against Kraken and Hydra"), !wins.length ? h("p", { class: "quiet" }, "Nothing yet") : h("ol", { class: "visits wins" }, wins.map((w) => h("li", {},
      h("span", {}, when(w.at)), h("b", {}, w.data.score.replace(":", " : ")), h("span", {}, [country(w.country), w.device].filter(Boolean).join(", ")),
      h("span", {}, `${say(MODES, w.data.mode)}, ${w.data.mode === "coop" ? "" : `with ${w.data.us} `}v ${w.data.them}`), h("button", { type: "button", class: "small", onclick: () => watch(w) }, "Watch"))))),
    h("section", {}, h("h2", {}, "Latest visits"), h("ol", { class: "visits" }, d.recent.map((v) => h("li", {},
      h("span", {}, when(v.started)), h("b", {}, time(v.active)),
      h("span", {}, [country(v.country), v.device, v.source].filter(Boolean).join(", ")), h("span", {}, v.events.map(words).join(" → ") || "Only looked"))))));
}

function ask(text) {
  const input = h("input", { type: "password", "aria-label": "Key", placeholder: "Key", autocomplete: "off" });
  box.replaceChildren(h("form", { class: "asks", onsubmit: (e) => { e.preventDefault(); key = input.value.trim(); refresh(); } }, input, h("button", { class: "small" }, "Open"), h("span", {}, text)));
}

async function refresh() {
  if (!key) return ask("");
  const mine = ++turn;
  try {
    const [answer, wins] = await Promise.all([call("stats", { key, days, zone: Intl.DateTimeFormat().resolvedOptions().timeZone }),
      call("wins", { key }).then((r) => (r.ok ? r.json() : [])).catch(() => [])]);
    const found = await answer.json();
    if (mine !== turn) return;
    if (found?.code === "28000") return ask("Wrong key");
    if (!answer.ok) throw new Error(found?.message);
    store.set(KEY, key); store.set(OWN, "1");
    draw(found, wins);
  } catch { if (mine === turn && !box.children.length) box.replaceChildren(h("p", {}, "The visits did not load. Try again in a minute.")); }
}

$("range").append(...[1, 7, 30, 90].map((n) => h("button", { type: "button", "aria-pressed": String(n === days), onclick: (e) => {
  days = n;
  for (const b of $("range").children) b.setAttribute("aria-pressed", String(b === e.currentTarget));
  refresh();
} }, n === 1 ? "Today" : `${n} days`)));
refresh();
setInterval(() => { if (key && !document.hidden && !$("play").open && !document.querySelector(".asks") && !box.contains(document.activeElement)) refresh(); }, 30_000);
