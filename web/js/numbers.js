/** The sections below the match: ladder, training, duels and the coach. Everything comes from data/site.json. */

import { animal } from "./animals.js";
import { $, calm, COLOURS, h, KINDS, noTip, s, tip, whole } from "./ui.js";

const one = (v) => v.toFixed(1), two = (v) => v.toFixed(2), share = (v) => `${Math.round(100 * v)}%`;
const METRICS = {
  elo: ["Elo", "Elo", whole],
  goals: ["Goals", "Goals per match, both teams", one],
  shots: ["Shots", "Shots on target per match and team", one],
  passes: ["Passes", "Completed passes per match and team", one],
  accuracy: ["Pass accuracy", "Passes that arrive", share],
  assists: ["Assists", "Assists per match and team", two],
  bursts: ["Quick moves", "Quick moves without the ball per match", whole],
  out: ["Balls out", "Balls over a side line per match", one],
};
const marks = (ai) => ({ "--mark": COLOURS[ai.kind] });
const learned = (ai) => (ai.decisions >= 1 ? `${+ai.decisions.toFixed(1)} billion` : ai.decisions ? `${Math.round(ai.decisions * 1000)} million` : "None");

export function ladder(data, you, play) {
  let metric = "elo";
  const body = h("tbody"), head = h("th", { scope: "col" }), rows = new Map();
  for (const ai of data.ais) {
    const bar = h("i"), value = h("b");
    const row = h("tr", { class: ai.kind === "newest" ? "marked" : "", style: marks(ai) },
      h("td", { class: "name" }, h("div", {}, h("i", { class: "dot" }), animal(ai.name), ai.name, ai.kind === "newest" && h("span", { class: "badge" }, "Newest"))),
      h("td", {}, h("div", { class: "bar" }, bar, value)),
      h("td", { class: "right" }, learned(ai)),
      h("td", { class: "act" }, h("button", { type: "button", class: "small", "aria-label": `Play ${ai.name}`, onclick: () => play(ai.name) }, "Play")));
    rows.set(ai.name, { ai, row, bar, value });
  }
  const mine = { row: h("tr", { class: "marked", style: { "--mark": COLOURS.newest } }), bar: h("i"), value: h("b"), range: h("i", { class: "range" }) };
  const count = h("td", { class: "right" });
  mine.row.append(h("td", { class: "name" }, h("div", {}, h("i", { class: "dot" }), "You")), h("td", {}, h("div", { class: "bar" }, mine.bar, mine.range, mine.value)), count, h("td", { class: "act" }));

  function draw(animate) {
    const [, title, text] = METRICS[metric], me = metric === "elo" ? you() : null;
    const of = (ai) => (metric === "elo" ? ai.elo : ai.style[metric]);
    const list = [...rows.values()].map((r) => ({ ...r, v: of(r.ai) }));
    if (me) list.push({ ...mine, v: me.rating });
    list.sort((a, b) => b.v - a.v);
    const most = Math.max(...list.map((r) => r.v), me ? me.high : 0) || 1, before = new Map(list.map((r) => [r.row, r.row.isConnected ? r.row.getBoundingClientRect().top : null]));
    head.textContent = title;
    for (const r of list) { r.bar.style.setProperty("--share", Math.max(0, r.v) / most); r.value.textContent = text(r.v); }
    if (me) {
      const at = (v) => `calc(${Math.max(0, v) / most} * (100% - 5rem))`;
      mine.range.style.left = at(me.low); mine.range.style.right = `calc(100% - ${at(me.high)})`;
      mine.range.title = `Probably between ${me.low} and ${me.high}`;
      count.textContent = `${me.matches} match${me.matches > 1 ? "es" : ""}`;
    }
    body.replaceChildren(...list.map((r) => r.row));
    if (animate && !calm.matches) for (const r of list) {
      const from = before.get(r.row);
      if (from !== null) r.row.animate([{ transform: `translateY(${from - r.row.getBoundingClientRect().top}px)` }, { transform: "none" }], { duration: 480, easing: "cubic-bezier(.3,0,.1,1)" });
    }
  }
  const tabs = h("div", { class: "tabs", role: "group", "aria-label": "Compare by" }, Object.entries(METRICS).map(([key, [name]]) =>
    h("button", { type: "button", "aria-pressed": String(key === metric), onclick: (e) => {
      metric = key;
      for (const b of tabs.children) b.setAttribute("aria-pressed", String(b === e.currentTarget));
      draw(true);
    } }, name)));
  const [first, second] = data.ais;
  $("ladder").replaceChildren(
    h("h2", { class: "title" }, `${first.name} leads by ${first.elo - second.elo} points.`), tabs,
    h("table", { class: "ranking" }, h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Model"), head, h("th", { scope: "col", class: "right" }, "Decisions trained"), h("th", { class: "act" }, h("span", { class: "unseen" }, "Play")))), body),
    h("p", { class: "legend" }, Object.entries(KINDS).map(([kind, text]) => h("span", { style: { "--mark": COLOURS[kind] } }, h("i", { class: "dot" }), text))));
  draw(false);
  return () => draw(false);
}

// --- training ----------------------------------------------------------------------------------------------------------

const MINIS = [["goals", "Goals", one], ["passes", "Passes", one], ["shots", "Shots", one], ["assists", "Assists", two],
  ["crowding", "Crowding the ball", share], ["apart", "Distance to teammate", (v) => `${one(v)} m`], ["out", "Balls out", one], ["curiosity", "Randomness", two]];

/** The average of the versions around each point: single versions go up and down by luck. */
const smooth = (values, around = 2) => values.map((_, n) => { const part = values.slice(Math.max(0, n - around), n + around + 1); return part.reduce((a, b) => a + b) / part.length; });

export function training(data, watch) {
  const past = data.history, total = data.run.decisions, shares = past.map((v) => v.share);
  const curiosity = past.map((v) => data.curiosity[Math.min(data.curiosity.length - 1, Math.floor(v.share * data.curiosity.length))]);
  const lines = { elo: smooth(past.map((v) => v.elo), 1), curiosity, ...Object.fromEntries(MINIS.slice(0, -1).map(([key]) => [key, smooth(past.map((v) => v[key]))])) };
  const named = data.ais.filter((a) => a.share !== undefined).sort((a, b) => a.share - b.share);
  const near = (to) => shares.reduce((best, v, n) => (Math.abs(v - to) < Math.abs(shares[best] - to) ? n : best), 0);
  for (const a of named) lines.elo[near(a.share)] = a.elo; // measured over far more matches than the versions in between
  let at = past.length - 1;

  const main = s("svg", { class: "chart", role: "img", "aria-label": `Elo over ${total} billion decisions, from ${whole(lines.elo[0])} to ${whole(lines.elo.at(-1))}` });
  const minis = MINIS.map(([key, name, text]) => ({ key, text, value: h("b"), svg: s("svg", { class: "chart", role: "img", "aria-label": name }), name }));
  const slider = h("input", { type: "range", min: 0, max: 1000, value: 1000, "aria-label": "Moment in the training" });
  const cells = Object.fromEntries(["decisions", "hours", "elo", "change"].map((k) => [k, h("b")]));
  let place = null, crosses = [], events = [];

  function build() {
    const wide = Math.max(280, main.parentElement.clientWidth), slim = wide < 620, high = slim ? 300 : 430, left = 44, right = 14, shelf = slim ? 44 : 66, bottom = high - 34;
    const X = (v) => left + v * (wide - left - right), top = Math.ceil(Math.max(...lines.elo) / 1000) * 1000, Y = (v) => bottom - v / top * (bottom - shelf - 14);
    main.setAttribute("viewBox", `0 0 ${wide} ${high}`); main.setAttribute("height", high);
    const parts = [];
    for (let v = 0; v <= top; v += 1000) parts.push(s("line", { class: "hair", x1: left, x2: wide - right, y1: Y(v), y2: Y(v) }), s("text", { x: left - 8, y: Y(v) + 4, "text-anchor": "end" }, whole(v)));
    for (let v = 0; v <= total; v += slim ? 12 : 6) parts.push(s("text", { x: X(v / total), y: high - 6, "text-anchor": v === total ? "end" : v ? "middle" : "start" }, v === total && !slim ? `${v} billion decisions` : `${v}`));
    // The animals stand side by side above the line, each with a thread to the moment it was taken from. Where there is no room for all, the ones closest together make way.
    const size = 36, room = 40, shown = [...named];
    while (shown.length * room > wide - left) shown.splice(shown.reduce((best, a, n) => (n && a.share - shown[n - 1].share < shown[best].share - shown[best - 1].share ? n : best), 1) - 1, 1);
    const spots = shown.map((a) => X(a.share));
    for (let n = spots.length - 1, limit = wide - size / 2 - 2; n >= 0; n--) { spots[n] = Math.min(spots[n], limit); limit = spots[n] - room; }
    shown.forEach((ai, n) => {
      const x = X(ai.share), y = Y(ai.elo);
      const sprite = animal(ai.name);
      for (const [k, v] of Object.entries({ x: spots[n] - size / 2, y: shelf - size * 14 / 18 - 8, width: size, height: size * 14 / 18 })) sprite.setAttribute(k, v);
      sprite.style.setProperty("--mark", COLOURS[ai.kind]);
      const about = (e) => tip(e, ai.name, `Elo ${whole(ai.elo)}`, `${+ai.decisions.toFixed(1)} billion decisions, ${one(ai.hours)} hours`);
      parts.push(s("path", { class: "lead", d: `M${spots[n]} ${shelf - 4}V${shelf + 4}L${x} ${y - 7}`, fill: "none" }),
        s("g", { class: "spot", tabindex: 0, role: "button", "aria-label": `Watch ${ai.name}`, onclick: () => { noTip(); watch(ai.name); }, onkeydown: (e) => { if (e.key === "Enter") watch(ai.name); }, onpointermove: about, onfocus: about, onpointerleave: noTip, onblur: noTip },
          s("rect", { x: spots[n] - room / 2, y: 0, width: room, height: shelf, fill: "transparent" }), sprite, s("circle", { class: "point", cx: x, cy: y, r: 4.5 })));
    });
    parts.push(s("path", { class: "line", d: lines.elo.map((v, n) => `${n ? "L" : "M"}${X(shares[n]).toFixed(1)} ${Y(v).toFixed(1)}`).join("") }));
    events = data.changes.map((c) => s("circle", { class: "event", cx: X(c.share), cy: bottom, r: 3.5 }));
    const cross = s("line", { class: "cross", y1: shelf + 6, y2: bottom }), now = s("circle", { class: "now", r: 6 });
    main.replaceChildren(...parts.filter((p) => p.nodeName !== "g"), ...events, cross, ...parts.filter((p) => p.nodeName === "g"), now);
    place = { X, left, right, wide };
    crosses = [(n) => { const x = X(shares[n]); cross.setAttribute("x1", x); cross.setAttribute("x2", x); now.setAttribute("cx", x); now.setAttribute("cy", Y(lines.elo[n])); }];

    for (const m of minis) {
      const w = Math.max(120, m.svg.parentElement.clientWidth), tall = 92, values = lines[m.key], most = Math.max(...values), y = (v) => tall - 4 - v / most * (tall - 14), x = (v) => v * (w - 8);
      m.svg.setAttribute("viewBox", `0 0 ${w} ${tall}`); m.svg.setAttribute("height", tall);
      const line = s("line", { class: "cross", y1: 4, y2: tall - 4 }), dot = s("circle", { class: "now", r: 4.5 });
      m.svg.replaceChildren(s("line", { class: "hair", x1: 0, x2: w, y1: tall - 4, y2: tall - 4 }), s("path", { class: "line", d: values.map((v, n) => `${n ? "L" : "M"}${x(shares[n]).toFixed(1)} ${y(v).toFixed(1)}`).join("") }), line, dot);
      m.move = (e) => { const box = m.svg.getBoundingClientRect(); go((e.clientX - box.left) / box.width * w / (w - 8)); };
      crosses.push((n) => { line.setAttribute("x1", x(shares[n])); line.setAttribute("x2", x(shares[n])); dot.setAttribute("cx", x(shares[n])); dot.setAttribute("cy", y(values[n])); });
    }
    show();
  }
  function show() {
    const v = past[at], last = data.changes.findLastIndex((c) => c.share <= v.share + 1e-6);
    cells.decisions.textContent = `${one(v.share * total)} billion`;
    cells.hours.textContent = one(v.share * data.run.hours);
    cells.elo.textContent = whole(lines.elo[at]);
    cells.change.textContent = last < 0 ? "None yet" : data.changes[last].what;
    events.forEach((e, n) => e.classList.toggle("on", n === last));
    for (const m of minis) m.value.textContent = m.text(lines[m.key][at]);
    for (const c of crosses) c(at);
    slider.value = 1000 * v.share;
    slider.style.setProperty("--done", v.share);
    slider.setAttribute("aria-valuetext", `${one(v.share * total)} billion decisions, Elo ${whole(lines.elo[at])}`);
  }
  function go(to) { at = near(to); show(); }

  main.addEventListener("pointermove", (e) => { const box = main.getBoundingClientRect(); go(((e.clientX - box.left) / box.width * place.wide - place.left) / (place.wide - place.left - place.right)); });
  slider.addEventListener("input", () => go(slider.value / 1000));
  slider.addEventListener("keydown", (e) => { // one version at a time
    const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
    if (step) { e.preventDefault(); at = Math.max(0, Math.min(past.length - 1, at + step)); show(); }
  });
  const cell = (key, label, name = "") => h("div", { class: name }, cells[key], h("span", {}, label));
  const facts = [["Networks", data.run.networks], ["Weights each", whole(data.run.weights)], ["Decisions each", `${total} billion`], ["Football played each", `${Math.round(total * 1e9 * 0.1 / 31557600)} years`],
    ["Matches at once", whole(data.run.matches)], ["Learning steps", whole(data.run.updates)], ["Versions measured", data.run.versions], ["Hours of training", one(data.run.hours)], ["Graphics cards", "1 RTX 4060"]];
  $("training").replaceChildren(
    h("h2", { class: "title" }, `${total} billion decisions in ${Math.round(data.run.hours)} hours.`),
    h("div", { class: "run" },
      h("div", { class: "scrub" }, h("div", { class: "readout" }, cell("decisions", "Decisions"), cell("hours", "Hours"), cell("elo", "Elo"), cell("change", "Last change", "change")), h("div", {}, main), slider),
      h("dl", { class: "facts" }, facts.map(([name, value]) => h("div", {}, h("dt", {}, name), h("dd", {}, String(value))))),
      h("div", { class: "minis" }, minis.map((m) => h("div", { class: "mini", onpointermove: (e) => m.move?.(e) }, h("header", {}, h("span", {}, m.name), m.value), m.svg)))));
  let width = 0;
  new ResizeObserver(() => { const w = main.parentElement.clientWidth; if (w && w !== width) { width = w; build(); } }).observe(main.parentElement);
}

// --- every AI against every other --------------------------------------------------------------------------------------

export function duels(data, watch) {
  const names = data.ais.map((a) => a.name), by = Object.fromEntries(data.ais.map((a) => [a.name, a]));
  const result = (a, b) => data.games[`${a} ${b}`] ?? (([w, d, l]) => [l, d, w])(data.games[`${b} ${a}`]);
  const grid = h("div", { class: "matrix", role: "group", "aria-label": "Share of points of the row against the column", style: { "--n": names.length } }, h("span"));
  const card = h("div", { class: "card", "aria-live": "polite" }), cells = [];
  grid.append(...names.map((n) => h("span", { class: "col", title: n, style: marks(by[n]) }, animal(n, n))));

  function choose(a, b) {
    const [won, drawn, lost] = result(a, b), all = won + drawn + lost, part = (v) => `${(100 * v / all).toFixed(v && v / all < 0.01 ? 1 : 0)}%`;
    const colours = ["var(--orange)", "#cfccc2", "var(--blue)"];
    card.replaceChildren(
      h("div", { class: "pair" }, h("div", { style: marks(by[a]) }, animal(a), a), h("span", { class: "quiet" }, "v"), h("div", { style: marks(by[b]) }, animal(b), b)),
      h("div", { class: "split" }, [won, drawn, lost].map((v, n) => h("i", { hidden: !v, style: { "--mark": colours[n], "flex-grow": v } }))),
      h("dl", { class: "facts" }, [[`${a} wins`, won], ["Draws", drawn], [`${b} wins`, lost]].map(([t, v]) => h("div", {}, h("dt", {}, t), h("dd", {}, part(v))))),
      h("button", { type: "button", class: "small", onclick: () => watch(a, b) }, "Watch them play"));
  }
  names.forEach((a, y) => {
    grid.append(h("span", { class: "row", style: marks(by[a]) }, animal(a), h("b", { style: { "font-weight": 500 } }, a)));
    names.forEach((b, x) => {
      if (a === b) return grid.append(h("span", { class: "same" }));
      const [won, drawn, lost] = result(a, b), points = (won + drawn / 2) / (won + drawn + lost), far = Math.abs(points - 0.5) * 200;
      const cell = h("button", {
        type: "button", tabindex: y === 0 && x === 1 ? 0 : -1, "aria-label": `${a} against ${b}: ${Math.round(100 * points)}%`,
        style: { "--cell": `color-mix(in oklab, ${points > 0.5 ? "var(--orange)" : "var(--blue)"} ${far.toFixed(0)}%, #e6e3da)`, "--cell-text": points < 0.3 ? "#fff" : "var(--text)" },
        onpointerenter: () => choose(a, b), onfocus: () => choose(a, b), onclick: () => choose(a, b),
        onkeydown: (e) => {
          const step = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[e.key];
          if (!step) return;
          e.preventDefault();
          let [r, c] = [y + step[0], x + step[1]];
          if (r === c) { r += step[0]; c += step[1]; }
          const next = cells[r]?.[c];
          if (next) { cell.tabIndex = -1; next.tabIndex = 0; next.focus(); }
        },
      }, String(Math.round(100 * points)));
      (cells[y] ??= [])[x] = cell;
      grid.append(cell);
    });
  });
  const played = Object.values(data.games).flat().reduce((a, b) => a + b);
  $("duels").replaceChildren(h("h2", { class: "title" }, `${whole(played)} matches, everyone against everyone.`),
    h("div", { class: "duel" }, h("div", {}, grid, h("p", { class: "scale" }, "Loses", h("i"), "Wins", h("span", { class: "quiet" }, "A draw is half a win, in %"))), card));
  choose(names[0], names[1]);
}

// --- the coach's ideas -------------------------------------------------------------------------------------------------

const IDEAS = { minibatches: "Study matches harder", discount: "Look further ahead", fade_until: "Help for longer", mirror: "Learn both sides at once", entropy: "Stay curious" };
const NUMBER = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"];

export function coach(data) {
  const tries = data.tries, good = tries.filter((t) => t.outcome === "accepted").length, scale = (v) => `${v * 100}%`, limit = 0.55;
  $("coach").replaceChildren(
    h("h2", { class: "title" }, `${NUMBER[tries.length] ?? tries.length} coaching ideas, ${good ? NUMBER[good].toLowerCase() : "none"} accepted.`),
    h("div", { class: "passmark" }, h("span", {}, "Idea"), h("div", {}, h("span", { style: { left: scale(limit) } }, "55% wins to pass")), h("span", { style: { "text-align": "right" } }, "Outcome"), h("span")),
    h("div", { class: "ideas" }, tries.map((t) => {
      const won = t.full ?? t.screen;
      return h("details", {}, h("summary", {}, h("span", {}, IDEAS[Object.keys(t.change)[0]] ?? Object.keys(t.change)[0]),
        h("div", { class: "goalbar" }, h("i", { style: { width: scale(won) } }), h("u", { style: { left: scale(limit) } }), h("b", { style: { left: scale(won) } }, `${Math.round(100 * won)}%`)),
        h("span", {}, t.outcome === "accepted" ? "Accepted" : t.full >= limit ? "Worse against Turtle" : "Too few wins")),
        h("div", { class: "more" }, h("p", {}, h("b", {}, "Why"), t.why), h("p", {}, h("b", {}, "Expected"), t.expected),
          t.bot && h("p", {}, h("b", {}, "Result"), `Won ${Math.round(100 * won)}% against the players of that time, but its wins against Turtle fell from ${one(100 * t.bot[0])}% to ${one(100 * t.bot[1])}%. A drop of 3 points was the limit.`)));
    })));
}
