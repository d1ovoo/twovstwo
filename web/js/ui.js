/** Small helpers for building the page. Text always goes in as text, never as HTML. */

export const $ = (id) => document.getElementById(id);

export function h(tag, props = {}, ...inside) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name === "class") node.className = value;
    else if (name === "style") for (const [key, v] of Object.entries(value)) node.style.setProperty(key, v);
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value === true) node.setAttribute(name, "");
    else if (value !== false && value !== undefined && value !== null) node.setAttribute(name, value);
  }
  node.append(...inside.flat().filter((x) => x !== null && x !== undefined && x !== false));
  return node;
}

export function s(tag, props = {}, ...inside) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(props)) name.startsWith("on") ? node.addEventListener(name.slice(2), value) : node.setAttribute(name, value);
  node.append(...inside.flat().filter(Boolean));
  return node;
}

export const whole = (v) => Math.round(v).toLocaleString("en");
export const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** Colours by what an AI is: the newest, trained under these rules, under older ones, or not at all. */
export const COLOURS = { newest: "var(--orange)", final: "var(--ink)", earlier: "var(--blue)", none: "var(--red)" };
export const KINDS = { newest: "Newest", final: "Trained with these rules", earlier: "Trained with older rules", none: "Not trained" };

export function tip(event, title, ...lines) {
  const box = $("tip");
  box.replaceChildren(h("b", {}, title), ...lines.map((line) => h("div", {}, line)));
  box.hidden = false;
  const from = event.type === "focus" ? (({ left, bottom }) => ({ clientX: left, clientY: bottom }))(event.target.getBoundingClientRect()) : event;
  const { width, height } = box.getBoundingClientRect();
  box.style.transform = `translate(${Math.max(8, Math.min(innerWidth - width - 8, from.clientX + 14))}px, ${from.clientY + 18 + height > innerHeight ? from.clientY - height - 12 : from.clientY + 18}px)`;
}
export const noTip = () => { $("tip").hidden = true; };

/** The keys that do something in this mode, as they stand under the pitch. */
const KEYS = {
  one: [[["KeyW", "W"], ["KeyA", "A"], ["KeyS", "S"], ["KeyD", "D"], "Run"], [["KeyF", "F"], "Soft"], [["KeyG", "G"], "Hard"], [["KeyH", "H"], "Quick"]],
  two: [[["ArrowUp", "↑"], ["ArrowLeft", "←"], ["ArrowDown", "↓"], ["ArrowRight", "→"], "Run"], [["KeyK", "K"], "Soft"], [["KeyL", "L"], "Hard"], [["KeyJ", "J"], "Quick"]],
};
export function keys(how, rules) {
  const list = (set) => set.filter((k) => rules === "quick" || k.at(-1) !== "Quick").map((k) => h("span", {}, k.slice(0, -1).map(([code, text]) => h("kbd", { "data-key": code }, text)), h("b", {}, k.at(-1))));
  if (how === "watch") return [];
  if (["solo", "ranked"].includes(how)) return [h("div", {}, list(KEYS.one.map((k) => (k.at(-1) === "Hard" ? [["Space", "Space"], ...k] : k))))];
  return [h("div", {}, "Player 1", list(KEYS.one)), h("div", {}, "Player 2", list(KEYS.two))];
}
