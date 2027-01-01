/** Counts visits, for the private page stats.html. No cookies, and nothing that identifies a visitor is stored. */

const HOSTS = ["twovstwo.vercel.app", "test.localhost"]; // the second one is for trying it out; a copy of the site elsewhere counts nothing
const API = "https://plsnlqeymbyjbpntauqg.supabase.co/rest/v1/rpc/", KEY = "sb_publishable_dWq92dhgIhp-JlThWsYhRQ_zd2jK6fn"; // may only add visits
export const OWN = "twovstwo own"; // set on devices that opened stats.html: their visits do not count

export const call = (name, body, keepalive = true) => fetch(API + name, { method: "POST", keepalive, headers: { apikey: KEY, "Content-Type": "application/json" }, body: JSON.stringify(body) });

let own = false;
try { own = Boolean(localStorage.getItem(OWN)); } catch { /* private window */ }
const on = HOSTS.includes(location.hostname) && !own && !navigator.webdriver;
const view = on && crypto.randomUUID();
let ready = null;

/** Never throws and never waits: the page has to work the same without it. */
export function track(kind, data = {}) {
  if (on) ready.then(() => call("track", { view, kind, data })).catch(() => {});
}

/** Sends a win with the whole match. It is too large to be sent while the page closes. */
export function keepWin(data, film) {
  if (on) ready.then(() => call("keep_win", { view, data, film: film.text() }, false)).catch(() => {});
}

function source() {
  const from = new URLSearchParams(location.search).get("utm_source");
  if (from) return from;
  try { const { hostname } = new URL(document.referrer); return hostname === location.hostname ? "" : hostname.replace(/^www\./, ""); } catch { return ""; }
}

if (on) {
  const device = matchMedia("(pointer: coarse)").matches ? (Math.min(screen.width, screen.height) < 600 ? "Phone" : "Tablet") : "Computer";
  ready = call("track", { view, kind: "open", data: { page: location.pathname.includes("benchmark") ? "benchmark" : "play", source: source().slice(0, 80), device } });
  ready.catch(() => {});

  // Time with the page in view. After 5 minutes without a key, click or scroll, nobody is taken to be there.
  let seconds = 0, active = performance.now();
  for (const type of ["pointerdown", "pointermove", "keydown", "scroll", "touchstart"]) addEventListener(type, () => { active = performance.now(); }, { passive: true, capture: true });
  const send = () => { if (seconds) track("time", { s: seconds }); seconds = 0; };
  setInterval(() => { if (!document.hidden && performance.now() - active < 300_000 && ++seconds >= 15) send(); }, 1000);
  addEventListener("visibilitychange", () => { if (document.hidden) send(); });
  addEventListener("pagehide", send);

  addEventListener("click", (e) => { if (e.target.closest?.('a[href*="github.com"]')) track("github"); });
  const seen = new IntersectionObserver((all) => {
    for (const { isIntersecting, target } of all) if (isIntersecting) { seen.unobserve(target); track("section", { id: target.id }); }
  }, { rootMargin: "-45% 0px -45% 0px" }); // it has reached the middle of the window
  for (const section of document.querySelectorAll("main > section[id]:not(#play)")) seen.observe(section);
}
