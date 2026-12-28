/** Your Elo, worked out from your finished matches in the same way as scripts/elo.py does. The matches stay on this device. */

const SCALE = Math.log(10) / 400, RECENT = 30, DULL = 0.4, KEY = "twovstwo matches";
// On the computer where the AIs are trained, scripts/serve.py keeps the matches in runs/human_matches.jsonl.
const LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
let matches = [];

export async function loadMatches() {
  try { matches = JSON.parse(localStorage.getItem(KEY)) ?? []; } catch { matches = []; }
  if (LOCAL) try { matches = await fetch("/api/matches").then((r) => (r.ok ? r.json() : matches)); } catch { /* another local server: this device's matches it is */ }
}

export function keepMatch(match) {
  matches.push(match);
  try { localStorage.setItem(KEY, JSON.stringify(matches.slice(-200))); } catch { /* private window: the rating lasts until the page closes */ }
  if (LOCAL) fetch("/api/matches", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(match) }).catch(() => {});
}

const log1p = (v) => (v > 0 ? -Math.log1p(Math.exp(-v)) : v - Math.log1p(Math.exp(v))); // log of the chance to win with this lead

/** The most likely rating and the range that holds it with 90% probability, or null before the first match. */
export function you({ ais, hidden = [], code }) {
  const by = new Map([...ais, ...hidden].map((a) => [a.name, a])); // matches against AIs that have left the page still count
  const mine = matches.filter((m) => m.mode === "with_ai" && m.code === code && by.has(m.with) && by.has(m.against)).slice(-RECENT);
  if (!mine.length) return null;
  const top = Math.max(...ais.map((a) => a.elo)) + 1500, at = [], belief = [];
  for (let r = -1000; r < top; r += 5) {
    let sum = -0.5 * ((r - 1000) / 800) ** 2;
    for (const m of mine) {
      const foe = by.get(m.against), lead = (foe.own * r + (1 - foe.own) * by.get(m.with).elo - foe.elo) * SCALE;
      const share = 0.5 + 0.5 * Math.sign(m.score[0] - m.score[1]);
      sum += share * log1p(lead) + (1 - share) * log1p(-lead);
    }
    at.push(r); belief.push(sum);
  }
  const most = Math.max(...belief), chance = belief.map((b) => Math.exp(b - most)), all = chance.reduce((a, b) => a + b);
  let total = 0, rating = 0, low = null, high = null;
  chance.forEach((c, n) => {
    total += c / all; rating += at[n] * c / all;
    if (low === null && total >= 0.05) low = at[n];
    if (high === null && total >= 0.95) high = at[n];
  });
  return { matches: mine.length, rating: Math.round(rating), low, high };
}

/** One of the two AIs closest to your rating, in turn. AIs who mostly draw say little and are left out. */
export function rival(data) {
  const me = you(data)?.rating ?? 1000;
  const near = data.ais.filter((a) => a.draws <= DULL).sort((a, b) => Math.abs(a.elo - me) - Math.abs(b.elo - me));
  return (matches.at(-1)?.against === near[0].name ? near[1] : near[0]).name;
}
