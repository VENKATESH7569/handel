// Trade candidates, the short list of offers the RL agent may make: a port of handel/rl/candidates.py
// (the reasoning and the feature layout are documented there).
import { offerKey, mirrored, tradeOffer, type TradeOffer } from "../engine/actions.js";
import { BOARD, BOARD_SIZE, GROUP_MEMBERS, PROPERTY_POSITIONS, mortgageInterest } from "../engine/board.js";
import { PyRandom } from "../engine/pyrandom.js";
import { counterError, noteError, tradeError } from "../engine/rules.js";
import { BANK, GameState } from "../engine/state.js";
import { NUM_STREET_GROUPS, threshold, tradeUtility } from "../bots/heuristic.js";
import { clip } from "./observation.js";

export const SHAPE_BUY = 0, SHAPE_SELL = 1, SHAPE_SWAP = 2;
export const SHAPE_NAMES = ["buy", "sell", "swap"] as const;
const CASH_GRID = [0, 50, 100, 150, 200, 300, 400, 500, 650, 800, 1000, 1250, 1500, 2000, 2500, 3000];
const SIGNED_GRID: readonly number[] = [...new Set([...CASH_GRID.map((c) => -c), ...CASH_GRID])].sort((a, b) => a - b);
const LEVELS_PER_BUNDLE = 3;
export const COUNTER_LEVELS = 4;
export const CAND_FEATURES = 80;
const F_PARTNER = 0, F_GIVE = 4, F_TAKE = 32, F_CASH = 60, F_COMPLETES = 64, F_UTILITY = 66, F_ACCEPTABLE = 68;
const F_PICK = 70, F_PROPOSAL = 71, F_COUNTER = 72, F_SHAPE = 73, F_MORTGAGED = 76, F_COUNTER_GAIN = 78, F_COUNTERS_LEFT = 79;
const CASH_SCALE = 1500.0;
const UTILITY_SCALE = 500.0;
const PROP_SLOT = Array.from({ length: BOARD_SIZE }, (_, p) => PROPERTY_POSITIONS.indexOf(p));
const GROUP_OF = BOARD.map((sp) => sp.group);
const INTEREST = BOARD.map((sp) => (sp.price ? mortgageInterest(sp) : 0));

export interface Candidate {
  offer: TradeOffer; // from me to the other player, with the template message
  shape: number;
  u_me: number;
  u_other: number;
  pick: boolean;
  counter: boolean;
  gain: number;
}

const candidate = (offer: TradeOffer, shape: number, u_me: number, u_other: number,
  o: Partial<Pick<Candidate, "pick" | "counter" | "gain">> = {}): Candidate =>
  ({ offer, shape, u_me, u_other, pick: o.pick ?? false, counter: o.counter ?? false, gain: o.gain ?? 0 });

const side = (props: readonly number[], cash: number): string => {
  const parts = props.map((p) => BOARD[p].name);
  if (cash) parts.push(`${cash} fl.`);
  return parts.length ? parts.join(" + ") : "nothing";
};

/** The fixed template text of an offer, for example "Offer: Kraków for 200 fl.". */
export function offerMessage(o: TradeOffer, counter = false): string {
  const text = `${counter ? "Counter" : "Offer"}: ${side(o.give_props, o.give_cash)} for ${side(o.take_props, o.take_cash)}`;
  return text.endsWith(".") ? text : text + ".";
}

/** The same offer carrying the template message (and no promises). */
export function withMessage(o: TradeOffer, counter = false): TradeOffer {
  return tradeOffer({ proposer: o.proposer, responder: o.responder, give_props: o.give_props, take_props: o.take_props,
    give_cash: o.give_cash, take_cash: o.take_cash, message: offerMessage(o, counter) });
}

const shapeOf = (give: readonly number[], take: readonly number[]): number =>
  give.length && take.length ? SHAPE_SWAP : take.length ? SHAPE_BUY : SHAPE_SELL;

type Bundle = [number, number[], number[]];

/** [other player, squares I give, squares I get] for every bundle that completes a group. */
export function bundles(s: GameState, me: number): Bundle[] {
  const { owner: o, houses: h, players } = s;
  const shared = new Map<number, [number[], number[]][]>();
  GROUP_MEMBERS.forEach((members, g) => {
    const mine = members.filter((p) => o[p] === me);
    if (!mine.length || mine.length === members.length) return;
    const theirs = members.filter((p) => o[p] !== me);
    const other = o[theirs[0]];
    if (other === BANK || players[other].bankrupt || theirs.some((p) => o[p] !== other)) return;
    if (g < NUM_STREET_GROUPS && members.some((p) => h[p])) return;
    if (!shared.has(other)) shared.set(other, []);
    shared.get(other)!.push([mine, theirs]);
  });
  const out: Bundle[] = [];
  for (const [other, groups] of shared) {
    for (const [mine, theirs] of groups) {
      out.push([other, [], theirs]);
      out.push([other, mine, []]);
    }
    groups.forEach(([, theirs], i) => groups.forEach(([mine], j) => { if (i !== j) out.push([other, mine, theirs]); }));
  }
  return out;
}

function bisectLeft(xs: readonly number[], x: number): number {
  let lo = 0, hi = xs.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (xs[mid] < x) lo = mid + 1; else hi = mid; }
  return lo;
}

/** Grid amounts around `even`: nearest first, then cheaper for me, then dearer. */
function levels(even: number, count = LEVELS_PER_BUNDLE): number[] {
  const G = SIGNED_GRID;
  let i = bisectLeft(G, even);
  if (i === G.length || (i > 0 && even - G[i - 1] <= G[i] - even)) i -= 1;
  return [i, i - 1, i + 1].slice(0, count).filter((k) => k >= 0 && k < G.length).map((k) => G[k]);
}

const makeOffer = (me: number, other: number, give: readonly number[], take: readonly number[], cash: number) =>
  tradeOffer({ proposer: me, responder: other, give_props: give, take_props: take,
    give_cash: Math.max(cash, 0), take_cash: Math.max(-cash, 0) });

type Item = [number, number, number, number[], number[], number, number, number];

/** Up to `limit` offers `me` could propose now, the heuristic bot's `pick` first; `skip` holds offer keys to leave out. */
export function proposalCandidates(s: GameState, me: number, limit = 16, pick: TradeOffer | null = null,
  skip: ReadonlySet<string> = new Set()): Candidate[] {
  const out: Candidate[] = [];
  const seen = new Set<string>();
  if (pick !== null && noteError(pick) === null && tradeError(s, pick) === null) {
    out.push(candidate(withMessage(pick), shapeOf(pick.give_props, pick.take_props),
      tradeUtility(s, me, pick), tradeUtility(s, pick.responder, pick), { pick: true }));
    seen.add(offerKey(pick));
  }
  if (out.length >= limit) return out.slice(0, limit);

  const classes = new Map<string, { key: [number, number]; items: Item[] }>();
  let total = 0;
  const { players, mortgaged: m } = s;
  const myCash = players[me].cash;
  for (const [other, give, take] of bundles(s, me)) {
    let myRoom = myCash, theirRoom = players[other].cash;
    for (const p of take) if (m[p]) myRoom -= INTEREST[p];
    for (const p of give) if (m[p]) theirRoom -= INTEREST[p];
    if (myRoom < 0 || theirRoom < 0) continue;
    const bare = tradeOffer({ proposer: me, responder: other, give_props: give, take_props: take });
    const uMe = tradeUtility(s, me, bare);
    const uOther = tradeUtility(s, other, bare);
    const shape = shapeOf(give, take);
    levels((uMe - uOther) / 2).forEach((cash, rank) => {
      if (cash > myRoom || -cash > theirRoom) return;
      const key = offerKey(makeOffer(me, other, give, take, cash));
      if (seen.has(key) || skip.has(key)) return;
      seen.add(key);
      const ck = `${other},${shape}`;
      if (!classes.has(ck)) classes.set(ck, { key: [other, shape], items: [] });
      classes.get(ck)!.items.push([rank, -(uMe + uOther), other, give, take, cash, uMe - cash, uOther + cash]);
      total += 1;
    });
  }

  const queues = [...classes.values()]
    .sort((a, b) => a.key[0] - b.key[0] || a.key[1] - b.key[1])
    .map((c) => c.items);
  if (total > limit - out.length) {
    const rng = new PyRandom(BigInt(s.seed) * 1_000_003n + BigInt(s.turn * 131 + s.manage_actions));
    for (const items of queues) rng.shuffle(items);
    rng.shuffle(queues);
  }
  for (const items of queues) items.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let depth = 0;
  while (out.length < limit && queues.some((q) => depth < q.length)) {
    for (const q of queues) {
      if (depth < q.length && out.length < limit) {
        const [, , other, give, take, cash, uMe, uOther] = q[depth];
        const offer = makeOffer(me, other, give, take, cash);
        if (tradeError(s, offer) === null) out.push(candidate(withMessage(offer), shapeOf(give, take), uMe, uOther));
      }
    }
    depth += 1;
  }
  return out;
}

/** Counteroffers `me` could send back: the same squares, with more cash coming my way. */
export function counterCandidates(s: GameState, me: number, limit = COUNTER_LEVELS,
  skip: ReadonlySet<string> = new Set()): Candidate[] {
  const cur = s.trade;
  if (cur === null || cur.responder !== me || s.counters_used >= s.config.max_counters) return [];
  const base = mirrored(cur);
  if (!(base.give_props.length || base.take_props.length)) return [];
  const other = base.responder;
  const bare = tradeOffer({ proposer: me, responder: other, give_props: base.give_props, take_props: base.take_props });
  const uMe = tradeUtility(s, me, bare);
  const uOther = tradeUtility(s, other, bare);
  const shape = shapeOf(base.give_props, base.take_props);
  const now = base.give_cash - base.take_cash;
  const out: Candidate[] = [];
  const i = bisectLeft(SIGNED_GRID, now);
  for (const cash of SIGNED_GRID.slice(0, i).reverse()) {
    if (out.length >= limit) break;
    const offer = withMessage(makeOffer(me, other, base.give_props, base.take_props, cash), true);
    if (skip.has(offerKey(offer)) || counterError(s, me, offer) !== null) continue;
    out.push(candidate(offer, shape, uMe - cash, uOther + cash, { counter: true, gain: now - cash }));
  }
  return out;
}

/** How many groups `who` holds entirely once it also owns `gets`. */
function completes(s: GameState, who: number, gets: readonly number[]): number {
  const o = s.owner;
  let count = 0;
  for (const g of new Set(gets.map((p) => GROUP_OF[p]))) {
    if (GROUP_MEMBERS[g].every((p) => o[p] === who || gets.includes(p))) count += 1;
  }
  return count;
}

/** One feature row per candidate (`CAND_FEATURES` values each). */
export function candidateFeatures(s: GameState, me: number, candidates: readonly Candidate[]): Float32Array[] {
  const n = s.num_players;
  const myCash = Math.max(s.players[me].cash, 1);
  const m = s.mortgaged;
  const maxCounters = s.config.max_counters;
  return candidates.map((c) => {
    const row = new Float32Array(CAND_FEATURES);
    const o = c.offer;
    const other = o.responder;
    row[F_PARTNER + ((((other - me) % n) + n) % n)] = 1;
    for (const p of o.give_props) row[F_GIVE + PROP_SLOT[p]] = 1;
    for (const p of o.take_props) row[F_TAKE + PROP_SLOT[p]] = 1;
    row[F_CASH] = clip(o.give_cash / CASH_SCALE, 0.0, 4.0);
    row[F_CASH + 1] = clip(o.take_cash / CASH_SCALE, 0.0, 4.0);
    row[F_CASH + 2] = clip(o.give_cash / myCash, 0.0, 1.0);
    row[F_CASH + 3] = clip(o.take_cash / Math.max(s.players[other].cash, 1), 0.0, 1.0);
    row[F_COMPLETES] = completes(s, me, o.take_props) / 2.0;
    row[F_COMPLETES + 1] = completes(s, other, o.give_props) / 2.0;
    row[F_UTILITY] = clip(c.u_me / UTILITY_SCALE, -4.0, 4.0);
    row[F_UTILITY + 1] = clip(c.u_other / UTILITY_SCALE, -4.0, 4.0);
    const thr = threshold(o);
    if (c.u_other > thr) row[F_ACCEPTABLE] = 1;
    if (c.u_me > thr) row[F_ACCEPTABLE + 1] = 1;
    if (c.pick) row[F_PICK] = 1;
    row[c.counter ? F_COUNTER : F_PROPOSAL] = 1;
    row[F_SHAPE + c.shape] = 1;
    row[F_MORTGAGED] = o.take_props.filter((p) => m[p]).length / 3.0;
    row[F_MORTGAGED + 1] = o.give_props.filter((p) => m[p]).length / 3.0;
    if (c.counter) {
      row[F_COUNTER_GAIN] = clip(c.gain / CASH_SCALE, 0.0, 4.0);
      row[F_COUNTERS_LEFT] = maxCounters ? (maxCounters - s.counters_used - 1) / maxCounters : 0;
    }
    return row;
  });
}
