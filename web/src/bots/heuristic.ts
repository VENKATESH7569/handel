// HeuristicBot: a port of handel/bots/heuristic.py (buys sensibly, builds on color sets, keeps a cash
// buffer, trades simply). Floating-point steps follow the Python code operation by operation, so the
// bot makes the same choices: `u` is summed in the same order, `round` is Python's (ties to even) and
// `//` on floats is Python's floor division.
import {
  ACCEPT_TRADE, END_TURN, PAY_JAIL_FINE, REJECT_TRADE, ROLL_FOR_DOUBLES, USE_JAIL_CARD,
  offerKey, mirrored, tradeOffer, type Action, type TradeOffer,
} from "../engine/actions.js";
import {
  BOARD, GROUP_MEMBERS, PROPERTY_POSITIONS, STATION_GROUP, UTILITY_GROUP, mortgageInterest, pyRound, unmortgageCost,
} from "../engine/board.js";
import { PyRandom } from "../engine/pyrandom.js";
import { ownsGroup, rentFor, tradeError } from "../engine/rules.js";
import type { Agent } from "../engine/runner.js";
import { BANK, GameState, Phase } from "../engine/state.js";
import { raiseFundsAction } from "./simple.js";

export const SET_BONUS = 1.2;
export const NEAR_BONUS = 0.1;
const STATION_BONUS = [0, 0, 40, 110, 220];
const UTILITY_BONUS = [0, 0, 40];
export const OPPONENT_WEIGHT = 0.8;
const REBUFF_COOLDOWN = 3;
const MAX_COOLDOWN = 15;
export const NUM_STREET_GROUPS = 8;

const GROUP_PRICE = GROUP_MEMBERS.map((members) => members.reduce((t, p) => t + BOARD[p].price, 0));

/** BONUS[group][k] = bonus for owning k properties of the group. */
export const BONUS: readonly (readonly number[])[] = GROUP_MEMBERS.map((members, g) => {
  const n = members.length;
  if (g === STATION_GROUP) return STATION_BONUS.slice(0, n + 1);
  if (g === UTILITY_GROUP) return UTILITY_BONUS.slice(0, n + 1);
  const row = new Array<number>(n + 1).fill(0);
  row[n] = SET_BONUS * GROUP_PRICE[g];
  row[n - 1] = NEAR_BONUS * GROUP_PRICE[g];
  row[0] = 0;
  return row;
});

const GRP = BOARD.map((sp) => sp.group);
const PRICE = BOARD.map((sp) => sp.price);
const MORTGAGED_VALUE = BOARD.map((sp) => sp.price - unmortgageCost(sp));
const HOUSE_COST = BOARD.map((sp) => sp.houseCost);
const INTEREST = BOARD.map((sp) => mortgageInterest(sp));

/** Python's `a // b` for floats (CPython's float_floor_div). */
export function pyFloorDiv(a: number, b: number): number {
  let mod = a % b; // fmod
  let div = (a - mod) / b;
  if (mod) {
    if ((b < 0) !== (mod < 0)) { mod += b; div -= 1; }
  }
  if (div) {
    let floordiv = Math.floor(div);
    if (div - floordiv > 0.5) floordiv += 1;
    return floordiv;
  }
  const q = a / b; // copysign(0.0, a / b)
  return q < 0 || Object.is(q, -0) ? -0 : 0;
}

const baseValue = (s: GameState, pos: number): number =>
  (s.mortgaged[pos] ? MORTGAGED_VALUE[pos] : PRICE[pos]) + s.houses[pos] * HOUSE_COST[pos];

/** How much better off `me` is after `offer` executes, under the bot's valuation model. */
export function tradeUtility(s: GameState, me: number, offer: TradeOffer, buffer = 0): number {
  let other: number, outProps: readonly number[], inProps: readonly number[], cashDelta: number;
  if (me === offer.proposer) {
    other = offer.responder; outProps = offer.give_props; inProps = offer.take_props;
    cashDelta = offer.take_cash - offer.give_cash;
  } else {
    other = offer.proposer; outProps = offer.take_props; inProps = offer.give_props;
    cashDelta = offer.give_cash - offer.take_cash;
  }
  const m = s.mortgaged;
  let interest = 0;
  let u = 0;
  const shift = new Map<number, number>(); // group -> net properties moving to me (insertion order, like a dict)
  for (const pos of inProps) {
    u += baseValue(s, pos);
    if (m[pos]) interest += INTEREST[pos];
    const g = GRP[pos];
    shift.set(g, (shift.get(g) ?? 0) + 1);
  }
  for (const pos of outProps) {
    u -= baseValue(s, pos);
    const g = GRP[pos];
    shift.set(g, (shift.get(g) ?? 0) - 1);
  }
  const o = s.owner;
  let oppBonusDelta = 0;
  for (const [g, d] of shift) {
    if (d === 0) continue;
    let mine = 0, theirs = 0;
    for (const pos of GROUP_MEMBERS[g]) {
      if (o[pos] === me) mine += 1;
      else if (o[pos] === other) theirs += 1;
    }
    const row = BONUS[g];
    u += row[mine + d] - row[mine];
    oppBonusDelta += row[theirs - d] - row[theirs];
  }
  u += cashDelta - interest - OPPONENT_WEIGHT * oppBonusDelta;
  const cashAfter = s.players[me].cash + cashDelta - interest;
  if (cashAfter < buffer) u -= 0.5 * (buffer - cashAfter);
  return u;
}

/** The smallest gain that makes an offer worth it (`HeuristicBot._threshold`). */
export function threshold(o: TradeOffer): number {
  let moved = 0; // integers only, so the order of the sum does not matter
  for (const p of [...o.give_props, ...o.take_props]) moved += BOARD[p].price;
  moved += o.give_cash + o.take_cash;
  return Math.max(10.0, 0.05 * moved);
}

const ownersKey = (s: GameState) => s.owner.join(",");

export class HeuristicBot implements Agent {
  name = "heuristic";
  rng: PyRandom;
  baseBuffer: number;
  trade: boolean;
  private bufferTurn = -1;
  private buf: number;
  proposed = new Map<string, number>(); // offer key -> round proposed
  private noTradeSig: string | null = null;
  pending: [number, number, string] | null = null; // (turn, partner, owners when proposed)
  private rebuffs = new Map<number, number>();
  private cooldown = new Map<number, number>();

  constructor(seed: number | bigint = 0, baseBuffer = 120, trade = true) {
    this.rng = new PyRandom(seed);
    this.baseBuffer = baseBuffer;
    this.trade = trade;
    this.buf = baseBuffer;
  }

  /** Cash to keep in reserve: grows with the worst rent opponents can charge. */
  buffer(s: GameState, me: number): number {
    if (this.bufferTurn !== s.turn) {
      let danger = 0;
      const o = s.owner;
      for (const pos of PROPERTY_POSITIONS) {
        if (o[pos] !== BANK && o[pos] !== me) {
          const r = rentFor(s, pos, 7);
          if (r > danger) danger = r;
        }
      }
      this.buf = Math.min(600.0, this.baseBuffer + 0.4 * danger);
      this.bufferTurn = s.turn;
    }
    return this.buf;
  }

  choose(s: GameState, player: number, legal: Action[]): Action {
    switch (s.phase) {
      case Phase.MANAGE: return this.manage(s, player, legal);
      case Phase.BUY: return this.buy(s, player, legal);
      case Phase.JAIL: return this.jail(s, player, legal);
      case Phase.RAISE_FUNDS: return raiseFundsAction(s, player, legal);
      case Phase.TRADE_RESPONSE: return this.respond(s, player, legal);
      default: return legal[0];
    }
  }

  private buy(s: GameState, me: number, legal: Action[]): Action {
    const buy = legal.find((a) => a.type === "Buy") as Extract<Action, { type: "Buy" }> | undefined;
    const decline = () => legal.find((a) => a.type === "DeclineBuy")!;
    if (buy === undefined) return decline();
    const sp = BOARD[buy.pos];
    const cashAfter = s.players[me].cash - sp.price;
    if (cashAfter >= this.buffer(s, me)) return buy;
    if (sp.group < NUM_STREET_GROUPS && cashAfter >= 0) {
      const holders = new Set(GROUP_MEMBERS[sp.group].filter((q) => q !== buy.pos).map((q) => s.owner[q]));
      if (holders.size === 1 && !holders.has(BANK)) return buy;
    }
    return decline();
  }

  private jail(s: GameState, me: number, legal: Action[]): Action {
    const unowned = PROPERTY_POSITIONS.filter((pos) => s.owner[pos] === BANK).length;
    const danger = this.buffer(s, me) - this.baseBuffer;
    if (unowned >= 4 && danger < 160) {
      if (legal.some((a) => a.type === "UseJailCard")) return USE_JAIL_CARD;
      if (legal.some((a) => a.type === "PayJailFine") && s.players[me].cash - s.config.jail_fine >= this.buffer(s, me)) {
        return PAY_JAIL_FINE;
      }
    }
    return ROLL_FOR_DOUBLES;
  }

  private respond(s: GameState, me: number, legal: Action[]): Action {
    const o = s.trade;
    if (o === null) return REJECT_TRADE;
    const buf = this.buffer(s, me);
    if (legal.some((a) => a.type === "AcceptTrade") && tradeUtility(s, me, o, buf) > threshold(o)) return ACCEPT_TRADE;
    if (this.trade && s.counters_used < s.config.max_counters) {
      const counter = this.counter(s, me, o, buf);
      if (counter !== null) return { type: "CounterTrade", offer: counter };
    }
    return REJECT_TRADE;
  }

  /** Same properties, with the cash set halfway through the range both sides accept (`_counter`). */
  counter(s: GameState, me: number, o: TradeOffer, buf: number): TradeOffer | null {
    const base = mirrored(o);
    const other = base.responder;
    const propsOnly = tradeOffer({ proposer: me, responder: other, give_props: base.give_props, take_props: base.take_props });
    if (!(propsOnly.give_props.length || propsOnly.take_props.length)) return null;
    const thr = threshold(base);
    const lo = thr - tradeUtility(s, me, propsOnly, buf);
    const hi = tradeUtility(s, other, propsOnly) - thr;
    if (lo > hi) return null;
    let cash = pyRound((lo + hi) / 2 / 10.0) * 10;
    if (cash < lo) cash = Math.trunc(-pyFloorDiv(-lo, 10)) * 10;
    if (cash > hi) return null;
    const same = (a: readonly number[], b: readonly number[]) => {
      const sa = new Set(a), sb = new Set(b);
      return sa.size === sb.size && [...sa].every((x) => sb.has(x));
    };
    for (const prev of s.thread) {
      if (prev.proposer === me && same(prev.give_props, base.give_props) && same(prev.take_props, base.take_props)) {
        cash = Math.min(cash, prev.take_cash - prev.give_cash);
      }
    }
    const offer = tradeOffer({ proposer: me, responder: other, give_props: base.give_props, take_props: base.take_props,
      give_cash: Math.max(-cash, 0), take_cash: Math.max(cash, 0) });
    if (offerKey(offer) === offerKey(base) || tradeError(s, offer) !== null) return null;
    if (tradeUtility(s, me, offer, buf) <= threshold(offer)) return null;
    return offer;
  }

  /** After my proposal's negotiation ends, remember whether it was turned down (`_note_outcome`). */
  noteOutcome(s: GameState): void {
    if (this.pending === null || s.trade !== null) return;
    const [turn, opp, owners] = this.pending;
    this.pending = null;
    if (turn !== s.turn) return;
    if (ownersKey(s) !== owners) {
      this.rebuffs.set(opp, 0);
    } else {
      const n = (this.rebuffs.get(opp) ?? 0) + 1;
      this.rebuffs.set(opp, n);
      this.cooldown.set(opp, s.round + Math.min(MAX_COOLDOWN, REBUFF_COOLDOWN * n));
    }
  }

  /** What `_manage` writes down when it proposes `offer`. */
  noteProposal(s: GameState, offer: TradeOffer): void {
    this.proposed.set(offerKey(offer), s.round);
    this.pending = [s.turn, offer.responder, ownersKey(s)];
  }

  manage(s: GameState, me: number, legal: Action[]): Action {
    const cash = s.players[me].cash;
    const buf = this.buffer(s, me);

    this.noteOutcome(s);
    if (this.trade && s.trades_this_turn < s.config.max_trades_per_turn) {
      const offer = this.findTrade(s, me, buf);
      if (offer !== null) {
        this.noteProposal(s, offer);
        return { type: "ProposeTrade", offer };
      }
    }

    const unmortgage = legal.filter((a) => a.type === "Unmortgage") as Extract<Action, { type: "Unmortgage" }>[];
    for (const a of unmortgage) {
      const sp = BOARD[a.pos];
      if (sp.group < NUM_STREET_GROUPS && ownsGroup(s, me, sp.group) && cash - unmortgageCost(sp) >= buf) return a;
    }

    let best: Action | null = null, bestScore = 0.0;
    for (const a of legal) {
      if (a.type !== "Build") continue;
      const sp = BOARD[a.pos];
      if (cash - sp.houseCost < buf) continue;
      const h = s.houses[a.pos];
      const gain = sp.rents[h + 1] - (h === 0 ? sp.rents[0] * 2 : sp.rents[h]);
      const score = gain / sp.houseCost;
      if (score > bestScore) { best = a; bestScore = score; }
    }
    if (best !== null) return best;

    for (const a of unmortgage) {
      if (cash - unmortgageCost(BOARD[a.pos]) >= 2 * buf + 100) return a;
    }
    return END_TURN;
  }

  /** The best trade to propose now under the valuation model, or null (`_find_trade`). */
  findTrade(s: GameState, me: number, buf: number): TradeOffer | null {
    const o = s.owner;
    const sig = `${o.join(",")}|${s.mortgaged.map(Number).join("")}|${Math.floor(s.round / 5)}`;
    if (sig === this.noTradeSig) return null;
    let best: TradeOffer | null = null;
    let bestU = 0.0;
    const margin = 15.0;
    for (let g = 0; g < NUM_STREET_GROUPS; g++) {
      const members = GROUP_MEMBERS[g];
      const mine = members.filter((p) => o[p] === me);
      if (!mine.length || mine.length === members.length) continue;
      const take = members.filter((p) => o[p] !== me);
      const holders = new Set(take.map((p) => o[p]));
      if (holders.size !== 1) continue;
      const opp = [...holders][0];
      if (opp === BANK || s.round < (this.cooldown.get(opp) ?? 0)) continue;
      const gives: number[][] = [[]];
      for (let h = 0; h < NUM_STREET_GROUPS; h++) {
        if (h === g) continue;
        const mem = GROUP_MEMBERS[h];
        const theirsH = mem.filter((p) => o[p] === opp);
        const mineH = mem.filter((p) => o[p] === me);
        if (theirsH.length && mineH.length && theirsH.length + mineH.length === mem.length) gives.push(mineH);
      }
      for (const give of gives) {
        const probe = tradeOffer({ proposer: me, responder: opp, give_props: give, take_props: take });
        const uMe = tradeUtility(s, me, probe);
        const uOpp = tradeUtility(s, opp, probe);
        if (uMe + uOpp <= 2 * margin) continue;
        const c = pyRound((uMe - uOpp) / 2 / 10.0) * 10;
        const offer = tradeOffer({ proposer: me, responder: opp, give_props: give, take_props: take,
          give_cash: Math.max(c, 0), take_cash: Math.max(-c, 0) });
        const k = offerKey(offer);
        if (this.proposed.has(k) && s.round - this.proposed.get(k)! < 10) continue;
        if (tradeError(s, offer) !== null) continue;
        const uFinal = tradeUtility(s, me, offer, buf);
        if (uFinal > margin && uFinal > bestU) { best = offer; bestU = uFinal; }
      }
    }
    if (best === null) this.noTradeSig = sig;
    return best;
  }
}
