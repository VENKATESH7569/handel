// Rules engine: a port of handel/engine/rules.py, function for function. `newGame`,
// `legalActions`, `validate` and `apply` behave exactly like their Python twins, including the
// order of legal actions, the event log and every use of the random generator.
import {
  ACCEPT_TRADE, END_TURN, PAY_JAIL_FINE, REJECT_TRADE, ROLL_FOR_DOUBLES, USE_JAIL_CARD,
  mirrored, offerKey, offerToDict, type Action, type TradeOffer,
} from "./actions.js";
import {
  BOARD, BOARD_SIZE, GROUP_MEMBERS, JAIL, Kind, PROPERTY_POSITIONS, STATION_POSITIONS, UTILITY_POSITIONS,
  mortgageInterest, unmortgageCost,
} from "./board.js";
import { CARDS, DECK_CARDS, DECK_NAMES, Deck, Effect, deckForSpace } from "./cards.js";
import { PyRandom } from "./pyrandom.js";
import { BANK, DEFAULT_CONFIG, GameState, Phase, Stage, type Debt, type GameConfig, type PlayerState } from "./state.js";

export class IllegalAction extends Error {}

// --- Precomputed tables -------------------------------------------------------

const KIND = BOARD.map((s) => s.kind);
const IS_PROPERTY = BOARD.map((s) => s.isProperty);
const IS_STREET = BOARD.map((s) => s.kind === Kind.STREET);
const MEMBERS_OF = BOARD.map((s) => (s.group >= 0 ? GROUP_MEMBERS[s.group] : []));

function nextOf(positions: readonly number[]): number[] {
  const out: number[] = [];
  for (let pos = 0; pos < BOARD_SIZE; pos++) {
    const later = positions.filter((q) => q > pos);
    out.push(later.length ? later[0] : positions[0]);
  }
  return out;
}
const NEXT_STATION = nextOf(STATION_POSITIONS);
const NEXT_UTILITY = nextOf(UTILITY_POSITIONS);

const BUY = BOARD.map((_, i) => Object.freeze({ type: "Buy", pos: i }) as Action);
const DECLINE = BOARD.map((_, i) => Object.freeze({ type: "DeclineBuy", pos: i }) as Action);
const BUILD = BOARD.map((_, i) => Object.freeze({ type: "Build", pos: i }) as Action);
const SELL = BOARD.map((_, i) => Object.freeze({ type: "SellBuilding", pos: i }) as Action);
const MORTGAGE = BOARD.map((_, i) => Object.freeze({ type: "Mortgage", pos: i }) as Action);
const UNMORTGAGE = BOARD.map((_, i) => Object.freeze({ type: "Unmortgage", pos: i }) as Action);

const NORMAL = 0, CARD_STATION = 1, CARD_UTILITY = 2;

// --- Game creation ------------------------------------------------------------

export function newGame(numPlayers = 4, seed = 0, config: GameConfig = DEFAULT_CONFIG, record = false,
  start = true): GameState {
  if (!(numPlayers >= 2 && numPlayers <= 6)) throw new RangeError("num_players must be between 2 and 6");
  if (config.auctions) throw new Error("auctions are not implemented yet");
  const rng = new PyRandom(seed);
  const decks: number[][] = [];
  for (const d of [Deck.KANS, Deck.SKARBIEC]) {
    const cards = [...DECK_CARDS[d]];
    rng.shuffle(cards);
    decks.push(cards);
  }
  const players: PlayerState[] = [];
  for (let i = 0; i < numPlayers; i++) {
    players.push({ seat: i, cash: config.starting_cash, pos: 0, in_jail: false, jail_turns: 0, jail_cards: [], bankrupt: false });
  }
  const s = new GameState(config, seed, players, rng);
  s.houses_left = config.houses;
  s.hotels_left = config.hotels;
  s.decks = decks;
  s.log = record ? [] : null;
  if (record) ev(s, "game_start", { players: numPlayers, seed });
  if (start) advance(s);
  return s;
}

// --- Queries ------------------------------------------------------------------

export function owned(s: GameState, player: number): number[] {
  return PROPERTY_POSITIONS.filter((pos) => s.owner[pos] === player);
}

export function ownsGroup(s: GameState, player: number, group: number): boolean {
  for (const pos of GROUP_MEMBERS[group]) if (s.owner[pos] !== player) return false;
  return true;
}

export function rentFor(s: GameState, pos: number, diceTotal = 7, mode = NORMAL): number {
  const owner = s.owner[pos];
  if (owner === BANK || s.mortgaged[pos]) return 0;
  const sp = BOARD[pos];
  if (sp.kind === Kind.STREET) {
    const h = s.houses[pos];
    if (h) return sp.rents[h];
    const r = sp.rents[0];
    return ownsGroup(s, owner, sp.group) ? r * 2 : r;
  }
  if (sp.kind === Kind.STATION) {
    const n = STATION_POSITIONS.filter((q) => s.owner[q] === owner).length;
    const r = sp.rents[n - 1];
    return mode === CARD_STATION ? r * 2 : r;
  }
  if (mode === CARD_UTILITY) return 10 * diceTotal;
  const n = UTILITY_POSITIONS.filter((q) => s.owner[q] === owner).length;
  return sp.rents[n - 1] * diceTotal;
}

export function liquidationValue(s: GameState, player: number): number {
  let total = 0;
  for (const pos of PROPERTY_POSITIONS) {
    if (s.owner[pos] === player) {
      const sp = BOARD[pos];
      total += s.houses[pos] * Math.floor(sp.houseCost / 2);
      if (!s.mortgaged[pos]) total += sp.mortgageValue;
    }
  }
  return total;
}

export function netWorth(s: GameState, player: number): number {
  const pl = s.players[player];
  if (pl.bankrupt) return 0;
  let v = pl.cash;
  for (const pos of PROPERTY_POSITIONS) {
    if (s.owner[pos] === player) {
      const sp = BOARD[pos];
      v += s.mortgaged[pos] ? sp.price - unmortgageCost(sp) : sp.price;
      v += s.houses[pos] * sp.houseCost;
    }
  }
  return v;
}

// --- Validation ---------------------------------------------------------------

export const E_POS = "not a valid board position";
export const E_NOT_STREET = "you can only build on (or sell buildings from) streets";
export const E_NOT_PROPERTY = "that space is not a property";
export const E_NOT_OWNER = "you do not own that property";
export const E_NO_SET = "you must own every street in the color group to build";
export const E_GROUP_MORTGAGED = "a street in that color group is mortgaged";
export const E_HOTEL = "that street already has a hotel";
export const E_UNEVEN_BUILD = "build evenly: build on the other streets of the group first";
export const E_UNEVEN_SELL = "sell evenly: sell from the streets with the most buildings first";
export const E_CASH = "not enough cash";
export const E_NO_HOUSES = "the bank has no houses left";
export const E_NO_HOTELS = "the bank has no hotels left";
export const E_NO_BUILDINGS = "that street has no buildings";
export const E_MORTGAGED = "that property is already mortgaged";
export const E_NOT_MORTGAGED = "that property is not mortgaged";
export const E_GROUP_BUILT = "sell all buildings in the color group first";
export const E_LIMIT = "action limit for this turn reached; you must end your turn";
export const MAX_MESSAGE = 500;
export const MAX_PROMISES = 3;
export const MAX_PROMISE = 200;

const inRange = (pos: unknown): pos is number => Number.isInteger(pos) && (pos as number) >= 0 && (pos as number) < BOARD_SIZE;

function buildError(s: GameState, p: number, pos: number): string | null {
  if (!inRange(pos)) return E_POS;
  if (!IS_STREET[pos]) return E_NOT_STREET;
  if (s.owner[pos] !== p) return E_NOT_OWNER;
  let lo = 5;
  for (const q of MEMBERS_OF[pos]) {
    if (s.owner[q] !== p) return E_NO_SET;
    if (s.mortgaged[q]) return E_GROUP_MORTGAGED;
    if (s.houses[q] < lo) lo = s.houses[q];
  }
  const cur = s.houses[pos];
  if (cur >= 5) return E_HOTEL;
  if (cur > lo) return E_UNEVEN_BUILD;
  if (s.players[p].cash < BOARD[pos].houseCost) return E_CASH;
  if (cur === 4) {
    if (s.hotels_left <= 0) return E_NO_HOTELS;
  } else if (s.houses_left <= 0) return E_NO_HOUSES;
  return null;
}

function sellError(s: GameState, p: number, pos: number): string | null {
  if (!inRange(pos)) return E_POS;
  if (!IS_STREET[pos]) return E_NOT_STREET;
  if (s.owner[pos] !== p) return E_NOT_OWNER;
  const cur = s.houses[pos];
  if (cur === 0) return E_NO_BUILDINGS;
  for (const q of MEMBERS_OF[pos]) if (s.houses[q] > cur) return E_UNEVEN_SELL;
  return null;
}

function mortgageError(s: GameState, p: number, pos: number): string | null {
  if (!inRange(pos)) return E_POS;
  if (!IS_PROPERTY[pos]) return E_NOT_PROPERTY;
  if (s.owner[pos] !== p) return E_NOT_OWNER;
  if (s.mortgaged[pos]) return E_MORTGAGED;
  if (IS_STREET[pos]) for (const q of MEMBERS_OF[pos]) if (s.houses[q]) return E_GROUP_BUILT;
  return null;
}

function unmortgageError(s: GameState, p: number, pos: number): string | null {
  if (!inRange(pos)) return E_POS;
  if (!IS_PROPERTY[pos]) return E_NOT_PROPERTY;
  if (s.owner[pos] !== p) return E_NOT_OWNER;
  if (!s.mortgaged[pos]) return E_NOT_MORTGAGED;
  if (s.players[p].cash < unmortgageCost(BOARD[pos])) return E_CASH;
  return null;
}

function interestOn(s: GameState, props: readonly number[]): number {
  let total = 0;
  for (const pos of props) if (s.mortgaged[pos]) total += mortgageInterest(BOARD[pos]);
  return total;
}

/** Python's `repr` of a value that should have been a board position (for error messages). */
const pyRepr = (x: unknown): string => (typeof x === "string" ? `'${x}'` : String(x));

export function tradeError(s: GameState, o: TradeOffer): string | null {
  const n = s.num_players;
  if (!o || typeof o !== "object") return "offer must be a TradeOffer";
  if (!Number.isInteger(o.responder) || !(o.responder >= 0 && o.responder < n) || o.responder === o.proposer) {
    return "invalid trade partner";
  }
  if (s.players[o.responder].bankrupt) return "that player is bankrupt";
  for (const c of [o.give_cash, o.take_cash]) {
    if (!Number.isInteger(c) || c < 0) return "cash amounts must be non-negative integers";
  }
  if (!(o.give_props.length || o.take_props.length || o.give_cash || o.take_cash)) return "the trade is empty";
  if (o.give_cash && o.take_cash) return "cash may flow in one direction only";
  const sides: [readonly number[], number, string][] = [[o.give_props, o.proposer, "you"], [o.take_props, o.responder, "they"]];
  for (const [props, holder, who] of sides) {
    if (new Set(props).size !== props.length) return "a property is listed twice";
    for (const pos of props) {
      if (!inRange(pos) || !IS_PROPERTY[pos]) return `${pyRepr(pos)} is not a property`;
      if (s.owner[pos] !== holder) return `${who} do not own ${BOARD[pos].name}`;
      if (IS_STREET[pos] && MEMBERS_OF[pos].some((q) => s.houses[q])) {
        return `${BOARD[pos].name}: sell all buildings in its color group before trading it`;
      }
    }
  }
  if (s.players[o.proposer].cash < o.give_cash + interestOn(s, o.take_props)) {
    return "proposer cannot afford the cash and mortgage interest in this trade";
  }
  if (s.players[o.responder].cash < o.take_cash + interestOn(s, o.give_props)) {
    return "responder cannot afford the cash and mortgage interest in this trade";
  }
  return null;
}

export function noteError(o: TradeOffer): string | null {
  if (typeof o.message !== "string" || o.message.length > MAX_MESSAGE) {
    return `the message must be text of at most ${MAX_MESSAGE} characters`;
  }
  if (!Array.isArray(o.promises) || o.promises.length > MAX_PROMISES) return `at most ${MAX_PROMISES} promises per offer`;
  for (const pr of o.promises) {
    if (typeof pr !== "string" || !pr.trim() || pr.length > MAX_PROMISE) {
      return `each promise must be non-empty text of at most ${MAX_PROMISE} characters`;
    }
  }
  return null;
}

export function counterError(s: GameState, player: number, o: TradeOffer): string | null {
  const cur = s.trade;
  if (cur === null) return "there is no trade offer to respond to";
  if (s.counters_used >= s.config.max_counters) {
    return `this negotiation has used all ${s.config.max_counters} counteroffers; accept or reject the offer`;
  }
  if (!o || typeof o !== "object") return "offer must be a TradeOffer";
  if (o.proposer !== player || o.responder !== cur.proposer) return `a counteroffer must go from you back to P${cur.proposer}`;
  if (offerKey(o) === offerKey(mirrored(cur))) return "that counteroffer repeats the current terms; accept the offer instead";
  return noteError(o) ?? tradeError(s, o);
}

export function validate(s: GameState, player: number, a: Action): string | null {
  const ph = s.phase;
  if (ph === Phase.GAME_OVER) return "the game is over";
  const dp = s.decision_player;
  if (player !== dp) return `it is not your decision (waiting for player ${dp})`;
  const pl = s.players[player];
  switch (a.type) {
    case "Buy":
    case "DeclineBuy":
      if (ph !== Phase.BUY) return "there is nothing to buy right now";
      if (a.pos !== s.pending_buy) return `you can only decide on position ${s.pending_buy}`;
      if (a.type === "Buy" && pl.cash < BOARD[a.pos].price) return E_CASH;
      return null;
    case "PayJailFine":
    case "UseJailCard":
    case "RollForDoubles":
      if (ph !== Phase.JAIL) return "you are not deciding how to leave jail";
      if (a.type === "PayJailFine" && pl.cash < s.config.jail_fine) return E_CASH;
      if (a.type === "UseJailCard" && !pl.jail_cards.length) return "you have no get-out-of-jail card";
      return null;
    case "SellBuilding":
    case "Mortgage":
      if (ph === Phase.MANAGE) {
        if (s.manage_actions >= s.config.max_manage_actions) return E_LIMIT;
      } else if (ph !== Phase.RAISE_FUNDS) {
        return "you can only do that while managing your properties or raising funds";
      }
      return (a.type === "SellBuilding" ? sellError : mortgageError)(s, player, a.pos);
    case "Build":
    case "Unmortgage":
    case "ProposeTrade":
    case "EndTurn":
      if (ph !== Phase.MANAGE) return "you can only do that while managing your properties after your move";
      if (a.type === "EndTurn") return null;
      if (s.manage_actions >= s.config.max_manage_actions) return E_LIMIT;
      if (a.type === "Build") return buildError(s, player, a.pos);
      if (a.type === "Unmortgage") return unmortgageError(s, player, a.pos);
      if (s.trades_this_turn >= s.config.max_trades_per_turn) return "you have used up your trade proposals for this turn";
      if (!a.offer || typeof a.offer !== "object") return "offer must be a TradeOffer";
      if (a.offer.proposer !== player) return "you must be the proposer of your own offer";
      return noteError(a.offer) ?? tradeError(s, a.offer);
    case "AcceptTrade":
    case "RejectTrade":
    case "CounterTrade":
      if (ph !== Phase.TRADE_RESPONSE) return "there is no trade offer to respond to";
      if (a.type === "CounterTrade") return counterError(s, player, a.offer);
      if (typeof a.message !== "string" || a.message.length > MAX_MESSAGE) {
        return `the message must be text of at most ${MAX_MESSAGE} characters`;
      }
      if (a.type === "AcceptTrade") return tradeError(s, s.trade!);
      return null;
  }
  return `unknown action ${JSON.stringify(a)}`;
}

export function legalActions(s: GameState, player: number): Action[] {
  const ph = s.phase;
  if (ph === Phase.GAME_OVER || player !== s.decision_player) return [];
  const pl = s.players[player];

  if (ph === Phase.MANAGE) {
    const acts: Action[] = [END_TURN];
    if (s.manage_actions >= s.config.max_manage_actions) return acts;
    for (const pos of PROPERTY_POSITIONS) {
      if (s.owner[pos] !== player) continue;
      if (s.mortgaged[pos]) {
        if (unmortgageError(s, player, pos) === null) acts.push(UNMORTGAGE[pos]);
        continue;
      }
      if (mortgageError(s, player, pos) === null) acts.push(MORTGAGE[pos]);
      if (IS_STREET[pos]) {
        if (buildError(s, player, pos) === null) acts.push(BUILD[pos]);
        if (s.houses[pos] && sellError(s, player, pos) === null) acts.push(SELL[pos]);
      }
    }
    return acts;
  }
  if (ph === Phase.BUY) {
    const pos = s.pending_buy;
    return pl.cash >= BOARD[pos].price ? [BUY[pos], DECLINE[pos]] : [DECLINE[pos]];
  }
  if (ph === Phase.JAIL) {
    const acts: Action[] = [];
    if (pl.cash >= s.config.jail_fine) acts.push(PAY_JAIL_FINE);
    if (pl.jail_cards.length) acts.push(USE_JAIL_CARD);
    acts.push(ROLL_FOR_DOUBLES);
    return acts;
  }
  if (ph === Phase.RAISE_FUNDS) {
    const acts: Action[] = [];
    for (const pos of PROPERTY_POSITIONS) {
      if (s.owner[pos] !== player) continue;
      if (IS_STREET[pos] && s.houses[pos] && sellError(s, player, pos) === null) acts.push(SELL[pos]);
      if (mortgageError(s, player, pos) === null) acts.push(MORTGAGE[pos]);
    }
    return acts;
  }
  if (ph === Phase.TRADE_RESPONSE) {
    return tradeError(s, s.trade!) === null ? [ACCEPT_TRADE, REJECT_TRADE] : [REJECT_TRADE];
  }
  throw new Error(`unhandled phase ${ph}`);
}

// --- Applying actions -----------------------------------------------------------

export function apply(s: GameState, a: Action): void {
  const p = s.decision_player;
  const err = validate(s, p, a);
  if (err !== null) throw new IllegalAction(err);
  const pl = s.players[p];
  const rec = s.log !== null;

  switch (a.type) {
    case "Buy": {
      const sp = BOARD[a.pos];
      pl.cash -= sp.price;
      s.owner[a.pos] = p;
      s.pending_buy = -1;
      if (rec) ev(s, "buy", { p, pos: a.pos, price: sp.price });
      break;
    }
    case "DeclineBuy":
      s.pending_buy = -1;
      if (rec) ev(s, "decline", { p, pos: a.pos });
      break;
    case "EndTurn":
      if (rec) ev(s, "end_turn", { p });
      nextTurn(s);
      break;
    case "Build":
      doBuild(s, p, a.pos);
      s.manage_actions += 1;
      break;
    case "SellBuilding":
      doSell(s, p, a.pos);
      if (s.phase === Phase.MANAGE) s.manage_actions += 1;
      break;
    case "Mortgage": {
      const sp = BOARD[a.pos];
      s.mortgaged[a.pos] = true;
      pl.cash += sp.mortgageValue;
      if (s.phase === Phase.MANAGE) s.manage_actions += 1;
      if (rec) ev(s, "mortgage", { p, pos: a.pos, amount: sp.mortgageValue });
      break;
    }
    case "Unmortgage": {
      const cost = unmortgageCost(BOARD[a.pos]);
      s.mortgaged[a.pos] = false;
      pl.cash -= cost;
      s.manage_actions += 1;
      if (rec) ev(s, "unmortgage", { p, pos: a.pos, amount: cost });
      break;
    }
    case "ProposeTrade":
      s.trade = a.offer;
      s.trade_id += 1;
      s.thread = [a.offer];
      s.trades_this_turn += 1;
      s.manage_actions += 1;
      s.phase = Phase.TRADE_RESPONSE;
      if (rec) {
        ev(s, "trade_proposed", { p, tid: s.trade_id, offer: offerToDict(a.offer) });
        logPromises(s, a.offer);
      }
      return;
    case "CounterTrade":
      s.trade = a.offer;
      s.thread.push(a.offer);
      if (rec) {
        ev(s, "trade_countered", { p, tid: s.trade_id, step: s.counters_used, offer: offerToDict(a.offer) });
        logPromises(s, a.offer);
      }
      return;
    case "AcceptTrade": {
      const offer = s.trade!;
      executeTrade(s, offer);
      if (rec) ev(s, "trade_accepted", { p, tid: s.trade_id, counters: s.counters_used, offer: offerToDict(offer), message: a.message });
      s.trade = null;
      s.thread = [];
      s.phase = Phase.MANAGE;
      break;
    }
    case "RejectTrade":
      if (rec) ev(s, "trade_rejected", { p, tid: s.trade_id, counters: s.counters_used, offer: offerToDict(s.trade!), message: a.message });
      s.trade = null;
      s.thread = [];
      s.phase = Phase.MANAGE;
      break;
    case "PayJailFine":
      pl.cash -= s.config.jail_fine;
      release(pl);
      s.stage = Stage.ROLL;
      if (rec) ev(s, "jail_fine", { p, amount: s.config.jail_fine });
      break;
    case "UseJailCard": {
      const cid = pl.jail_cards.shift()!;
      s.decks[CARDS[cid].deck].push(cid);
      release(pl);
      s.stage = Stage.ROLL;
      if (rec) ev(s, "jail_card_used", { p });
      break;
    }
    case "RollForDoubles": {
      const [d1, d2] = roll(s, p);
      if (d1 === d2) {
        release(pl);
        s.roll_again = false;
        s.stage = Stage.AFTER_LANDING;
        moveSteps(s, p, d1 + d2);
      } else {
        pl.jail_turns += 1;
        if (pl.jail_turns >= s.config.max_jail_turns) {
          release(pl);
          s.stored_roll = d1 + d2;
          s.stage = Stage.JAIL_FORCED_MOVE;
          charge(s, p, BANK, s.config.jail_fine, "jail fine");
        } else {
          s.stage = Stage.MANAGE;
        }
      }
      break;
    }
  }
  advance(s);
}

/** Copy-on-write `apply`: returns a new state and leaves `s` untouched. */
export function step(s: GameState, a: Action): GameState {
  const s2 = s.clone();
  apply(s2, a);
  return s2;
}

/** Run the automatic game flow until a decision is needed or the game ends. */
export function advance(s: GameState): void {
  const players = s.players;
  for (;;) {
    if (s.phase === Phase.GAME_OVER) return;
    const debts = s.debts;
    if (debts.length) {
      const d = debts[0];
      const debtor = players[d.debtor];
      if (debtor.bankrupt) { debts.shift(); continue; }
      if (debtor.cash >= d.amount) { debts.shift(); pay(s, d); continue; }
      if (debtor.cash + liquidationValue(s, d.debtor) < d.amount) { bankrupt(s, d.debtor, d.creditor, d.reason); continue; }
      s.phase = Phase.RAISE_FUNDS;
      return;
    }
    const cur = players[s.current];
    if (cur.bankrupt) { nextTurn(s); continue; }
    if (s.pending_buy >= 0) { s.phase = Phase.BUY; return; }
    const st = s.stage;
    if (st === Stage.MANAGE) { s.phase = Phase.MANAGE; return; }
    if (st === Stage.TURN_START) {
      if (cur.in_jail) { s.phase = Phase.JAIL; return; }
      s.stage = Stage.ROLL;
    } else if (st === Stage.ROLL) {
      const [d1, d2] = roll(s, s.current);
      if (d1 === d2) {
        s.doubles += 1;
        if (s.doubles >= 3) {
          if (s.log !== null) ev(s, "three_doubles", { p: s.current });
          sendToJail(s, s.current);
          s.stage = Stage.MANAGE;
          continue;
        }
      }
      s.roll_again = d1 === d2;
      s.stage = Stage.AFTER_LANDING;
      moveSteps(s, s.current, d1 + d2);
    } else if (st === Stage.AFTER_LANDING) {
      s.stage = s.roll_again && !cur.in_jail ? Stage.ROLL : Stage.MANAGE;
    } else if (st === Stage.JAIL_FORCED_MOVE) {
      s.stage = Stage.AFTER_LANDING;
      moveSteps(s, s.current, s.stored_roll);
    } else {
      throw new Error(`unknown stage ${st}`);
    }
  }
}

// --- Internals ------------------------------------------------------------------

function logPromises(s: GameState, o: TradeOffer): void {
  for (const text of o.promises) ev(s, "promise", { p: o.proposer, to: o.responder, tid: s.trade_id, text });
}

function ev(s: GameState, name: string, data: Record<string, unknown>): void {
  if (s.log !== null) s.log.push({ ...data, ev: name, turn: s.turn, round: s.round });
}

function roll(s: GameState, p: number): [number, number] {
  let d1: number, d2: number;
  const fd = s.forced_dice;
  if (fd && fd.length) {
    [d1, d2] = fd.shift()!;
  } else {
    d1 = Math.floor(s.rng.random() * 6) + 1;
    d2 = Math.floor(s.rng.random() * 6) + 1;
  }
  s.last_roll = [d1, d2];
  if (s.log !== null) ev(s, "roll", { p, dice: [d1, d2] });
  return [d1, d2];
}

function moveSteps(s: GameState, p: number, steps: number, mode = NORMAL): void {
  const pl = s.players[p];
  let pos = pl.pos + steps;
  if (pos >= BOARD_SIZE) {
    pos -= BOARD_SIZE;
    pl.cash += s.config.salary;
    if (s.log !== null) ev(s, "salary", { p, amount: s.config.salary });
  }
  pl.pos = pos;
  if (s.log !== null) ev(s, "move", { p, pos });
  land(s, p, mode);
}

function moveTo(s: GameState, p: number, target: number, mode = NORMAL): void {
  const pl = s.players[p];
  moveSteps(s, p, ((target - pl.pos) % BOARD_SIZE + BOARD_SIZE) % BOARD_SIZE || BOARD_SIZE, mode);
}

function land(s: GameState, p: number, mode = NORMAL): void {
  const pl = s.players[p];
  const pos = pl.pos;
  const kind = KIND[pos];
  if (IS_PROPERTY[pos]) {
    const owner = s.owner[pos];
    if (owner === BANK) {
      if (pl.cash >= BOARD[pos].price) s.pending_buy = pos;
      else if (s.log !== null) ev(s, "cannot_afford", { p, pos });
    } else if (owner !== p) {
      const [d1, d2] = s.last_roll;
      const r = rentFor(s, pos, d1 + d2, mode);
      if (r) charge(s, p, owner, r, "rent", pos);
    }
  } else if (kind === Kind.TAX) {
    charge(s, p, BANK, BOARD[pos].tax, "tax", pos);
  } else if (kind === Kind.KANS || kind === Kind.SKARBIEC) {
    drawCard(s, p, deckForSpace(kind)!);
  } else if (kind === Kind.GO_TO_JAIL) {
    sendToJail(s, p);
  }
}

function drawCard(s: GameState, p: number, deck: Deck): void {
  const dq = s.decks[deck];
  const cid = dq.shift()!;
  const card = CARDS[cid];
  const e = card.effect;
  if (e !== Effect.JAIL_FREE) dq.push(cid);
  if (s.log !== null) ev(s, "card", { p, deck: DECK_NAMES[deck], card: cid, text: card.text });
  const pl = s.players[p];
  switch (e) {
    case Effect.ADVANCE_TO: moveTo(s, p, card.a); break;
    case Effect.ADVANCE_TO_NEAREST_STATION: moveTo(s, p, NEXT_STATION[pl.pos], CARD_STATION); break;
    case Effect.ADVANCE_TO_NEAREST_UTILITY: moveTo(s, p, NEXT_UTILITY[pl.pos], CARD_UTILITY); break;
    case Effect.MOVE_BACK:
      pl.pos = ((pl.pos - card.a) % BOARD_SIZE + BOARD_SIZE) % BOARD_SIZE;
      if (s.log !== null) ev(s, "move", { p, pos: pl.pos });
      land(s, p);
      break;
    case Effect.GO_TO_JAIL: sendToJail(s, p); break;
    case Effect.JAIL_FREE: pl.jail_cards.push(cid); break;
    case Effect.COLLECT: pl.cash += card.a; break;
    case Effect.PAY: charge(s, p, BANK, card.a, "card"); break;
    case Effect.PAY_EACH_PLAYER:
      for (const q of s.players) if (q.seat !== p && !q.bankrupt) charge(s, p, q.seat, card.a, "card");
      break;
    case Effect.COLLECT_FROM_EACH_PLAYER:
      for (const q of s.players) if (q.seat !== p && !q.bankrupt) charge(s, q.seat, p, card.a, "card");
      break;
    case Effect.REPAIRS: {
      let total = 0;
      for (const pos of PROPERTY_POSITIONS) {
        const h = s.houses[pos];
        if (s.owner[pos] === p && h) total += h === 5 ? card.b : card.a * h;
      }
      charge(s, p, BANK, total, "repairs");
      break;
    }
  }
}

function sendToJail(s: GameState, p: number): void {
  const pl = s.players[p];
  pl.pos = JAIL;
  pl.in_jail = true;
  pl.jail_turns = 0;
  s.roll_again = false;
  s.doubles = 0;
  if (s.log !== null) ev(s, "jailed", { p });
}

function release(pl: PlayerState): void {
  pl.in_jail = false;
  pl.jail_turns = 0;
}

function charge(s: GameState, debtor: number, creditor: number, amount: number, reason: string, pos = -1): void {
  if (amount <= 0) return;
  const pl = s.players[debtor];
  if (!s.debts.length && pl.cash >= amount) {
    pl.cash -= amount;
    if (creditor !== BANK) s.players[creditor].cash += amount;
    if (s.log !== null) ev(s, "pay", { p: debtor, to: creditor, amount, reason, pos });
  } else {
    s.debts.push({ debtor, creditor, amount, reason });
    if (s.log !== null) ev(s, "debt", { p: debtor, to: creditor, amount, reason, pos });
  }
}

function pay(s: GameState, d: Debt): void {
  s.players[d.debtor].cash -= d.amount;
  if (d.creditor !== BANK && !s.players[d.creditor].bankrupt) s.players[d.creditor].cash += d.amount;
  if (s.log !== null) ev(s, "pay", { p: d.debtor, to: d.creditor, amount: d.amount, reason: d.reason, pos: -1 });
}

function doBuild(s: GameState, p: number, pos: number): void {
  const sp = BOARD[pos];
  s.players[p].cash -= sp.houseCost;
  if (s.houses[pos] === 4) {
    s.hotels_left -= 1;
    s.houses_left += 4;
  } else {
    s.houses_left -= 1;
  }
  s.houses[pos] += 1;
  if (s.log !== null) ev(s, "build", { p, pos, level: s.houses[pos], cost: sp.houseCost });
}

function doSell(s: GameState, p: number, pos: number): void {
  const half = Math.floor(BOARD[pos].houseCost / 2);
  let refund: number;
  if (s.houses[pos] === 5) {
    s.hotels_left += 1;
    const k = Math.min(4, s.houses_left);
    s.houses_left -= k;
    s.houses[pos] = k;
    refund = half * (5 - k);
  } else {
    s.houses[pos] -= 1;
    s.houses_left += 1;
    refund = half;
  }
  s.players[p].cash += refund;
  if (s.log !== null) ev(s, "sell_building", { p, pos, level: s.houses[pos], amount: refund });
}

function executeTrade(s: GameState, o: TradeOffer): void {
  const P = s.players[o.proposer];
  const R = s.players[o.responder];
  for (const pos of o.give_props) {
    s.owner[pos] = o.responder;
    if (s.mortgaged[pos]) R.cash -= mortgageInterest(BOARD[pos]);
  }
  for (const pos of o.take_props) {
    s.owner[pos] = o.proposer;
    if (s.mortgaged[pos]) P.cash -= mortgageInterest(BOARD[pos]);
  }
  P.cash += o.take_cash - o.give_cash;
  R.cash += o.give_cash - o.take_cash;
}

function bankrupt(s: GameState, p: number, creditor: number, reason: string): void {
  const pl = s.players[p];
  for (const pos of PROPERTY_POSITIONS) {
    const n = s.houses[pos];
    if (s.owner[pos] === p && n) {
      if (n === 5) s.hotels_left += 1;
      else s.houses_left += n;
      pl.cash += n * Math.floor(BOARD[pos].houseCost / 2);
      s.houses[pos] = 0;
    }
  }
  const toPlayer = creditor !== BANK && !s.players[creditor].bankrupt;
  if (toPlayer) {
    const cr = s.players[creditor];
    cr.cash += pl.cash;
    cr.jail_cards.push(...pl.jail_cards);
    for (const pos of PROPERTY_POSITIONS) if (s.owner[pos] === p) s.owner[pos] = creditor;
  } else {
    for (const pos of PROPERTY_POSITIONS) {
      if (s.owner[pos] === p) {
        s.owner[pos] = BANK;
        s.mortgaged[pos] = false;
      }
    }
    for (const cid of pl.jail_cards) s.decks[CARDS[cid].deck].push(cid);
  }
  pl.cash = 0;
  pl.jail_cards = [];
  pl.bankrupt = true;
  pl.in_jail = false;
  s.bankrupt_order.push(p);
  s.debts = s.debts.filter((d) => d.debtor !== p);
  if (s.trade !== null && (s.trade.proposer === p || s.trade.responder === p)) {
    s.trade = null;
    s.thread = [];
  }
  if (p === s.current) s.pending_buy = -1;
  if (s.log !== null) ev(s, "bankrupt", { p, creditor: toPlayer ? creditor : BANK, reason });
  if (s.players.filter((q) => !q.bankrupt).length <= 1) finish(s, "bankruptcy");
}

function nextTurn(s: GameState): void {
  s.trade = null;
  s.thread = [];
  s.trades_this_turn = 0;
  s.manage_actions = 0;
  s.doubles = 0;
  s.roll_again = false;
  s.pending_buy = -1;
  const n = s.num_players;
  let c = s.current;
  for (;;) {
    c += 1;
    if (c >= n) {
      c = 0;
      s.round += 1;
      if (s.round >= s.config.max_rounds) {
        finish(s, "turn_cap");
        return;
      }
    }
    if (!s.players[c].bankrupt) break;
  }
  s.current = c;
  s.turn += 1;
  s.stage = Stage.TURN_START;
}

function finish(s: GameState, reason: string): void {
  s.phase = Phase.GAME_OVER;
  s.end_reason = reason;
  s.debts.length = 0;
  s.pending_buy = -1;
  s.trade = null;
  s.thread = [];
  const alive = s.active_players();
  if (alive.length === 1) {
    s.winner = alive[0];
  } else {
    // Python's max with key (net worth, cash, -seat): the first maximum wins.
    let best = alive[0];
    for (const q of alive.slice(1)) {
      const a = netWorth(s, q), b = netWorth(s, best);
      if (a > b || (a === b && (s.players[q].cash > s.players[best].cash
        || (s.players[q].cash === s.players[best].cash && -q > -best)))) best = q;
    }
    s.winner = best;
  }
  if (s.log !== null) {
    ev(s, "game_over", { reason, winner: s.winner, net_worth: s.players.map((_, q) => netWorth(s, q)) });
  }
}
