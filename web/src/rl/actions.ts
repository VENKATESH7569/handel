// The RL agent's fixed action space: a port of handel/rl/actions.py (layout in that file).
import {
  ACCEPT_TRADE, END_TURN, PAY_JAIL_FINE, REJECT_TRADE, ROLL_FOR_DOUBLES, USE_JAIL_CARD,
  type Action, type TradeOffer,
} from "../engine/actions.js";
import { BOARD_SIZE, PROPERTY_POSITIONS, STREET_POSITIONS } from "../engine/board.js";
import { GameState, Phase } from "../engine/state.js";
import { NUM_ACTIONS, NUM_PROPOSE_SLOTS, PROPOSE_START } from "./policy.js";

export const BUY = 0, DECLINE_BUY = 1, PAY_FINE = 2, USE_CARD = 3, ROLL_DOUBLES = 4, END = 5, ACCEPT = 6, REJECT = 7;
const NUM_STREETS = STREET_POSITIONS.length; // 22
const NUM_PROPERTIES = PROPERTY_POSITIONS.length; // 28
export const BUILD_START = 8;
export const SELL_START = BUILD_START + NUM_STREETS; // 30
export const MORTGAGE_START = SELL_START + NUM_STREETS; // 52
export const UNMORTGAGE_START = MORTGAGE_START + NUM_PROPERTIES; // 80
export const COUNTER_HEURISTIC = UNMORTGAGE_START + NUM_PROPERTIES; // 108
if (COUNTER_HEURISTIC + 1 !== PROPOSE_START) throw new Error("action layout does not match the policy");

const STREET_SLOT = Array.from({ length: BOARD_SIZE }, (_, p) => STREET_POSITIONS.indexOf(p));
const PROPERTY_SLOT = Array.from({ length: BOARD_SIZE }, (_, p) => PROPERTY_POSITIONS.indexOf(p));

const SIMPLE: Partial<Record<Action["type"], number>> = {
  PayJailFine: PAY_FINE, UseJailCard: USE_CARD, RollForDoubles: ROLL_DOUBLES, EndTurn: END,
  AcceptTrade: ACCEPT, RejectTrade: REJECT,
};
const SIMPLE_ACTIONS: Record<number, Action> = {
  [PAY_FINE]: PAY_JAIL_FINE, [USE_CARD]: USE_JAIL_CARD, [ROLL_DOUBLES]: ROLL_FOR_DOUBLES, [END]: END_TURN,
  [ACCEPT]: ACCEPT_TRADE, [REJECT]: REJECT_TRADE,
};

/** Index of a concrete action. Throws for actions with no index. */
export function toIndex(a: Action): number {
  switch (a.type) {
    case "Buy": return BUY;
    case "DeclineBuy": return DECLINE_BUY;
    case "Build": case "SellBuilding": {
      const slot = STREET_SLOT[a.pos];
      if (slot < 0) throw new Error(`${a.type}(${a.pos}): not a street`);
      return (a.type === "Build" ? BUILD_START : SELL_START) + slot;
    }
    case "Mortgage": case "Unmortgage": {
      const slot = PROPERTY_SLOT[a.pos];
      if (slot < 0) throw new Error(`${a.type}(${a.pos}): not a property`);
      return (a.type === "Mortgage" ? MORTGAGE_START : UNMORTGAGE_START) + slot;
    }
    default: {
      const i = SIMPLE[a.type];
      if (i === undefined) throw new Error(`${a.type} has no index in the RL action space`);
      return i;
    }
  }
}

/** The concrete action for index `i` in `state`. */
export function fromIndex(i: number, state: GameState, counter: TradeOffer | null = null,
  candidates: readonly TradeOffer[] = []): Action {
  if (i === COUNTER_HEURISTIC) {
    if (counter === null) throw new Error(`index ${i} needs the counteroffer it stands for`);
    return { type: "CounterTrade", offer: counter };
  }
  if (i >= PROPOSE_START && i < NUM_ACTIONS) {
    const k = i - PROPOSE_START;
    if (k >= candidates.length) throw new Error(`index ${i} is candidate ${k}, but there are only ${candidates.length}`);
    return state.phase === Phase.TRADE_RESPONSE ? { type: "CounterTrade", offer: candidates[k] }
      : { type: "ProposeTrade", offer: candidates[k] };
  }
  if (i === BUY) return { type: "Buy", pos: state.pending_buy };
  if (i === DECLINE_BUY) return { type: "DeclineBuy", pos: state.pending_buy };
  const a = SIMPLE_ACTIONS[i];
  if (a !== undefined) return a;
  if (i >= BUILD_START && i < SELL_START) return { type: "Build", pos: STREET_POSITIONS[i - BUILD_START] };
  if (i >= SELL_START && i < MORTGAGE_START) return { type: "SellBuilding", pos: STREET_POSITIONS[i - SELL_START] };
  if (i >= MORTGAGE_START && i < UNMORTGAGE_START) return { type: "Mortgage", pos: PROPERTY_POSITIONS[i - MORTGAGE_START] };
  if (i >= UNMORTGAGE_START && i < COUNTER_HEURISTIC) return { type: "Unmortgage", pos: PROPERTY_POSITIONS[i - UNMORTGAGE_START] };
  throw new Error(`index ${i} is reserved or out of range`);
}

/** Mask over all indices: 1 exactly for the actions in `legal`, the heuristic counter, and `candidates` slots. */
export function mask(legal: readonly Action[], counter = false, candidates = 0): Uint8Array {
  if (!(candidates >= 0 && candidates <= NUM_PROPOSE_SLOTS)) {
    throw new Error(`there are ${NUM_PROPOSE_SLOTS} candidate slots, got ${candidates} candidates`);
  }
  const m = new Uint8Array(NUM_ACTIONS);
  for (const a of legal) m[toIndex(a)] = 1;
  if (counter) m[COUNTER_HEURISTIC] = 1;
  m.fill(1, PROPOSE_START, PROPOSE_START + candidates);
  return m;
}
