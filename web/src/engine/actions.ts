// Actions: a port of handel/engine/actions.py. Every action has a `type` named like its Python class.

export interface TradeOffer {
  proposer: number;
  responder: number;
  give_props: readonly number[];
  take_props: readonly number[];
  give_cash: number;
  take_cash: number;
  message: string;
  promises: readonly string[];
}

export type Action =
  | { type: "Buy"; pos: number }
  | { type: "DeclineBuy"; pos: number }
  | { type: "PayJailFine" }
  | { type: "UseJailCard" }
  | { type: "RollForDoubles" }
  | { type: "Build"; pos: number }
  | { type: "SellBuilding"; pos: number }
  | { type: "Mortgage"; pos: number }
  | { type: "Unmortgage"; pos: number }
  | { type: "EndTurn" }
  | { type: "ProposeTrade"; offer: TradeOffer }
  | { type: "CounterTrade"; offer: TradeOffer }
  | { type: "AcceptTrade"; message: string }
  | { type: "RejectTrade"; message: string };

export type PosAction = Extract<Action, { pos: number }>;

export const END_TURN: Action = Object.freeze({ type: "EndTurn" });
export const PAY_JAIL_FINE: Action = Object.freeze({ type: "PayJailFine" });
export const USE_JAIL_CARD: Action = Object.freeze({ type: "UseJailCard" });
export const ROLL_FOR_DOUBLES: Action = Object.freeze({ type: "RollForDoubles" });
export const ACCEPT_TRADE: Action = Object.freeze({ type: "AcceptTrade", message: "" });
export const REJECT_TRADE: Action = Object.freeze({ type: "RejectTrade", message: "" });

export function tradeOffer(o: Partial<TradeOffer> & { proposer: number; responder: number }): TradeOffer {
  return { give_props: [], take_props: [], give_cash: 0, take_cash: 0, message: "", promises: [], ...o };
}

const sortedNums = (xs: readonly number[]) => [...xs].sort((a, b) => a - b);

/** Identity of an offer, ignoring the message (`TradeOffer.key`). */
export function offerKey(o: TradeOffer): string {
  return JSON.stringify([o.proposer, o.responder, sortedNums(o.give_props), sortedNums(o.take_props), o.give_cash, o.take_cash]);
}

/** The same deal seen from the responder's side. */
export function mirrored(o: TradeOffer): TradeOffer {
  return tradeOffer({ proposer: o.responder, responder: o.proposer, give_props: o.take_props, take_props: o.give_props,
    give_cash: o.take_cash, take_cash: o.give_cash });
}

export function offerToDict(o: TradeOffer): Record<string, unknown> {
  return { proposer: o.proposer, responder: o.responder, give_props: [...o.give_props], take_props: [...o.take_props],
    give_cash: o.give_cash, take_cash: o.take_cash, message: o.message, promises: [...o.promises] };
}
