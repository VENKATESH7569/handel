// The RL agent's view of the game: a port of `encode` in handel/rl/observation.py (layout in that file).
// Values are stored in a Float32Array, rounded from float64 exactly as numpy stores them.
import { BOARD, BOARD_SIZE, GROUP_MEMBERS, PROPERTY_POSITIONS } from "../engine/board.js";
import { liquidationValue, netWorth } from "../engine/rules.js";
import { BANK, GameState, Phase } from "../engine/state.js";
import { heuristicView } from "./trade.js";

const MAX_PLAYERS = 4;
const NUM_PROPERTIES = PROPERTY_POSITIONS.length;
const PROP_FEATURES = 13;
const PLAYER_FEATURES = 8 + BOARD_SIZE; // 48
const PLAYERS_OFFSET = NUM_PROPERTIES * PROP_FEATURES; // 364
const GAME_OFFSET = PLAYERS_OFFSET + MAX_PLAYERS * PLAYER_FEATURES; // 556
const BUY_OFFSET = GAME_OFFSET + 10; // 566
const RAISE_OFFSET = BUY_OFFSET + NUM_PROPERTIES + 2; // 596
const TRADE_OFFSET = RAISE_OFFSET + 3 + MAX_PLAYERS + 1; // 604
export const OBS_SIZE = TRADE_OFFSET + 2 * NUM_PROPERTIES + 3 + MAX_PLAYERS; // 667
export const OBS_SIZE_HINT = OBS_SIZE + 2; // 669
const HINT_SCALE = 500.0;
const CASH_SCALE = 1500.0;
const NET_WORTH_SCALE = 3000.0;
const PHASE_SLOT: Partial<Record<Phase, number>> = {
  [Phase.JAIL]: 0, [Phase.BUY]: 1, [Phase.MANAGE]: 2, [Phase.RAISE_FUNDS]: 3, [Phase.TRADE_RESPONSE]: 4,
};
const PROP_SLOT = Array.from({ length: BOARD_SIZE }, (_, p) => PROPERTY_POSITIONS.indexOf(p));
const GROUP_OF = PROPERTY_POSITIONS.map((p) => BOARD[p].group);

export const clip = (x: number, lo: number, hi: number): number => (x < lo ? lo : x > hi ? hi : x);

export function usesHint(obsSize: number): boolean {
  if (obsSize === OBS_SIZE) return false;
  if (obsSize === OBS_SIZE_HINT) return true;
  throw new Error(`a policy must take ${OBS_SIZE} inputs, or ${OBS_SIZE_HINT} with the trade hint; got ${obsSize}`);
}

/** Feature vector for `player` (meant for `state.decision_player`). */
export function encode(s: GameState, player: number, hint = false): Float32Array {
  const n = s.num_players;
  if (n > MAX_PLAYERS) throw new Error(`the RL encoder supports at most ${MAX_PLAYERS} players, got ${n}`);
  const obs = new Float32Array(hint ? OBS_SIZE_HINT : OBS_SIZE);
  const { owner, houses, mortgaged } = s;
  const rel = (seat: number) => (((seat - player) % n) + n) % n;

  const groupComplete = GROUP_MEMBERS.map((members) => {
    const first = owner[members[0]];
    return first !== BANK && members.every((q) => owner[q] === first);
  });

  PROPERTY_POSITIONS.forEach((pos, j) => {
    const k = j * PROP_FEATURES;
    const o = owner[pos];
    obs[k + (o === BANK ? 4 : rel(o))] = 1;
    obs[k + 5 + houses[pos]] = 1;
    if (mortgaged[pos]) obs[k + 11] = 1;
    if (groupComplete[GROUP_OF[j]]) obs[k + 12] = 1;
  });

  const cfg = s.config;
  s.players.forEach((pl, seat) => {
    const k = PLAYERS_OFFSET + rel(seat) * PLAYER_FEATURES;
    obs[k] = 1;
    if (pl.bankrupt) return;
    obs[k + 1] = 1;
    obs[k + 2] = clip(pl.cash / CASH_SCALE, -1.0, 4.0);
    obs[k + 3] = clip(netWorth(s, seat) / NET_WORTH_SCALE, 0.0, 5.0);
    obs[k + 4 + pl.pos] = 1;
    if (pl.in_jail) obs[k + 44] = 1;
    obs[k + 45] = pl.jail_turns / cfg.max_jail_turns;
    obs[k + 46] = pl.jail_cards.length / 2.0;
    if (seat === s.current) obs[k + 47] = 1;
  });

  let k = GAME_OFFSET;
  obs[k] = s.round / cfg.max_rounds;
  obs[k + 1] = cfg.houses ? s.houses_left / cfg.houses : 0;
  obs[k + 2] = cfg.hotels ? s.hotels_left / cfg.hotels : 0;
  const slot = PHASE_SLOT[s.phase];
  if (slot !== undefined) obs[k + 3 + slot] = 1;
  obs[k + 8] = s.manage_actions / cfg.max_manage_actions;
  if (s.roll_again) obs[k + 9] = 1;

  const cash = s.players[player].cash;
  const ph = s.phase;
  if (ph === Phase.BUY && s.pending_buy >= 0) {
    const price = BOARD[s.pending_buy].price;
    obs[BUY_OFFSET + PROP_SLOT[s.pending_buy]] = 1;
    obs[BUY_OFFSET + NUM_PROPERTIES] = clip(price / Math.max(cash, 1), 0.0, 4.0);
    obs[BUY_OFFSET + NUM_PROPERTIES + 1] = clip((cash - price) / CASH_SCALE, -1.0, 4.0);
  } else if (ph === Phase.RAISE_FUNDS && s.debts.length) {
    let owed = 0;
    for (const d of s.debts) if (d.debtor === player) owed += d.amount;
    const creditor = s.debts[0].creditor;
    k = RAISE_OFFSET;
    obs[k] = clip(owed / Math.max(cash, 1), 0.0, 4.0);
    obs[k + 1] = clip(owed / CASH_SCALE, 0.0, 4.0);
    obs[k + 2] = clip(liquidationValue(s, player) / CASH_SCALE, 0.0, 4.0);
    obs[k + 3 + (creditor === BANK ? MAX_PLAYERS : rel(creditor))] = 1;
  } else if (ph === Phase.TRADE_RESPONSE && s.trade !== null) {
    const o = s.trade;
    const mine = o.responder === player;
    const [mineIn, mineOut] = mine ? [o.give_props, o.take_props] : [o.take_props, o.give_props];
    const [cashIn, cashOut] = mine ? [o.give_cash, o.take_cash] : [o.take_cash, o.give_cash];
    const other = mine ? o.proposer : o.responder;
    k = TRADE_OFFSET;
    for (const pos of mineIn) obs[k + PROP_SLOT[pos]] = 1;
    for (const pos of mineOut) obs[k + NUM_PROPERTIES + PROP_SLOT[pos]] = 1;
    k += 2 * NUM_PROPERTIES;
    obs[k] = clip(cashIn / CASH_SCALE, 0.0, 4.0);
    obs[k + 1] = clip(cashOut / CASH_SCALE, 0.0, 4.0);
    obs[k + 2] = cfg.max_counters ? (cfg.max_counters - s.counters_used) / cfg.max_counters : 0;
    obs[k + 3 + rel(other)] = 1;
    if (hint) {
      const [utility, thr] = heuristicView(s, player);
      obs[OBS_SIZE] = clip(utility / HINT_SCALE, -4.0, 4.0);
      if (utility > thr) obs[OBS_SIZE + 1] = 1;
    }
  }
  return obs;
}
