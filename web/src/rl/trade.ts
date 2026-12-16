// Trading helpers of the RL agent: a port of handel/rl/trade.py (only what `trade_mode = "full"` uses).
// They call the heuristic bot's own methods, as the Python helpers do.
import type { TradeOffer } from "../engine/actions.js";
import { counterError } from "../engine/rules.js";
import { GameState } from "../engine/state.js";
import { HeuristicBot, threshold, tradeUtility } from "../bots/heuristic.js";

/** The counteroffer the heuristic bot would send back to the offer on the table, or null. */
export function counterSuggestion(trader: HeuristicBot, s: GameState, player: number): TradeOffer | null {
  const offer = s.trade;
  if (offer === null || s.counters_used >= s.config.max_counters) return null;
  const counter = trader.counter(s, player, offer, trader.buffer(s, player));
  if (counter === null || counterError(s, player, counter) !== null) return null;
  return counter;
}

/** [utility, threshold]: how a fresh heuristic bot rates the offer on the table for `player`. */
export function heuristicView(s: GameState, player: number): [number, number] {
  const offer = s.trade!;
  const bot = new HeuristicBot();
  return [tradeUtility(s, player, offer, bot.buffer(s, player)), threshold(offer)];
}

/** Whether the player whose turn it is may still propose a trade this turn. */
export function canPropose(s: GameState): boolean {
  const cfg = s.config;
  return s.trades_this_turn < cfg.max_trades_per_turn && s.manage_actions < cfg.max_manage_actions;
}

/** The offer the heuristic bot would propose now, without telling the bot it was made. */
export function heuristicPick(trader: HeuristicBot, s: GameState, player: number): TradeOffer | null {
  trader.noteOutcome(s);
  if (!canPropose(s)) return null;
  return trader.findTrade(s, player, trader.buffer(s, player));
}

/** Tell the heuristic bot that its pick was proposed. */
export function notePick(trader: HeuristicBot, s: GameState, offer: TradeOffer): void {
  trader.noteProposal(s, offer);
}
