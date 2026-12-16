// The RL agent: a port of `RLAgent` (handel/rl/agent.py) as `RLSeat` plays it in tournaments and
// handel-play: the most likely action at every decision, `trade_mode = "full"` (the network answers
// offers, may counter, and proposes trades chosen from the candidates of candidates.ts).
import { offerKey, type Action, type TradeOffer } from "../engine/actions.js";
import type { Agent } from "../engine/runner.js";
import { GameState, Phase } from "../engine/state.js";
import { HeuristicBot } from "../bots/heuristic.js";
import { fromIndex, mask } from "./actions.js";
import { COUNTER_LEVELS, candidateFeatures, counterCandidates, proposalCandidates, withMessage, type Candidate } from "./candidates.js";
import { encode, usesHint } from "./observation.js";
import { PROPOSE_START, type Distribution, type Policy } from "./policy.js";
import { canPropose, counterSuggestion, heuristicPick, notePick } from "./trade.js";

export const REPEAT_WAIT = 5; // rounds before an offer this seat proposed is listed as a candidate again

/** What the network saw and chose at its latest decision (for explaining moves in the page). */
export interface Decision {
  phase: Phase;
  dist: Distribution;
  action: number;
  candidates: Candidate[];
  counter: TradeOffer | null;
}

export class RLAgent implements Agent {
  name: string;
  readonly policy: Policy;
  readonly trader: HeuristicBot;
  private hint: boolean;
  private maxCandidates: number;
  private hiddenFeatures: number[];
  private offered = new Map<string, number>(); // offer key -> round in which I proposed it
  private open: [number, number, TradeOffer] | null = null; // (trade id, my seat, my last proposal)
  decisions = 0;
  answers = [0, 0, 0]; // offers this seat accepted, rejected, countered
  trades = [0, 0, 0, 0]; // proposals, of which heuristic picks, of which deals; own counteroffers
  last: Decision | null = null;

  constructor(policy: Policy, seed: number | bigint = 0, name = "rl") {
    if (policy.tradeMode !== "full" || !policy.hasScorer) {
      throw new Error(`the browser agent plays trade_mode "full" with a candidate scorer, not ${JSON.stringify(policy.tradeMode)}`);
    }
    this.policy = policy;
    this.name = name;
    this.hint = usesHint(policy.cfg.obs_size);
    this.maxCandidates = policy.cfg.max_candidates;
    this.hiddenFeatures = [...(policy.cfg.hidden_cand_features ?? [])];
    this.trader = new HeuristicBot(seed);
  }

  choose(state: GameState, player: number, legal: Action[]): Action {
    this.settle(state);
    if (state.phase === Phase.TRADE_RESPONSE) {
      const action = this.answer(state, player, legal);
      this.answers[action.type === "AcceptTrade" ? 0 : action.type === "CounterTrade" ? 2 : 1] += 1;
      return action;
    }
    if (state.phase === Phase.MANAGE) {
      const candidates = this.proposals(state, player);
      if (candidates.length) return this.ask(state, player, legal, null, candidates);
    }
    if (legal.length === 1) return legal[0];
    return this.ask(state, player, legal);
  }

  /** Call once with the final state: counts a proposal that was still open when the game ended. */
  finish(state: GameState): void { this.settle(state); }

  private answer(state: GameState, player: number, legal: Action[]): Action {
    let counter = counterSuggestion(this.trader, state, player);
    let skip = new Set<string>();
    if (counter !== null) {
      skip = new Set([offerKey(counter)]);
      counter = withMessage(counter, true);
    }
    const candidates = counterCandidates(state, player, Math.min(COUNTER_LEVELS, this.maxCandidates), skip);
    if (counter === null && !candidates.length && legal.length === 1) return legal[0];
    return this.ask(state, player, legal, counter, candidates);
  }

  private proposals(state: GameState, player: number): Candidate[] {
    const pick = heuristicPick(this.trader, state, player); // also keeps the heuristic bot's books up to date
    if (!canPropose(state)) return [];
    const recent = new Set<string>();
    for (const [k, r] of this.offered) if (state.round - r < REPEAT_WAIT) recent.add(k);
    return proposalCandidates(state, player, this.maxCandidates, pick, recent);
  }

  private opened(state: GameState, player: number, offer: TradeOffer, pick: boolean): void {
    this.trades[0] += 1;
    this.trades[1] += Number(pick);
    this.offered.set(offerKey(offer), state.round);
    this.open = [state.trade_id + 1, player, offer];
  }

  /** If my last proposal's negotiation is over, count it as a deal when the squares changed hands. */
  private settle(state: GameState): void {
    if (this.open === null) return;
    const [tid, me, offer] = this.open;
    if (state.trade !== null && state.trade_id === tid) return;
    this.open = null;
    const owner = state.owner;
    if ((offer.give_props.length || offer.take_props.length) && offer.take_props.every((p) => owner[p] === me)
      && offer.give_props.every((p) => owner[p] === offer.responder)) this.trades[2] += 1;
  }

  private ask(state: GameState, player: number, legal: Action[], counter: TradeOffer | null = null,
    candidates: Candidate[] = []): Action {
    const obs = encode(state, player, this.hint);
    const m = mask(legal, counter !== null, candidates.length);
    let feats: Float32Array[] | null = null;
    if (candidates.length) {
      feats = candidateFeatures(state, player, candidates);
      for (const row of feats) for (const k of this.hiddenFeatures) row[k] = 0;
    }
    const { action: i, dist } = this.policy.act(obs, m, feats);
    this.decisions += 1;
    this.last = { phase: state.phase, dist, action: i, candidates, counter };
    if (i >= PROPOSE_START) {
      const chosen = candidates[i - PROPOSE_START];
      if (state.phase === Phase.MANAGE) {
        if (chosen.pick) notePick(this.trader, state, chosen.offer);
        this.opened(state, player, chosen.offer, chosen.pick);
        return { type: "ProposeTrade", offer: chosen.offer };
      }
      this.trades[3] += 1;
      return { type: "CounterTrade", offer: chosen.offer };
    }
    return fromIndex(i, state, counter);
  }
}
