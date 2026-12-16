// Baseline bots: a port of handel/bots/simple.py and `raise_funds_action` from handel/bots/base.py.
import { END_TURN, PAY_JAIL_FINE, REJECT_TRADE, ROLL_FOR_DOUBLES, USE_JAIL_CARD, type Action, type PosAction } from "../engine/actions.js";
import { BOARD } from "../engine/board.js";
import { PyRandom } from "../engine/pyrandom.js";
import { ownsGroup } from "../engine/rules.js";
import type { Agent } from "../engine/runner.js";
import { GameState, Phase } from "../engine/state.js";

/** Liquidation order that hurts least (Python `min` with a key: the first smallest wins). */
export function raiseFundsAction(s: GameState, player: number, legal: Action[]): Action {
  const key = (a: PosAction): [number, number] => {
    const sp = BOARD[a.pos];
    if (a.type === "Mortgage") {
      const inSet = sp.group < 8 && ownsGroup(s, player, sp.group);
      return [inSet ? 2 : 0, sp.price];
    }
    return [1, sp.houseCost];
  };
  let best = legal[0] as PosAction;
  let bk = key(best);
  for (const a of legal.slice(1) as PosAction[]) {
    const k = key(a);
    if (k[0] < bk[0] || (k[0] === bk[0] && k[1] < bk[1])) { best = a; bk = k; }
  }
  return best;
}

const has = (legal: Action[], t: Action["type"]) => legal.some((a) => a.type === t);

export class RandomBot implements Agent {
  name = "random";
  rng: PyRandom;
  constructor(seed: number | bigint = 0) { this.rng = new PyRandom(seed); }

  choose(s: GameState, _player: number, legal: Action[]): Action {
    const rng = this.rng;
    if (s.phase === Phase.MANAGE) {
      const others = legal.filter((a) => a.type !== "EndTurn");
      if (!others.length || rng.random() < 0.5) return END_TURN;
      return others[Math.floor(rng.random() * others.length)];
    }
    return legal[Math.floor(rng.random() * legal.length)];
  }
}

export class AlwaysBuyBot implements Agent {
  name = "always_buy";
  rng: PyRandom;
  constructor(seed: number | bigint = 0) { this.rng = new PyRandom(seed); }

  choose(s: GameState, player: number, legal: Action[]): Action {
    const ph = s.phase;
    if (ph === Phase.BUY) return legal.find((a) => a.type === "Buy") ?? legal[0];
    if (ph === Phase.MANAGE) return legal.find((a) => a.type === "Build") ?? END_TURN;
    if (ph === Phase.JAIL) {
      if (has(legal, "UseJailCard")) return USE_JAIL_CARD;
      if (has(legal, "PayJailFine")) return PAY_JAIL_FINE;
      return ROLL_FOR_DOUBLES;
    }
    if (ph === Phase.RAISE_FUNDS) return raiseFundsAction(s, player, legal);
    return REJECT_TRADE;
  }
}

export const SIMPLE_BOTS: Record<string, (seed: number | bigint) => Agent> = {
  random: (seed) => new RandomBot(seed),
  always_buy: (seed) => new AlwaysBuyBot(seed),
};
