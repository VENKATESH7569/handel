// The bot registry: a port of `BOTS` and `make_bot` in handel/bots/__init__.py.
import type { Agent } from "../engine/runner.js";
import { HeuristicBot } from "./heuristic.js";
import { AlwaysBuyBot, RandomBot } from "./simple.js";

export const BOTS: Record<string, (seed: number | bigint) => Agent> = {
  random: (seed) => new RandomBot(seed),
  always_buy: (seed) => new AlwaysBuyBot(seed),
  heuristic: (seed) => new HeuristicBot(seed),
  heuristic_notrade: (seed) => new HeuristicBot(seed, 120, false),
};

export function makeBot(name: string, seed: number | bigint = 0): Agent {
  const factory = BOTS[name];
  if (!factory) throw new Error(`unknown bot ${JSON.stringify(name)}; choose from ${Object.keys(BOTS).sort().join(", ")}`);
  const bot = factory(seed);
  bot.name = name;
  return bot;
}
