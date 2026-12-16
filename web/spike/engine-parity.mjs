// Checks the TypeScript engine against reference data from the Python engine
// (`web/spike/record_games.py`): random sequences, the board, and whole bot games event by event.
//
//   node spike/engine-parity.mjs ../results/web/engine_reference.json.gz
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { isDeepStrictEqual } from "node:util";
import { BOARD, PyRandom, SIMPLE_BOTS, botSeed, playGame } from "../dist/handel.mjs";

const ref = JSON.parse(gunzipSync(readFileSync(process.argv[2])).toString("utf8"));
const failures = [];
const fail = (what, detail) => { if (failures.length < 20) failures.push({ what, ...detail }); else failures.length++; };

// 1. Python's random module
for (const r of ref.random) {
  const rng = new PyRandom(BigInt(r.seed));
  const got = {
    random: Array.from({ length: 50 }, () => rng.random()),
    getrandbits: [1, 3, 8, 16, 31, 32, 0, 5].map((k) => rng.getrandbits(k)),
    randbelow: [1, 2, 3, 6, 7, 16, 100, 1000].map((n) => rng.randbelow(n)),
    shuffle: (() => { const x = Array.from({ length: 20 }, (_, i) => i); rng.shuffle(x); return x; })(),
    after: rng.random(),
  };
  for (const k of Object.keys(got)) if (!isDeepStrictEqual(got[k], r[k])) fail(`random ${k}`, { seed: r.seed, got: got[k].slice?.(0, 5) ?? got[k], want: r[k].slice?.(0, 5) ?? r[k] });
}

// 2. The board
for (const b of ref.board) {
  const s = BOARD[b.index];
  const got = { index: s.index, name: s.name, kind: s.kind, group: s.group, price: s.price, rents: [...s.rents], house_cost: s.houseCost, tax: s.tax };
  if (!isDeepStrictEqual(got, b)) fail("board", { got, want: b });
}

// 3. Bot games, event by event
let events = 0, gamesOk = 0;
const t0 = performance.now();
for (const g of ref.games) {
  const agents = g.lineup.map((name, i) => SIMPLE_BOTS[name](botSeed(g.seed, i)));
  agents.forEach((a, i) => { a.name = g.lineup[i]; });
  const { result, state } = playGame(agents, g.seed, undefined, true);
  events += state.log.length;
  const k = state.log.findIndex((e, i) => !isDeepStrictEqual(e, g.log[i]));
  const want = { ...g.result };
  delete want.agent_stats;
  if (k >= 0 || state.log.length !== g.log.length) {
    const at = k >= 0 ? k : Math.min(state.log.length, g.log.length);
    fail("game log", { lineup: g.lineup, seed: g.seed, event: at, got: state.log[at], want: g.log[at] });
  } else if (!isDeepStrictEqual(result, want)) {
    fail("game result", { lineup: g.lineup, seed: g.seed, got: result, want });
  } else gamesOk++;
}
const ms = performance.now() - t0;

// Speed without logging, for the record
const t1 = performance.now();
let n = 0;
for (let seed = 0; seed < 500; seed++) {
  playGame(["random", "always_buy", "random", "always_buy"].map((b, i) => SIMPLE_BOTS[b](botSeed(seed, i))), seed);
  n++;
}
const gps = n / ((performance.now() - t1) / 1000);

console.log(JSON.stringify({
  random_seeds: ref.random.length, board_spaces: ref.board.length,
  games: ref.games.length, games_identical: gamesOk, events_compared: events,
  ts_seconds_with_logging: +(ms / 1000).toFixed(2), python_seconds_with_logging: +ref.python_seconds.toFixed(2),
  ts_games_per_second_4p_no_logging: Math.round(gps),
  failures,
}, null, 2));
process.exit(failures.length ? 1 : 0);
