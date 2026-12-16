"""Reference data from the Python engine for the TypeScript port.

    uv run python web/spike/record_games.py results/web/engine_reference.json.gz

* ``random``: Python's ``random.Random`` sequences for awkward seeds
* ``board``: every space's price, rents, house cost and tax
* ``games``: bot games (``random`` and ``always_buy``) with their full event logs and results
"""

from __future__ import annotations

import gzip
import json
import random
import sys
import time
from dataclasses import asdict

from handel.bots import make_bot
from handel.engine.board import BOARD
from handel.runner import bot_seed, play_game

SEEDS = [0, 1, 7, 42, 2**31 - 1, 2**32, 2**32 + 5, bot_seed(123456, 3), 10**30, -17]
LINEUPS = [["random", "always_buy", "random", "always_buy"], ["always_buy", "always_buy"],
           ["random"] * 6, ["always_buy", "random", "always_buy"], ["random", "random"]]
GAMES_PER_LINEUP = 40


def random_sequences() -> list[dict]:
    out = []
    for seed in SEEDS:
        r = random.Random(seed)
        floats = [r.random() for _ in range(50)]
        bits = [r.getrandbits(k) for k in (1, 3, 8, 16, 31, 32, 0, 5)]
        below = [r._randbelow(n) for n in (1, 2, 3, 6, 7, 16, 100, 1000)]
        shuffled = list(range(20))
        r.shuffle(shuffled)
        out.append({"seed": str(seed), "random": floats, "getrandbits": bits, "randbelow": below,
                    "shuffle": shuffled, "after": r.random()})
    return out


def main() -> None:
    games = []
    t0 = time.perf_counter()
    for lineup in LINEUPS:
        for seed in range(GAMES_PER_LINEUP):
            agents = [make_bot(name, bot_seed(seed, i)) for i, name in enumerate(lineup)]
            result, state = play_game(agents, seed=seed, record=True)
            games.append({"lineup": lineup, "seed": seed, "result": asdict(result), "log": state.log})
    secs = time.perf_counter() - t0
    doc = {
        "random": random_sequences(),
        "board": [{"index": s.index, "name": s.name, "kind": int(s.kind), "group": s.group, "price": s.price,
                   "rents": list(s.rents), "house_cost": s.house_cost, "tax": s.tax} for s in BOARD],
        "games": games,
        "python_seconds": secs,
    }
    with gzip.open(sys.argv[1], "wt", encoding="utf-8") as fh:
        json.dump(doc, fh)
    events = sum(len(g["log"]) for g in games)
    print(f"{len(games)} games, {events:,} events, {secs:.2f} s with logging")


if __name__ == "__main__":
    main()
