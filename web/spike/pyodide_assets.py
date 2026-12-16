"""Assets for the Pyodide spike page: the handel source as a zip, the policy weights, and reference games.

    uv run --group rl python web/spike/pyodide_assets.py models/handel_rl_final.pt web/dist/spike

Writes ``handel.zip`` (the modules a game with an RL seat imports), ``policy.npz``
(``NumpyPolicy`` weights, compressed), ``policy.json`` (its config and trade mode)
and ``reference.json`` (the same games played natively, to compare with).
"""

from __future__ import annotations

import json
import sys
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from handel.bots import make_bot
from handel.rl.agent import RLAgent
from handel.rl.policy import NumpyPolicy, load_checkpoint, numpy_weights
from handel.runner import bot_seed, play_game

ROOT = Path(__file__).resolve().parents[2] / "src"
MODULES = ["handel/__init__.py", "handel/runner.py", "handel/engine/*.py", "handel/bots/*.py",
           "handel/rl/__init__.py", "handel/rl/agent.py", "handel/rl/actions.py", "handel/rl/observation.py",
           "handel/rl/candidates.py", "handel/rl/trade.py", "handel/rl/policy.py"]
SEEDS = range(5)


def reference_game(policy: NumpyPolicy, mode: str, seed: int) -> dict:
    """RL agent in seat ``seed % 4`` against three heuristic bots, as in the browser page."""
    rl = seed % 4
    agents = [RLAgent(policy, seed=bot_seed(seed, i), deterministic=True, trade_mode=mode) if i == rl
              else make_bot("heuristic", bot_seed(seed, i)) for i in range(4)]
    result, _ = play_game(agents, seed=seed)
    return {k: v for k, v in asdict(result).items() if k != "agent_stats"}


def main() -> None:
    checkpoint, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / "handel.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for pattern in MODULES:
            for f in sorted(ROOT.glob(pattern)):
                z.write(f, f.relative_to(ROOT).as_posix())
    net, meta = load_checkpoint(checkpoint)
    np.savez_compressed(out / "policy.npz", **numpy_weights(net))
    mode = meta.get("trade_mode") or "full"
    (out / "policy.json").write_text(json.dumps({"cfg": vars(net.cfg), "trade_mode": mode}))
    policy = NumpyPolicy.from_net(net)
    games, t0 = [], time.perf_counter()
    for sd in SEEDS:
        games.append(reference_game(policy, mode, sd))
    secs = (time.perf_counter() - t0) / len(SEEDS)
    (out / "reference.json").write_text(json.dumps({"games": games, "native_seconds_per_game": secs}))
    for f in ("handel.zip", "policy.npz", "policy.json", "reference.json"):
        print(f"{f}: {(out / f).stat().st_size:,} bytes")
    print(f"native CPython: {secs:.3f} s per game")


if __name__ == "__main__":
    main()
