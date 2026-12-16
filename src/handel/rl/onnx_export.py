"""Export a policy checkpoint to ONNX, and record decision states to check the export with.

The browser runs the RL agent with onnxruntime-web, so the network must make
exactly the choices it makes in Python. This module writes:

* the ONNX model: ``PolicyNet.forward`` with padded candidates, followed by a
  log-softmax. Inputs ``obs`` ``(B, obs_size)`` float32, ``mask`` ``(B, 125)``
  bool and ``cands`` ``(B, 16, cand_features)`` float32 (zero rows where there is
  no candidate; a network without a scorer ignores it). Outputs ``logp``
  ``(B, 125)``, the log probability of every action (illegal ones about -1e9),
  and ``value`` ``(B,)``. The deterministic agent plays ``argmax(logp)``.
* optionally, decision states recorded from games of the deterministic agent
  (``trade_mode`` of the checkpoint) against three heuristic bots: the inputs,
  the action ``NumpyPolicy`` picked in the game (what ``RLSeat`` plays) and the
  action ``PolicyNet`` picks on the same inputs. A checker on the JavaScript
  side runs the ONNX model on them and compares.

    uv run --group rl --group web python -m handel.rl.onnx_export models/handel_rl_final.pt \\
        web/public/models/handel_rl_final.onnx --states results/onnx_states.json.gz --count 1000
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..bots import make_bot
from ..runner import bot_seed, play_game
from .actions import NUM_ACTIONS, NUM_PROPOSE_SLOTS
from .agent import RLAgent
from .policy import NumpyPolicy, PolicyNet, load_checkpoint, pad_candidates
from .trade import DEFAULT_TRADE_MODE

OPSET = 18


class ExportWrapper(nn.Module):
    """``PolicyNet`` with padded candidates in, log probabilities and value out."""

    def __init__(self, net: PolicyNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, obs: torch.Tensor, mask: torch.Tensor, cands: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value = self.net(obs, mask, cands if self.net.has_scorer else None)
        return torch.log_softmax(logits, dim=-1), value


def example_inputs(net: PolicyNet, batch: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    obs = torch.zeros(batch, net.cfg.obs_size)
    mask = torch.zeros(batch, NUM_ACTIONS, dtype=torch.bool)
    mask[:, 0] = True
    cands = torch.zeros(batch, NUM_PROPOSE_SLOTS, max(net.cfg.cand_features, 1))
    return obs, mask, cands


def export(net: PolicyNet, path: str | Path, meta: dict | None = None) -> Path:
    """Write ``net`` as an ONNX model (dynamic batch size) with ``meta`` as string metadata."""
    import onnx  # the ``web`` dependency group

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wrapper = ExportWrapper(net.eval()).eval()
    batch = torch.export.Dim("batch", min=1, max=4096)
    with torch.no_grad():
        torch.onnx.export(wrapper, example_inputs(net), str(out), dynamo=True, opset_version=OPSET,
                          input_names=["obs", "mask", "cands"], output_names=["logp", "value"],
                          dynamic_shapes={"obs": {0: batch}, "mask": {0: batch}, "cands": {0: batch}},
                          external_data=False)
    model = onnx.load(str(out))
    for key, val in (meta or {}).items():
        model.metadata_props.add(key=str(key), value=val if isinstance(val, str) else json.dumps(val))
    onnx.save(model, str(out))
    return out


def record_states(policy: NumpyPolicy, trade_mode: str, count: int, seed: int = 0,
                  candidate_share: float = 0.4) -> list[dict]:
    """``count`` decision states from deterministic games against three heuristic bots.

    The RL seat rotates through the four seats. About ``candidate_share`` of the
    states have trade candidates (when the games have that many), so the
    candidate scorer is checked as well as the plain policy head.
    """
    plain: list[dict] = []
    with_cands: list[dict] = []
    game = 0
    want_c = round(count * candidate_share)
    while (len(plain) < count - want_c or len(with_cands) < want_c) and game < 400:
        gseed = seed + game
        rl_seat = game % 4
        agent = RLAgent(policy, seed=gseed, deterministic=True, trade_mode=trade_mode, record=True)
        agents = [agent if i == rl_seat else make_bot("heuristic", bot_seed(gseed, i)) for i in range(4)]
        play_game(agents, seed=gseed)
        for k, st in enumerate(agent.steps):
            row = {"game": gseed, "seat": rl_seat, "step": k, "phase": st.phase, "obs": st.obs, "mask": st.mask,
                   "cands": st.cands, "numpy_action": st.action}
            (with_cands if st.cands is not None and len(st.cands) else plain).append(row)
        game += 1
    rng = random.Random(seed)
    n_c = min(len(with_cands), want_c)
    picked = rng.sample(with_cands, n_c) + rng.sample(plain, min(len(plain), count - n_c))
    picked.sort(key=lambda r: (r["game"], r["step"]))
    return picked


def torch_actions(net: PolicyNet, states: list[dict]) -> list[int]:
    return [net.act(st["obs"], st["mask"], deterministic=True, cands=st["cands"])[0] for st in states]


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def numpy_logp(policy: NumpyPolicy, st: dict) -> np.ndarray:
    """``NumpyPolicy``'s log probabilities as a full row (illegal actions -1e9, like the ONNX output)."""
    legal, logp, _ = policy.distribution(st["obs"], st["mask"], st["cands"])
    row = np.full(NUM_ACTIONS, -1e9, dtype=np.float32)
    row[legal] = logp
    return row


def write_states(states: list[dict], torch_picks: list[int], path: str | Path, cand_features: int,
                 policy: NumpyPolicy) -> Path:
    """Gzipped JSON: shapes, then each input as one base64 block of little-endian values."""
    n = len(states)
    obs = np.stack([s["obs"] for s in states]).astype("<f4")
    mask = np.stack([s["mask"] for s in states]).astype(np.uint8)
    f = max(cand_features, 1)
    cands = np.zeros((n, NUM_PROPOSE_SLOTS, f), dtype="<f4")
    n_cands = []
    for i, s in enumerate(states):
        c = s["cands"]
        n_cands.append(0 if c is None else len(c))
        if c is not None and len(c):
            cands[i] = pad_candidates(c)
    logp = np.stack([numpy_logp(policy, s) for s in states]).astype("<f4")
    doc = {"count": n, "obs_size": int(obs.shape[1]), "num_actions": NUM_ACTIONS, "slots": NUM_PROPOSE_SLOTS,
           "cand_features": f, "obs": _b64(obs), "mask": _b64(mask), "cands": _b64(cands), "n_cands": n_cands,
           "numpy_logp": _b64(logp),
           "phase": [s["phase"] for s in states], "game": [s["game"] for s in states],
           "numpy_action": [int(s["numpy_action"]) for s in states], "torch_action": [int(a) for a in torch_picks]}
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Export a policy checkpoint to ONNX.")
    ap.add_argument("checkpoint")
    ap.add_argument("out", help="the .onnx file to write")
    ap.add_argument("--states", help="also record decision states to this .json.gz file")
    ap.add_argument("--count", type=int, default=1000, help="decision states to record")
    ap.add_argument("--seed", type=int, default=0, help="first game seed for the recorded states")
    args = ap.parse_args(argv)

    net, meta = load_checkpoint(args.checkpoint)
    mode = meta.get("trade_mode") or DEFAULT_TRADE_MODE
    info = {"checkpoint": Path(args.checkpoint).name, "trade_mode": mode, "policy": vars(net.cfg),
            "run_id": meta.get("run_id", ""), "note": meta.get("note", "")}
    path = export(net, args.out, info)
    print(f"wrote {path} ({path.stat().st_size:,} bytes)")
    if args.states:
        policy = NumpyPolicy.from_net(net)
        states = record_states(policy, mode, args.count, args.seed)
        picks = torch_actions(net, states)
        same = sum(int(a == s["numpy_action"]) for a, s in zip(picks, states))
        with_c = sum(1 for s in states if s["cands"] is not None and len(s["cands"]))
        out = write_states(states, picks, args.states, net.cfg.cand_features, policy)
        print(f"wrote {out}: {len(states)} states ({with_c} with trade candidates), "
              f"torch agrees with numpy on {same}/{len(states)}")


if __name__ == "__main__":
    main()
