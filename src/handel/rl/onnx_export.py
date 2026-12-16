"""Export a policy checkpoint to ONNX, and record decision states to check the export with.

The browser version runs its own forward pass in TypeScript (``web_export``
writes the weights for it); this ONNX export is kept as an independent
reference that a standard runtime makes the same choices. This module writes:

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
  side runs the model on them and compares (``web_export.record_states``).

    uv run --group rl --group web python -m handel.rl.onnx_export models/handel_rl_final.pt \\
        results/web/handel_rl_final.onnx --states results/web/onnx_states.json.gz --count 1000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from .actions import NUM_ACTIONS, NUM_PROPOSE_SLOTS
from .policy import NumpyPolicy, PolicyNet, load_checkpoint
from .trade import DEFAULT_TRADE_MODE
from .web_export import record_states, torch_actions, write_states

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
