"""The ONNX export of the policy: same choices as the numpy policy, metadata, recorded states."""

import base64
import gzip
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")  # RL tests need the "rl" dependency group; skip without it
torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")  # the "web" dependency group
pytest.importorskip("onnxscript")
from onnx.reference import ReferenceEvaluator  # noqa: E402

from handel.rl.actions import NUM_ACTIONS, NUM_PROPOSE_SLOTS  # noqa: E402
from handel.rl.onnx_export import export, record_states, torch_actions, write_states  # noqa: E402
from handel.rl.policy import NumpyPolicy, load_checkpoint, pad_candidates  # noqa: E402

CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "handel_rl_final.pt"


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    net, meta = load_checkpoint(CHECKPOINT)
    path = export(net, tmp_path_factory.mktemp("onnx") / "policy.onnx", {"trade_mode": meta["trade_mode"], "n": 1})
    return net, path


def test_the_model_is_valid_and_carries_its_metadata(exported):
    net, path = exported
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    assert [i.name for i in model.graph.input] == ["obs", "mask", "cands"]
    assert [o.name for o in model.graph.output] == ["logp", "value"]
    props = {p.key: p.value for p in model.metadata_props}
    assert props["trade_mode"] == "full" and json.loads(props["n"]) == 1


def test_the_model_picks_what_the_numpy_policy_picks(exported):
    net, path = exported
    policy = NumpyPolicy.from_net(net)
    states = record_states(policy, "full", 40, seed=3, candidate_share=0.5)
    assert sum(1 for s in states if s["cands"] is not None) == 20
    run = ReferenceEvaluator(str(path))
    for st in states:
        cands = np.zeros((1, NUM_PROPOSE_SLOTS, net.cfg.cand_features), dtype=np.float32)
        if st["cands"] is not None:
            cands[0] = pad_candidates(st["cands"])
        logp, value = run.run(None, {"obs": st["obs"][None], "mask": st["mask"][None], "cands": cands})
        assert logp.shape == (1, NUM_ACTIONS)
        assert int(np.argmax(logp[0])) == st["numpy_action"]
        legal, want, want_value = policy.distribution(st["obs"], st["mask"], st["cands"])
        np.testing.assert_allclose(logp[0][legal], want, atol=1e-4)
        assert abs(float(value[0]) - want_value) < 1e-4


def test_recorded_states_round_trip(exported, tmp_path):
    net, _ = exported
    policy = NumpyPolicy.from_net(net)
    states = record_states(policy, "full", 10, seed=5, candidate_share=0.3)
    picks = torch_actions(net, states)
    assert picks == [s["numpy_action"] for s in states]
    out = write_states(states, picks, tmp_path / "s.json.gz", net.cfg.cand_features, policy)
    doc = json.loads(gzip.decompress(out.read_bytes()))
    obs = np.frombuffer(base64.b64decode(doc["obs"]), dtype="<f4").reshape(doc["count"], doc["obs_size"])
    assert np.array_equal(obs[0], states[0]["obs"])
    assert doc["numpy_action"] == doc["torch_action"] == picks
