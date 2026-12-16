// Runs the exported policy in onnxruntime-web (WASM backend, the one browsers use) on the
// decision states recorded by `python -m handel.rl.onnx_export --states`, and checks that it
// picks the same action as the numpy policy (what RLSeat plays) and the PyTorch policy.
//
//   node spike/onnx-parity.mjs ../results/web/handel_rl_final.onnx ../results/web/onnx_states.json.gz
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import * as ort from "onnxruntime-web";

const [modelPath, statesPath] = process.argv.slice(2);
const doc = JSON.parse(gunzipSync(readFileSync(statesPath)).toString("utf8"));
const bytes = (b64) => { const b = Buffer.from(b64, "base64"); return new Uint8Array(b.buffer, b.byteOffset, b.length); };
const f32 = (b64) => { const u = bytes(b64); return new Float32Array(u.slice().buffer); };
const obs = f32(doc.obs), cands = f32(doc.cands), npLogp = f32(doc.numpy_logp);
const mask = bytes(doc.mask);
const { count: n, obs_size: O, num_actions: A, slots: S, cand_features: F } = doc;

ort.env.wasm.numThreads = 1;
const t0 = performance.now();
const session = await ort.InferenceSession.create(readFileSync(modelPath), { executionProviders: ["wasm"] });
const loadMs = performance.now() - t0;

const argmax = (row) => { let k = 0; for (let i = 1; i < row.length; i++) if (row[i] > row[k]) k = i; return k; };
let sameNumpy = 0, sameTorch = 0, maxDiff = 0, minMargin = Infinity, worst = -1;
const mismatches = [];
const times = [];
for (let i = 0; i < n; i++) {
  const feeds = {
    obs: new ort.Tensor("float32", obs.subarray(i * O, (i + 1) * O), [1, O]),
    mask: new ort.Tensor("bool", mask.subarray(i * A, (i + 1) * A), [1, A]),
    cands: new ort.Tensor("float32", cands.subarray(i * S * F, (i + 1) * S * F), [1, S, F]),
  };
  const t = performance.now();
  const out = await session.run(feeds);
  times.push(performance.now() - t);
  const logp = out.logp.data;
  const a = argmax(logp);
  if (a === doc.numpy_action[i]) sameNumpy++; else mismatches.push({ i, onnx: a, numpy: doc.numpy_action[i] });
  if (a === doc.torch_action[i]) sameTorch++;
  // Largest difference to numpy over the legal actions, and the gap between the two best ones.
  const legal = [];
  for (let k = 0; k < A; k++) if (mask[i * A + k]) legal.push(k);
  let best = -Infinity, second = -Infinity;
  for (const k of legal) {
    const d = Math.abs(logp[k] - npLogp[i * A + k]);
    if (d > maxDiff) maxDiff = d;
    if (logp[k] > best) { second = best; best = logp[k]; } else if (logp[k] > second) second = logp[k];
  }
  if (legal.length > 1 && best - second < minMargin) { minMargin = best - second; worst = i; }
}
times.sort((x, y) => x - y);
const withCands = doc.n_cands.filter((c) => c > 0).length;
console.log(JSON.stringify({
  states: n, with_candidates: withCands,
  same_as_numpy: sameNumpy, same_as_torch: sameTorch,
  max_abs_logp_diff_vs_numpy: maxDiff, min_top2_margin: minMargin, min_margin_state: worst,
  session_load_ms: +loadMs.toFixed(1),
  decision_ms_median: +times[n >> 1].toFixed(3), decision_ms_p99: +times[Math.floor(n * 0.99)].toFixed(3),
  mismatches: mismatches.slice(0, 10),
}, null, 2));
process.exit(sameNumpy === n && sameTorch === n ? 0 : 1);
