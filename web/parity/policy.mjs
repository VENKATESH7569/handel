// Checks the hand-written policy against the numpy policy on recorded decision states
// (`python -m handel.rl.web_export states`). Shared by the Node check and the browser check.

export const TOLERANCE = 1e-4; // largest allowed difference to numpy's log probability of any legal action

const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
const f32 = (b64) => new Float32Array(bytes(b64).buffer);

/** Same action as numpy on every state, log probabilities within `TOLERANCE`. */
export function checkPolicy(doc, policy) {
  const obs = f32(doc.obs), cands = f32(doc.cands), npLogp = f32(doc.numpy_logp);
  const mask = bytes(doc.mask);
  const { count: n, obs_size: O, num_actions: A, slots: S, cand_features: F } = doc;
  let sameNumpy = 0, sameTorch = 0, maxDiff = 0, minMargin = Infinity, worst = -1;
  const mismatches = [];
  const times = [];
  for (let i = 0; i < n; i++) {
    const rows = Array.from({ length: doc.n_cands[i] }, (_, k) => cands.subarray((i * S + k) * F, (i * S + k + 1) * F));
    const t = performance.now();
    const { action, dist } = policy.act(obs.subarray(i * O, (i + 1) * O), mask.subarray(i * A, (i + 1) * A), rows.length ? rows : null);
    times.push(performance.now() - t);
    if (action === doc.numpy_action[i]) sameNumpy++; else mismatches.push({ i, ts: action, numpy: doc.numpy_action[i] });
    if (action === doc.torch_action[i]) sameTorch++;
    let best = -Infinity, second = -Infinity;
    dist.legal.forEach((k, j) => {
      const lp = dist.logp[j];
      maxDiff = Math.max(maxDiff, Math.abs(lp - npLogp[i * A + k]));
      if (lp > best) { second = best; best = lp; } else if (lp > second) second = lp;
    });
    if (dist.legal.length > 1 && best - second < minMargin) { minMargin = best - second; worst = i; }
  }
  times.sort((x, y) => x - y);
  return {
    states: n, with_candidates: doc.n_cands.filter((c) => c > 0).length,
    same_as_numpy: sameNumpy, same_as_torch: sameTorch,
    max_abs_logp_diff_vs_numpy: maxDiff, tolerance: TOLERANCE, min_top2_margin: minMargin, min_margin_state: worst,
    decision_ms_median: +times[n >> 1].toFixed(3), decision_ms_p99: +times[Math.floor(n * 0.99)].toFixed(3),
    mismatches: mismatches.slice(0, 10),
    ok: n >= 1000 && sameNumpy === n && maxDiff <= TOLERANCE,
  };
}
