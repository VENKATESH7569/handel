// The RL policy network, a port of `NumpyPolicy` in handel/rl/policy.py, reading the weights file
// that `python -m handel.rl.web_export weights` writes (format in handel/rl/web_export.py).
//
// Same maths as the numpy version: a tanh trunk, one matrix for the policy logits and the value,
// and for trade candidates the scorer
//     score = w . tanh(A . embedding + B . features + b) + skip . features + bias
// next to the log probabilities of the normal actions, in one masked softmax. Sums run in float64
// on the float32 weights; numpy works in float32, so log probabilities differ by about 1e-5 at most,
// far below the gap between the two best actions in practice (checked in CI on recorded states).

export const NUM_ACTIONS = 125;
export const NUM_PROPOSE_SLOTS = 16;
export const PROPOSE_START = NUM_ACTIONS - NUM_PROPOSE_SLOTS; // 109

export interface PolicyConfig {
  obs_size: number;
  num_actions: number;
  hidden: number[];
  cand_features: number;
  cand_hidden: number;
  max_candidates: number;
  hidden_cand_features: number[];
}

export interface WeightsHeader {
  format: number;
  policy: PolicyConfig;
  trade_mode: string;
  checkpoint: string;
  tensors: { name: string; shape: number[] }[];
}

interface Dense { w: Float32Array; b: Float32Array | null; rows: number; cols: number }

export interface Distribution {
  legal: number[]; // action indices, in the order of `logp`
  logp: Float64Array;
  value: number;
}

const WEIGHTS_FORMAT = 1;

/** Parse a weights file into its header and tensors (by state-dict name). */
export function readWeights(data: ArrayBuffer | Uint8Array): { header: WeightsHeader; tensors: Map<string, Float32Array> } {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  if (String.fromCharCode(...bytes.subarray(0, 4)) !== "HNDL") throw new Error("not a Handel weights file");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const h = view.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + h))) as WeightsHeader;
  if (header.format !== WEIGHTS_FORMAT) throw new Error(`unknown weights format ${header.format}`);
  let offset = 8 + h;
  offset += (4 - (offset % 4)) % 4;
  const tensors = new Map<string, Float32Array>();
  for (const t of header.tensors) {
    const size = t.shape.reduce((a, b) => a * b, 1);
    const arr = new Float32Array(size);
    for (let i = 0; i < size; i++) arr[i] = view.getFloat32(offset + 4 * i, true);
    tensors.set(t.name, arr);
    offset += 4 * size;
  }
  if (offset !== bytes.byteLength) throw new Error(`weights file has ${bytes.byteLength - offset} bytes after the last tensor`);
  return { header, tensors };
}

/** y = W x + b for the first layer, whose input is mostly zeros (one-hot features): `wT` is W
 * transposed, so only the columns of non-zero inputs are read. Each output still sums its terms in
 * column order, so the result is the same as `dense` gives. */
function denseSparse(layer: Dense, wT: Float32Array, x: ArrayLike<number>): Float64Array {
  const { b, rows, cols } = layer;
  const y = new Float64Array(rows);
  for (let c = 0; c < cols; c++) {
    const v = x[c];
    if (v === 0) continue;
    const base = c * rows;
    for (let r = 0; r < rows; r++) y[r] += wT[base + r] * v;
  }
  if (b) for (let r = 0; r < rows; r++) y[r] += b[r];
  return y;
}

/** y = W x + b for a row-major (rows, cols) matrix, in float64. */
function dense(layer: Dense, x: ArrayLike<number>): Float64Array {
  const { w, b, rows, cols } = layer;
  const y = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    const base = r * cols;
    for (let c = 0; c < cols; c++) acc += w[base + c] * x[c];
    y[r] = b ? acc + b[r] : acc;
  }
  return y;
}

export class Policy {
  readonly cfg: PolicyConfig;
  readonly tradeMode: string;
  readonly checkpoint: string;
  readonly hasScorer: boolean;
  private trunk: Dense[] = [];
  private firstT: Float32Array; // the first trunk layer's weights, transposed (see denseSparse)
  private head: Dense; // policy logits, then the value in the last row
  private candState: Dense | null = null;
  private candIn: Dense | null = null; // (cand_hidden, cand_features)
  private candOut: Float32Array | null = null;
  private candOutBias = 0;
  private candSkip: Float32Array | null = null;
  private candSkipBias = 0;

  constructor(header: WeightsHeader, tensors: Map<string, Float32Array>) {
    const cfg = header.policy;
    this.cfg = cfg;
    this.tradeMode = header.trade_mode;
    this.checkpoint = header.checkpoint;
    const shape = new Map(header.tensors.map((t) => [t.name, t.shape]));
    const get = (name: string): Float32Array => {
      const t = tensors.get(name);
      if (!t) throw new Error(`weights file has no tensor ${name}`);
      return t;
    };
    const layer = (name: string, bias = true): Dense => {
      const [rows, cols] = shape.get(`${name}.weight`)!;
      return { w: get(`${name}.weight`), b: bias ? get(`${name}.bias`) : null, rows, cols };
    };
    cfg.hidden.forEach((_, i) => this.trunk.push(layer(`trunk.${2 * i}`)));
    if (!this.trunk.length) throw new Error("a policy without hidden layers is not supported");
    const first = this.trunk[0];
    this.firstT = new Float32Array(first.w.length);
    for (let r = 0; r < first.rows; r++) for (let c = 0; c < first.cols; c++) this.firstT[c * first.rows + r] = first.w[r * first.cols + c];
    const p = layer("policy_head"), v = layer("value_head");
    const w = new Float32Array((p.rows + 1) * p.cols);
    w.set(p.w);
    w.set(v.w, p.rows * p.cols);
    const b = new Float32Array(p.rows + 1);
    b.set(p.b!);
    b[p.rows] = v.b![0];
    this.head = { w, b, rows: p.rows + 1, cols: p.cols };
    this.hasScorer = cfg.cand_features > 0;
    if (this.hasScorer) {
      this.candState = layer("cand_state");
      this.candIn = layer("cand_in", false);
      this.candOut = get("cand_out.weight");
      this.candOutBias = get("cand_out.bias")[0];
      this.candSkip = get("cand_skip.weight");
      this.candSkipBias = get("cand_skip.bias")[0];
    }
  }

  static fromBytes(data: ArrayBuffer | Uint8Array): Policy {
    const { header, tensors } = readWeights(data);
    return new Policy(header, tensors);
  }

  /** Legal action indices, their log probabilities and the value estimate (`NumpyPolicy.distribution`).
   * `cands` holds one feature row per trade candidate; the mask has exactly that many candidate slots on. */
  distribution(obs: ArrayLike<number>, mask: ArrayLike<number | boolean>, cands: Float32Array[] | null = null): Distribution {
    let x: ArrayLike<number> = obs;
    for (const layer of this.trunk) {
      const y = layer === this.trunk[0] ? denseSparse(layer, this.firstT, x) : dense(layer, x);
      for (let i = 0; i < y.length; i++) y[i] = Math.tanh(y[i]);
      x = y;
    }
    const out = dense(this.head, x);
    const value = out[out.length - 1];
    const n = cands === null || !this.hasScorer ? 0 : cands.length;
    const legal: number[] = [];
    const limit = n === 0 ? NUM_ACTIONS : PROPOSE_START;
    for (let i = 0; i < limit; i++) if (mask[i]) legal.push(i);
    // Log softmax over the legal actions' logits.
    let top = -Infinity;
    for (const i of legal) if (out[i] > top) top = out[i];
    let sum = 0;
    for (const i of legal) sum += Math.exp(out[i] - top);
    const lse = Math.log(sum);
    const normal = legal.map((i) => out[i] - top - lse);
    if (n === 0) return { legal, logp: Float64Array.from(normal), value };

    // Candidate scores, then one log softmax over [normal actions, candidates].
    const st = dense(this.candState!, x);
    const ci = this.candIn!;
    const scores: number[] = [];
    for (const f of cands!) {
      const h = dense(ci, f);
      let hidden = 0;
      for (let d = 0; d < h.length; d++) hidden += Math.tanh(h[d] + st[d]) * this.candOut![d];
      let skip = 0;
      for (let k = 0; k < f.length; k++) skip += f[k] * this.candSkip![k];
      scores.push(hidden + this.candOutBias + skip + this.candSkipBias);
    }
    const joint = [...normal, ...scores];
    let jtop = -Infinity;
    for (const z of joint) if (z > jtop) jtop = z;
    let jsum = 0;
    for (const z of joint) jsum += Math.exp(z - jtop);
    const jlse = jtop + Math.log(jsum);
    for (let k = 0; k < n; k++) legal.push(PROPOSE_START + k);
    return { legal, logp: Float64Array.from(joint, (z) => z - jlse), value };
  }

  /** The most likely action (the first one on a tie, like numpy's argmax): index, log probability, value. */
  act(obs: ArrayLike<number>, mask: ArrayLike<number | boolean>, cands: Float32Array[] | null = null):
    { action: number; logp: number; value: number; dist: Distribution } {
    const dist = this.distribution(obs, mask, cands);
    let k = 0;
    for (let i = 1; i < dist.logp.length; i++) if (dist.logp[i] > dist.logp[k]) k = i;
    return { action: dist.legal[k], logp: dist.logp[k], value: dist.value, dist };
  }
}
