// Node check: the hand-written policy picks what the numpy policy picks on the recorded states.
//
//   node parity/policy-parity.mjs public/models/handel_rl_final.bin <states.json.gz>
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { Policy } from "../dist/handel.mjs";
import { checkPolicy } from "./policy.mjs";

const [weightsPath, statesPath] = process.argv.slice(2);
const doc = JSON.parse(gunzipSync(readFileSync(statesPath)).toString("utf8"));
const t0 = performance.now();
const policy = Policy.fromBytes(readFileSync(weightsPath));
const report = { load_ms: +(performance.now() - t0).toFixed(1), ...checkPolicy(doc, policy) };
console.log(JSON.stringify(report, null, 2));
if (!report.ok) console.error("policy parity FAILED");
process.exit(report.ok ? 0 : 1);
