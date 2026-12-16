// Web Worker for the browser check: loads the engine, the weights and the reference data, runs the
// policy and game checks and a speed test, and posts the report. The page stays responsive meanwhile.
import * as lib from "../dist/handel.mjs";
import { checkGames, speed } from "./games.mjs";
import { checkPolicy } from "./policy.mjs";

async function fetchJsonGz(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const text = await new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).text();
  return JSON.parse(text);
}

self.onmessage = async ({ data }) => {
  try {
    const t0 = performance.now();
    const res = await fetch(data.weights);
    if (!res.ok) throw new Error(`${data.weights}: HTTP ${res.status}`);
    const policy = lib.Policy.fromBytes(await res.arrayBuffer());
    const loadMs = performance.now() - t0;
    self.postMessage({ progress: "weights loaded" });
    const policyReport = checkPolicy(await fetchJsonGz(data.states), policy);
    self.postMessage({ progress: "policy checked" });
    const games = checkGames(await fetchJsonGz(data.games), lib, policy);
    self.postMessage({ progress: "games checked" });
    const speeds = [speed(lib, policy, ["heuristic", "heuristic", "heuristic", "heuristic"], 200),
      speed(lib, policy, ["rl", "heuristic", "heuristic", "heuristic"], 50)];
    self.postMessage({ done: { weights_load_ms: +loadMs.toFixed(1), policy: policyReport, games, speed: speeds } });
  } catch (err) {
    self.postMessage({ error: String(err?.stack ?? err) });
  }
};
