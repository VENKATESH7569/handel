// Loads a spike page in headless Chromium with an empty cache and reports what it downloaded and
// how long it took. Pages set `window.__result` when they are done.
//
//   node spike/measure.mjs spike/pyodide.html [--mbps 10] [--latency 40]
//
// Bytes: "wire" is what crossed the network (compressed where the server compressed it). Files
// served by this local server are not compressed, so for those "pages_gzip" estimates what
// GitHub Pages would send (it gzips text, JavaScript, JSON and WebAssembly; zip and npz are sent as they are).
import { createServer } from "node:http";
import { readFileSync, statSync } from "node:fs";
import { extname, join, normalize, resolve } from "node:path";
import { gzipSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const args = process.argv.slice(2);
const page = args[0];
const opt = (name, dflt) => { const i = args.indexOf(name); return i >= 0 ? Number(args[i + 1]) : dflt; };
const mbps = opt("--mbps", 0), latency = opt("--latency", 0);
const root = resolve(fileURLToPath(new URL("..", import.meta.url)));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
  ".wasm": "application/wasm", ".onnx": "application/octet-stream", ".zip": "application/zip", ".npz": "application/octet-stream",
  ".gz": "application/gzip", ".css": "text/css" };
const COMPRESSED_BY_PAGES = new Set([".html", ".js", ".mjs", ".json", ".wasm", ".css", ".onnx"]);

const server = createServer((req, res) => {
  const path = normalize(join(root, decodeURIComponent(new URL(req.url, "http://x").pathname)));
  if (!path.startsWith(root)) { res.writeHead(403).end(); return; }
  try {
    const body = readFileSync(path);
    res.writeHead(200, { "content-type": TYPES[extname(path)] || "application/octet-stream" }).end(body);
  } catch { res.writeHead(404).end(); }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}/`;

const browser = await chromium.launch();
const context = await browser.newContext(); // fresh profile: empty HTTP cache
const tab = await context.newPage();
const cdp = await context.newCDPSession(tab);
await cdp.send("Network.enable");
await cdp.send("Network.setCacheDisabled", { cacheDisabled: true });
if (mbps) {
  await cdp.send("Network.emulateNetworkConditions", { offline: false, latency,
    downloadThroughput: (mbps * 1e6) / 8, uploadThroughput: (mbps * 1e6) / 8 });
}
const reqs = new Map();
cdp.on("Network.responseReceived", (e) => reqs.set(e.requestId, { url: e.response.url, decoded: 0, wire: 0 }));
cdp.on("Network.dataReceived", (e) => { const r = reqs.get(e.requestId); if (r) r.decoded += e.dataLength; });
cdp.on("Network.loadingFinished", (e) => { const r = reqs.get(e.requestId); if (r) r.wire = e.encodedDataLength; });
const errors = [];
tab.on("pageerror", (e) => errors.push(String(e)));
tab.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });

const t0 = Date.now();
await tab.goto(base + page);
await tab.waitForFunction(() => window.__result !== undefined, null, { timeout: 180_000 });
const wall = Date.now() - t0;
const result = await tab.evaluate(() => window.__result);
await browser.close();
server.close();

const files = [...reqs.values()].filter((r) => r.decoded > 0 || r.wire > 0).map((r) => {
  const local = r.url.startsWith(base);
  const row = { url: local ? r.url.slice(base.length) : r.url, decoded: r.decoded, wire: r.wire };
  if (local) {
    const file = join(root, decodeURIComponent(new URL(r.url).pathname));
    const raw = statSync(file).size;
    row.pages_gzip = COMPRESSED_BY_PAGES.has(extname(file)) ? gzipSync(readFileSync(file), { level: 9 }).length : raw;
  }
  return row;
}).sort((a, b) => b.decoded - a.decoded);
const sum = (k) => files.reduce((s, f) => s + (f[k] ?? 0), 0);
const remote = files.filter((f) => f.pages_gzip === undefined);
const local = files.filter((f) => f.pages_gzip !== undefined);
const summary = {
  page, throttle: mbps ? `${mbps} Mbit/s, ${latency} ms` : "none", wall_ms: wall,
  requests: files.length,
  decoded_bytes: sum("decoded"),
  download_bytes: remote.reduce((s, f) => s + f.wire, 0) + local.reduce((s, f) => s + f.pages_gzip, 0),
  errors, result, files,
};
console.log(JSON.stringify(summary, null, 2));
