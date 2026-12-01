// Record a snapshot of a running API for the demo build:
//
//   node scripts/snapshot.mjs [http://127.0.0.1:8090] [alerts]
//   npm run build:demo        # dist-demo/index.html, one self-contained file
//
// It takes the highest-scoring alerts and the top few of each pattern, with
// everything the console shows for them: the alert, the payments around it,
// and its sender's and receiver's accounts (their payments cut to the latest
// 60, to keep the file small). A few more are held back to arrive while the
// demo is open. Verdicts are left out: every alert starts open.

import { writeFile } from "node:fs/promises";

const base = process.argv[2] ?? "http://127.0.0.1:8090";
const top = Number(process.argv[3] ?? 60);
const PER_PATTERN = 8;
const HELD = 6;

async function get(path) {
  const res = await fetch(base + path);
  if (!res.ok) throw new Error(`${path}: ${res.status} ${await res.text()}`);
  return res.json();
}

const overview = await get("/api/overview");
const all = (await get("/api/alerts?status=all&limit=5000")).map((r) => ({ ...r, status: "open", assignee: null }));

const picked = new Map();
for (const r of all.slice(0, top)) picked.set(r.tx_id, r);
for (const p of ["ring", "scatter-gather", "fan-in", "fan-out", "back-and-forth"]) {
  for (const r of all.filter((x) => x.pattern === p).slice(0, PER_PATTERN)) picked.set(r.tx_id, r);
}
const rest = all.filter((r) => !picked.has(r.tx_id));
const held = rest.filter((_, i) => i % 50 === 0).slice(0, HELD);

const alerts = {};
const graphs = {};
const accounts = {};
for (const r of [...picked.values(), ...held]) {
  const a = await get(`/api/alerts/${r.tx_id}`);
  alerts[r.tx_id] = { ...a, case: null, history: [] };
  graphs[r.tx_id] = await get(`/api/alerts/${r.tx_id}/graph`);
  for (const id of [r.src, r.dst]) {
    if (accounts[id]) continue;
    const acct = await get(`/api/accounts/${id}?at=${r.ts}`);
    accounts[id] = { ...acct, payments: acct.payments.slice(0, 60) };
  }
}

const snapshot = {
  overview: { ...overview, cases: {} },
  queue: [...picked.values()],
  held,
  alerts,
  graphs,
  accounts,
};
const json = JSON.stringify(snapshot);
await writeFile(new URL("../demo-snapshot.json", import.meta.url), json);
console.log(
  `${snapshot.queue.length} alerts (+${held.length} held back), ${Object.keys(accounts).length} accounts, ` +
    `${(json.length / 1e6).toFixed(1)} MB`,
);
