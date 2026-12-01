"""Put the API under a crowd of analysts and report how it held up.

Each simulated analyst works the queue the way the console does: load the
queue, open an alert, draw its graph, look at the sender's account, now and
then glance at the overview, and go back to the queue. There is no think time,
so 16 analysts here are far busier than 16 people would be.

    python scripts/load_api.py --analysts 16 --seconds 60
    python scripts/load_api.py --url http://localhost:8090 --analysts 1,4,16,64 --seconds 30

Only the standard library, so it runs anywhere Python does. Read the numbers
as a sanity check on one machine with ClickHouse and Postgres beside the API,
not as a capacity plan.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict


def get(url: str, timeout: float) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return 0, b""


class Recorder:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.times: dict[str, list[float]] = defaultdict(list)
        self.errors: dict[str, int] = defaultdict(int)

    def call(self, route: str, url: str, timeout: float) -> bytes | None:
        clock = time.perf_counter()
        status, body = get(url, timeout)
        took = time.perf_counter() - clock
        with self.lock:
            self.times[route].append(took)
            if status != 200:
                self.errors[route] += 1
        return body if status == 200 else None


def analyst(base: str, rec: Recorder, until: float, seed: int, timeout: float) -> None:
    rng = random.Random(seed)
    while time.monotonic() < until:
        if rng.random() < 0.1:
            rec.call("/api/overview", f"{base}/api/overview", timeout)
        pattern = rng.choice(["", "", "&pattern=ring", "&pattern=fan-out"])
        body = rec.call("/api/alerts", f"{base}/api/alerts?status=all&limit=100{pattern}", timeout)
        queue = json.loads(body) if body else []
        if not queue:
            continue
        a = rng.choice(queue)
        rec.call("/api/alerts/{id}", f"{base}/api/alerts/{a['tx_id']}", timeout)
        rec.call("/api/alerts/{id}/graph", f"{base}/api/alerts/{a['tx_id']}/graph", timeout)
        rec.call("/api/accounts/{id}", f"{base}/api/accounts/{a['src']}", timeout)


def quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def run(base: str, analysts: int, seconds: float, timeout: float) -> dict:
    rec = Recorder()
    until = time.monotonic() + seconds
    threads = [
        threading.Thread(target=analyst, args=(base, rec, until, i, timeout), daemon=True)
        for i in range(analysts)
    ]
    started = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    took = time.monotonic() - started
    rows = []
    for route, xs in sorted(rec.times.items()):
        rows.append(
            {
                "route": route,
                "requests": len(xs),
                "per_second": len(xs) / took,
                "p50_ms": 1000 * statistics.median(xs),
                "p95_ms": 1000 * quantile(xs, 0.95),
                "p99_ms": 1000 * quantile(xs, 0.99),
                "errors": rec.errors[route],
            }
        )
    total = sum(r["requests"] for r in rows)
    return {
        "analysts": analysts,
        "seconds": took,
        "requests": total,
        "per_second": total / took,
        "errors": sum(r["errors"] for r in rows),
        "p99_ms": 1000 * quantile([x for xs in rec.times.values() for x in xs], 0.99) if total else 0.0,
        "routes": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8090")
    p.add_argument("--analysts", default="16", help="one count, or several separated by commas")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--timeout", type=float, default=10)
    p.add_argument("--out", help="also write the results here as JSON")
    a = p.parse_args()

    base = a.url.rstrip("/")
    status, _ = get(f"{base}/api/health", a.timeout)
    if status != 200:
        raise SystemExit(f"no API at {base} (health check: {status or 'no answer'})")

    results = []
    for n in [int(x) for x in a.analysts.split(",")]:
        r = run(base, n, a.seconds, a.timeout)
        results.append(r)
        print(
            f"\n{n} analysts, {r['seconds']:.0f}s: {r['requests']:,} requests "
            f"({r['per_second']:.0f}/s), p99 {r['p99_ms']:.0f} ms, {r['errors']} errors"
        )
        print(f"  {'route':<24}{'req/s':>8}{'p50 ms':>9}{'p95 ms':>9}{'p99 ms':>9}{'errors':>8}")
        for row in r["routes"]:
            print(
                f"  {row['route']:<24}{row['per_second']:>8.1f}{row['p50_ms']:>9.1f}"
                f"{row['p95_ms']:>9.1f}{row['p99_ms']:>9.1f}{row['errors']:>8}"
            )
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
