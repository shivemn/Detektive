# Graph engine

Weeks 5 to 9 add the engine's core: a live graph of who paid whom over a
sliding window of event time (`crates/graph`), fed by the consumer, and the
features read off it for every payment: degree, fan-in, fan-out, repeats
between a pair (week 6), the temporal cycles a payment closes (week 7), the
shape of those rings, scatter-gather and gather-scatter (week 8). Week 9
checks all of it against NetworkX and adds a parallel batch mode that gives
the same answers.

```
Redpanda --> consumer --> watermarks (one clock per partition)
                     \--> engine: window graph --advance--> evict old payments
                                              --insert---> degree and fan features
                                              --search---> cycles this payment closes, ring shape
                                              --search---> widest scatter-gather it is part of
```

## The window graph

Accounts are nodes. Every payment is its own edge, so two accounts can be
joined by many edges: a **directed multigraph**. Laundering patterns are
about time as much as structure ("14 new accounts paid in within a few hours,
then the money left"), so the graph only keeps payments inside a window of
event time, four days by default (the cycles section explains why). When the
watermark passes `t`, every payment older than `t - window` is evicted.

**Layout.** Each account has two adjacency lists, payments out and payments
in, with the time, the other account, the amount and the payment format
stored in the list itself. Walking a neighbourhood reads one contiguous list instead of
following pointers into a shared edge table. A matrix would need
515,000 × 515,000 cells for a graph where the average account has a handful
of edges; a compressed sparse row layout (CSR) is the fastest to read but has
to be rebuilt to change, and this graph changes on every payment. Adjacency
lists are the usual choice for a sparse graph that is updated constantly.

**Eviction.** An expiry index, ordered by time, says which payments leave the
window next, so advancing the window touches only what is leaving. Each
evicted payment is popped from the front of its two adjacency lists: payments
arrive almost in time order, so the oldest is almost always at the front. A
late payment can sit behind a newer one. It then lingers in the list after
leaving the window until the payments in front of it go too. The live counts
come from the expiry index and are exact either way, and every read filters
by the window, so a lingering payment is never seen.

**Bounded memory.** Memory follows the number of payments inside one window,
not how long the stream has run. An account with nothing left in the window
gives its memory back. On HI-Small (the fullest windows are the first days,
which are unusually busy):

| Window | Largest window | Accounts in it | Approx. memory | Speed, whole file |
| --- | --- | --- | --- | --- |
| 1 hour | 344,747 payments | 272,661 | 30 MB | 1.03 M payments/s |
| 24 hours | 1,115,882 | 437,135 | 94 MB | 0.41 M/s |
| **4 days (default)** | 2,284,988 | 511,553 | 183 MB | 0.27 M/s |
| 7 days | 3,732,489 | 513,515 | 288 MB | 0.14 M/s |

One core of a cloud VM, release build, after loading the file, with every
feature (degree, fan, cycles, ring shape, scatter-gather) computed for every
payment but not written out. Most of the time goes to the pattern searches,
whose cost grows with the window; the degree and fan features alone ran at
1.2 to 1.7 M payments/s for any of these windows. Run it yourself:

```bash
cargo run --release -p detektive-graph -- data/raw/HI-Small_Trans.csv
```

## Watermarks

Payments are evicted on the **watermark**, the event time the whole stream is
known to have reached, not on the newest event seen. Week 4 measured why:
three partitions are read at slightly different speeds, and a consumer
catching up on a backlog reads one partition far ahead of the others, by more
than 48 hours of event time (see
[observability.md](observability.md#a-full-run-how-late-do-events-arrive)).
Evicting on the newest event would throw away payments that still belong in
the window before they arrive.

So each partition keeps its own clock, the newest event it has delivered,
and the watermark is the slowest of them. Each partition arrives in order
(the replayer sends in order and the idempotent producer keeps order within a
partition), so nothing should arrive behind its own partition's clock. The
consumer counts any that do, as
`detektive_consumer_behind_partition_total{partition}`: it is the direct
check of that claim, and it stays 0 in the tests and the smoke run.

Two refinements, each found by a test:

- **Assigned but silent partitions hold the watermark.** When the consumer
  is given partitions 0, 1 and 2 and partition 0 delivers a burst first, the
  watermark must not move on partition 0's clock alone. The consumer passes
  each assignment from librdkafka's rebalance callback to the watermarks,
  and a partition that has delivered nothing yet holds the watermark where it
  is. Without this, the end-to-end test (3,000 payments, 50 hours, three
  partitions) refused 912 payments as too late; with it, none.
- **Idle partitions stop holding it.** A partition silent for 10 s of wall
  clock (`--idle-partition-secs`) is left out until it delivers again, or a
  quiet partition would stop the window forever. The cost: if it comes back
  with older events, they arrive behind the watermark. They still go into the
  graph if they are inside the window; ones older than the window are
  refused and counted (`detektive_graph_too_late_total`), never dropped
  silently.

The watermark never moves backwards.

## Features (week 6)

For a payment from S to R, right after it goes into the window:

| Feature | Meaning |
| --- | --- |
| `src_out_degree`, `src_in_degree` | payments S sent / received in the window |
| `src_fan_out`, `src_fan_in` | distinct accounts S paid / was paid by |
| `dst_in_degree`, `dst_out_degree` | the same for R |
| `dst_fan_in`, `dst_fan_out` | |
| `pair_count` | payments from S to R in the window, this one included |

Degree counts repeats; fan counts distinct counterparties. These are the
simplest graph features and the ones the Graph Feature Preprocessor
(Blanuša et al., 2024) starts from; cycles follow below, scatter-gather in
week 8.

**Streaming aggregation.** Recounting a neighbourhood for every payment would
cost as much as the account's degree, and the busiest account in HI-Small
pays 10,912 different accounts in one day. Instead every account keeps a
running count of payments per counterparty, in each direction, updated when a
payment enters the window and when it leaves. Fan-out is the number of
counterparties with a non-zero count; the pair count is one lookup. All nine
features cost nine lookups for any account, hub or not.

**Degree distribution.** Measured in week 6, when the window was 24 hours.
In the fullest 24-hour window of HI-Small (437,073 accounts):

| | median | p99 | p99.9 | max |
| --- | --- | --- | --- | --- |
| fan-in | 1 | 4 | 7 | 92 |
| fan-out | 1 | 6 | 10 | 10,912 |

Almost every account deals with one to three others. Fan-in falls off quickly
(a power-law fit to the tail gives an exponent of about 3.2, steep for a real
payment network). Fan-out has the same steep body plus about 15 hubs paying
hundreds to 10,912 accounts a day, the simulator's equivalent of payroll or
large merchants. This is why the features are kept as counts, not sums over
neighbours, and why a single hub must not slow anything down.

**A first look at the signal.** Joining the features to the labels over the
whole file (a description, not a model result; models are trained and judged
under the protocol in week 10):

| Share of payments where... | normal | laundering |
| --- | --- | --- |
| it is S's first payment to R in 24 h (`pair_count` = 1) | 39% | 83% |
| R was paid by 2+ accounts (`dst_fan_in` ≥ 2) | 44% | 58% |
| R has not paid anyone yet (`dst_out_degree` = 0) | 49% | 65% |

Laundering money mostly moves between accounts that have not just been
dealing with each other, into accounts that are collecting from several
places. That is what the single-row floor model in the results table cannot
see.

## Cycles (week 7)

A cycle is money that comes back: A pays B, B pays C, C pays A. In a
**temporal** cycle the payments also happen in that order, each no earlier
than the one before. Laundering cycles have to be temporal, since money must
arrive before it can move on. A ring whose payments run backwards in time is
just accounts that know each other.

| Feature | Meaning |
| --- | --- |
| `cycles` | distinct temporal cycles this payment closes |
| `shortest_cycle` | payments in the shortest of them (0 if none) |
| `src_cycles`, `dst_cycles` | cycles found in the window that S / R is part of |

A cycle is only found when its last payment arrives, after the earlier ones
were scored. `src_cycles` and `dst_cycles` carry the finding to every later
payment of the accounts in the ring, until the ring's oldest payment leaves
the window.

**Why the window is now four days.** The patterns file that comes with
HI-Small lists 54 laundering cycles, of 2 to 12 payments each. They take
days, not hours:

| A cycle's payments all fall within | 6 h | 24 h | 48 h | 72 h | 96 h |
| --- | --- | --- | --- | --- | --- |
| cycles (of 54) | 1 | 5 | 12 | 27 | 54 |

The longest takes 95.6 hours. With the week 6 window of 24 hours the engine
could see at most 5 of them; with four days it can see all. The fan patterns
are just as slow (median 77 to 85 hours), so the degree and fan features
moved to the same window.

**The search.** When a payment from U to V arrives, every new cycle it
completes ends with it. So the search looks for chains V → … → U whose
payments are in time order, no later than this one, inside the window, with
no account twice, and at most 12 payments including this one. It runs
backwards from U over payments *into* each account, going back in time:

- time only runs one way, so every step tightens the bound on the next
  (earlier) payment, and most chains die within a step or two;
- it goes against the grain of fan-out. An account pays up to 14,230 others
  in four days but is paid by at most 545, so walking incoming payments
  branches far less than walking outgoing ones.

**Counting accounts, not payments.** Ten payments each way between B and C
would be a hundred cycles if every combination counted, and it is one ring.
A cycle here is a sequence of accounts with at least one run of payments in
time order. Between each pair the search takes the latest suitable payment:
the later that one is, the more room earlier payments have, so if any run
exists, this one does. Each search also returns the shortest cycle it found
as actual payments, oldest first: the start of an explanation for an alert.

**A budget.** Enumerating cycles is exponential in the worst case. Each
search may look at 100,000 payments (`--cycle-budget`); past that it stops
and says so, and the consumer counts it. On HI-Small no search reached it.

**Results on HI-Small** (4-day window, cycles of up to 12 payments, the
whole file in time order):

- 3,357 payments closed 3,602 cycles; no search ran out of budget.
- **49 of the 54 laundering cycles were caught as they closed**: every one
  of the 49 whose payments are in time order. The other 5 (rings of 4, 7, 7,
  7 and 10 payments) are rings whose payments are not in time order: in one,
  the second payment happens a day after the third. By the definition above
  they are not cycles money could flow round, so the search does not see
  them. With the old 24-hour window it caught 11.
- Among all payments, 0.10% are laundering. Among the 3,357 that close a
  cycle, 9.7% are; among the 91 whose shortest cycle has 3 or more payments,
  61.5% are. Rings of two (A pays B, B pays A) are mostly normal (8.3%
  laundering) but still 80 times the base rate. Payments by or to an account
  already in a cycle: 1.6% of 26,446. As before, this is a description over
  the whole file, not a model result.

Reproduce it (needs the patterns file next to the data):

```bash
cargo run --release -p detektive-graph -- data/raw/HI-Small_Trans.csv --features features.csv
python -m detektive_ml.pattern_report data/raw/HI-Small_Trans.csv data/raw/HI-Small_Patterns.txt features.csv
```

## Ring shape (week 8)

A cycle alone is not enough. Looking at the first rings the live consumer
logged, most of the longer ones were two loops of five businesses paying each
other again and again on a schedule, while the laundering ones were rings of
three moving similar sums in one payment format. So each payment that closes
a ring also gets the shape of the shortest one:

| Feature | Meaning |
| --- | --- |
| `ring_repeats` | times the same set of accounts already closed a ring in the window |
| `ring_one_format` | 1 if every payment in the ring has the same format |
| `ring_amount_ratio` | smallest amount in the ring over the largest, in thousandths |

Amounts are compared in one unit: each payment is converted to rupees at the
replayer's fixed rates as it enters the engine. The rates are illustrative,
which is fine for a ratio inside one ring.

Measured over the whole file, the guess from the logs was half right. For
rings of 3 or more, a ring seen for the first time is laundering 73% of the
time (55 payments) and one that has closed 3 or more times before is never
laundering (14). For rings of two it goes the other way: the more a pair has
traded back and forth, the likelier it is laundering (3% the first time, 35%
after three or more). Neither format nor amount ratio separates much on its
own (one format: 9.9% laundering, mixed: 4.1%). A tree model can use all of
this together; whether it does is week 10's question. (Partly: `ring_repeats`
is XGBoost's fourth feature by gain, while LightGBM leans on `pair_count` and
the cycle counts instead; see [models.md](models.md).)

## Scatter-gather and gather-scatter (week 8)

```text
scatter-gather                       gather-scatter
         +--> m1 --+                 w1 --+          +--> p1
  s -----+--> m2 --+----> t          w2 --+--> c ----+--> p2
         +--> m3 --+                 w3 --+          +--> p3
```

In a **scatter-gather** one account pays several others that each pay the
same final account: the money leaves in pieces and arrives in pieces, and no
single payment or middle account looks unusual. What gives it away is the
number of accounts between the same source and target. That is a
**neighbour-set intersection**: the accounts `s` paid, intersected with the
accounts that paid `t`.

When a payment arrives it can be either half of a path through the middle:
for `m -> t` every account that paid `m` is a possible source, and for
`s -> m` every account `m` paid is a possible target. The feature
`scatter_gather` is the widest one the payment is part of. Each intersection
walks the smaller of the two sets and looks the other up in the
per-counterparty map kept since week 6, so it costs the smaller degree. A
budget (100,000 accounts per payment) caps the work; on HI-Small no search
reached it. Time order is not required: in 6 of HI-Small's 44 attempts the
money reaches `t` from a middle account before `s` has paid that account.

A **gather-scatter** collects from many accounts and pays out to many. The
features `src_gather_scatter` and `dst_gather_scatter` are the smaller of
the account's fan-in and fan-out: high only when both are.

Results on HI-Small (4-day window):

- **Scatter-gather: the last payment of 43 of the 44 attempts sees their full
  width; all 30 attempts with 3 or more accounts in the middle show 3 or
  more.** Only 503 of 5 million payments are part of a scatter-gather 3 wide,
  and 49.7% of them are laundering; at 5 wide, 78.8% (231 payments), against
  0.10% overall. Width 2 is common in normal traffic (63,000 payments, 0.7%).
- **Gather-scatter is weak.** The centre's payments out show the attempt's
  full gather-scatter in 33 of 51 attempts; most of the rest take longer than
  the window (only 12 of the 51 finish within 4 days, the longest takes 202
  hours). And collecting from many and paying many is what ordinary busy
  accounts do: payments from accounts with a gather-scatter of 5 or more are
  laundering 0.20% of the time, barely above the base rate. It stays as a
  feature, but it will not carry a model.

## Parallel batches (week 9)

Each payment's features depend on every payment before it, so the stream
cannot simply be split across threads. But the cycle search only reads the
graph, and on HI-Small it is about a third of the time per payment. So
`Engine::add_batch` takes a batch of payments and works in three passes:

1. **One thread, in order:** add each payment, moving the window as it goes,
   and read the cheap features (degree, fan, scatter-gather) at that moment.
   Payments that leave the window are counted out at once but stay in the
   adjacency lists for now.
2. **Many threads (rayon):** search for the cycles each payment closes,
   against the window *as it was for that payment*: every edge carries its
   insertion order, so a search ignores payments added after its own and
   payments older than its own cutoff.
3. **One thread, in order:** fold the cycles found into the per-account
   counts and finish each payment's features. Then tidy the lists.

The result is **identical** to adding the payments one by one: the same
features, and the same cycles down to the example payments chosen. A test
compares the two on 12 random streams with batches of random size on 4
threads; on all 5,078,345 payments of HI-Small the feature files written
one by one, in batches on 1 thread and in batches on 2 threads are byte for
byte the same, and CI repeats that check on a sample. Getting there turned up
one real bug: when two scatter-gathers tied for widest, which one was
reported depended on the order a hash map happened to list accounts in. Ties
now go to the smallest account ids.

Each thread keeps its own search scratch space, and results land in a vector
each thread writes its own part of; nothing in the hot loop is shared
between threads (no locks, no shared counters). A counter every thread
bumped would keep its cache line moving between cores (true sharing, or
false sharing if unrelated counters happened to sit on the same 64-byte
line), which is the usual way parallel code ends up slower than serial.

**How much faster.** It depends on how much of the work is the cycle search
(Amdahl's law: the serial passes set the limit).

| Case | One by one | Batches of 4,096 | Speed-up |
| --- | --- | --- | --- |
| HI-Small, whole file, 2 threads | 21.95 s | 19.76 s | 1.11× |
| HI-Small, whole file, 1 thread | 21.95 s | 25.29 s | 0.87× |
| Synthetic stream with heavy hubs, 2 threads | 2.67 s | 1.63 s | 1.64× |

On HI-Small the search is a minority of the time, and batching itself costs
about 15% (the extra pass, longer lists until tidying), so two cores barely
win and more cores cannot win much: even if the cycle search took no time at
all, the batch run would still need about 90% of the one-by-one time (75%
without batching's own overhead). On the
synthetic stream, where hubs make the search most of the work, two threads
give 1.6×. The serial passes (window upkeep, degree and scatter-gather) are
the next thing to speed up. The consumer stays one by one, since there the
time to each answer matters more than throughput; batches are for computing
training features (week 10) and for replays.

**On a laptop.** The same whole-file run on an Intel Core i5-12500H (12
cores: 4 performance cores with two threads each and 8 efficiency cores; 16
threads under WSL2), one run each:

| Mode | Time | Against one by one |
| --- | --- | --- |
| One by one | 43.18 s | 1.00× |
| Batches of 4,096, 1 thread | 47.48 s | 0.91× |
| Batches of 4,096, 2 threads | 33.17 s | 1.30× |
| Batches of 4,096, 4 threads | 34.03 s | 1.27× |
| Batches of 4,096, 8 threads | 34.49 s | 1.25× |
| Batches of 32,768, 4 threads | 40.17 s | 1.07× |

From the 1- and 2-thread runs, the cycle search is about 28.6 s of work and
the serial passes about 18.9 s, so the search is a bigger share here than on
the cloud machine and 2 threads win more (1.30×). Past 2 threads nothing
improves, though Amdahl alone would allow about 26 s on 4. It is not a limit
on cores (WSL sees all 16), and not one slow search holding up each batch
(much bigger batches got slower, not faster). The likely causes are that the
search spends its time waiting on memory (hopping between accounts' lists
scattered across the heap), which extra cores do not fix, and the efficiency
cores being slower than the performance cores; bigger batches also leave more
evicted payments in the lists until tidying, so every search scans more. Use
2 to 4 threads and batches of a few thousand. Making the search touch less
memory, and shrinking the serial passes, are the next steps for speed.

**How it was measured.** Whole-file numbers: release build, the same 2-core
cloud VM, nothing else running, three runs each, median reported (runs
varied by up to 10% on this shared machine). Synthetic numbers: Criterion
(`cargo bench -p detektive-graph`), which warms up, takes repeated samples
and reports a confidence interval. Numbers from different machines are not
comparable; run both on yours:

```bash
cargo run --release -p detektive-graph -- data/raw/HI-Small_Trans.csv --batch 4096 --threads 4
cargo bench -p detektive-graph
```

## Rings in any time order (week 12)

The cycle search above follows money: each payment of a ring must come after
the one before it, so the money could actually have gone round. Five of the
54 CYCLE attempts in HI-Small's patterns file are not like that. Their
payments were made in another order, so that search never finds them.

`loops.rs` drops the time order. When a payment from A to B arrives, it looks
for the shortest route of payments already in the window from B back to A, in
any order. It reports two new features:

- `shortest_loop`: payments in that ring, the new one included (0 if none);
- `loop_paths`: how many distinct rings of that length there are. Two rings
  are distinct if their accounts differ; repeated payments between the same
  two accounts count once.

The search is breadth-first from both ends at once: forward over payments B
made, and backward over payments A received. Each step grows whichever side
has fewer accounts at its edge. Counting the routes is exact because of a
simple fact. The first time the two sides touch, every account where they
touch sits at the same distance from each end, so multiplying the route counts
there and adding them up counts each shortest ring once. Like the cycle
search, it stops after a budget of payments read (`--loop-budget`, 100,000 by
default; 0 effectively turns it off). It sees the window as of the payment's
own arrival, so batches can run it on several threads and still get what
one-by-one adding would.

**What it finds on HI-Small** (`python -m detektive_ml.pattern_report`):

| | In time order (`cycles`) | In any order (`shortest_loop`) |
| --- | --- | --- |
| CYCLE attempts caught as they close | 49 of 54 | **54 of 54** |
| Payments closing a ring | 3,357 | 3,701 |
| … of 3 or more payments | 91, 61.5% of them laundering | 435, 15.4% of them laundering |
| Rings of 3+ found only out of time order | | 344, 3.2% of them laundering |
| Searches stopped by the budget | 0 | 0 |

It finds every listed ring, the five out-of-order ones included. But nearly
all of the 344 extra rings it turns up are ordinary: 11 of their payments are
laundering. That is still 31 times the base rate of 0.1%, but far below the
61.5% of rings whose payments run in time order. On HI-Small, then, the time
order is what makes a ring suspicious. A ring the money could actually have
travelled means far more than accounts that merely pay each other in a loop.

**What it does to the model.** LightGBM was retrained with the two new
features, under the same protocol as everything in `models.md`:

| | F1 | PR-AUC | F1 incl. tail |
| --- | --- | --- | --- |
| With the payment method, before | 42.79 ± 0.73 | 39.90 ± 0.53 | 58.61 ± 0.59 |
| With the payment method, with loops | 43.04 ± 0.53 | 40.09 ± 0.36 | 58.79 ± 0.46 |
| Without the payment method, before | 31.59 ± 0.62 | 28.66 ± 0.12 | 49.98 ± 0.50 |
| Without the payment method, with loops | 31.27 ± 0.59 | 28.77 ± 0.50 | 49.90 ± 0.49 |

The differences are inside the spread between seeds: the model gains nothing
measurable. By total gain, `shortest_loop` ranks 28th of 32 features (23rd of
31 without the method). The model already had what it needed from
`dst_cycles` and the other ring features. The rings that matter for laundering
are the ones in time order, and those were already found.

**What it costs.** The engine runs at 137,000 payments a second over HI-Small
(batches of 4,096 on the cloud VM's 2 cores), against 189,000 without it: 27%
slower. The window still fits in memory as before; the search keeps only two
small maps per thread.

So the search earns its place for coverage, not for the score. Every listed
ring is now found, and an analyst looking at an alert can see a ring even
when its payments ran out of order. The exported model keeps the features,
since they cost nothing to score. If throughput ever matters more than
coverage, `--loop-budget 0` turns the search off.

**How it is checked.**

- `tests/cycles_reference.rs` recounts both features on every payment of 60
  random streams with a plain one-ended search over every payment in the
  window. Those streams hold 9,459 rings that exist only out of time order.
- `nx_check` compares them with NetworkX's `all_shortest_paths` on the dense
  sample. All 3,000 payments match on 16 features, with 1,444 out-of-order
  rings among them.
- `check_features.sh` confirms that batches on several threads give the same
  output, byte for byte.
- Unit tests in `loops.rs` cover a ring in the wrong order, routes through
  repeated payments, the length limit, a back-and-forth pair, the budget, and
  reading the window as of an earlier payment.

## How it is tested

- **Against a brute-force reference** (`crates/graph/tests/reference.rs`):
  random streams over three partitions with uneven speeds, late payments,
  parallel edges, payments to oneself, hubs and a partition that goes quiet.
  After every payment the graph must match a plain list of every payment
  ever inserted, filtered by the window: degrees, fan-in, fan-out, pair
  counts, the edges themselves, live payments, accounts and counterparty
  pairs. 30 random streams; the test checks that eviction and refusal both
  actually happen in them.
- **Cycles against brute force** (`crates/graph/tests/cycles_reference.rs`):
  for every payment of 60 random streams (small, dense, with parallel
  payments, payments to oneself and late payments), list every chain of
  individual payments from the receiver back to the sender in time order,
  with no shortcuts, and group them by accounts. The engine must find exactly
  the same cycles, the same shortest length, the same oldest-payment time
  for each, a valid shortest example made of real payments in the window,
  and the same per-account counts as cycles expire. Over 32,000 cycles,
  including ones of 6 payments; with the length limit raised to 12 too. The
  same streams check scatter-gather (every pair of accounts the payment
  could connect, middles counted by scanning every payment in the window;
  widths of 3 and more must occur) and ring repeats, format and amount
  ratio against every ring recorded so far.
- **Against an independent recount in Python**
  (`ml/src/detektive_ml/graph_check.py`): numpy recounts every feature for
  every payment from the raw CSV, with none of the engine's bookkeeping, and
  compares. `scripts/check_features.sh` runs it on a synthetic sample with a
  24-hour and a 1-hour window, in CI. On four hours of real HI-Small
  (77,781 payments, including an account paying 356 others in an hour) all
  nine features match exactly.
- **Against NetworkX** (`ml/src/detektive_ml/nx_check.py`): for every
  payment, in time order, the window's payments sit in a NetworkX
  MultiDiGraph and NetworkX answers: degrees and distinct counterparties,
  repeats between the pair, every simple path from the receiver back to the
  sender (kept if its payments can run in time order), and neighbour-set
  intersections for scatter-gather. None of the engine's shortcuts are used.
  All 14 structural features match exactly on a dense synthetic sample in
  CI (3,000 payments, 1,006 closing a cycle of up to 8, 406 in a
  scatter-gather 3 or more wide) and on every payment between the 1,283
  accounts of HI-Small's cycle, scatter-gather and gather-scatter attempts
  with the real settings (5,418 payments, 4-day window, cycles up to 12; 286
  close a cycle, 300 are in a scatter-gather 3 or more wide).
- **Batches against one by one** (`crates/graph/tests/batch.rs`), see above.
- **End to end on the mock cluster**: 3,000 payments over 50 hours through
  three partitions. Nothing arrives behind its own partition, nothing is
  refused, and every payment is either in the window or was evicted from it.
  The smoke test checks the same on real Redpanda.

## The dashboard

A new row, "The graph window": payments and accounts in the window, its
memory, the in-order check per partition (should be 0), payments refused as
too late (should be 0), how far the watermark trails the newest event, and
payments in against payments evicted per second. Below it, receiver fan-in
and sender fan-out at p50, p99 and p99.9, then payments closing a cycle per
minute (rings of two apart from longer ones), cycles in the window, cycles
closed, and cycle searches cut short (should be 0), and payments in a
scatter-gather 3 or more wide. The consumer logs every payment that closes a
cycle, with the ring's accounts, and every payment in a scatter-gather 5 or
more wide, with its source and target. The logs are plain text unless the
consumer is writing to a terminal, so `docker compose logs consumer | grep`
works.

## Known gaps

- **Rings out of time order are found, but only the shortest.** Since week
  12, `shortest_loop` and `loop_paths` find all 54 of HI-Small's laundering
  cycles, the 5 out of time order included. They report the shortest ring
  and how many there are, not every ring, and they carry no ring shape
  (repeats, formats, amounts) the way `cycles` does.
- **A ring is flagged when it closes, not before.** Its earlier payments were
  already scored by then. `src_cycles` and `dst_cycles` flag the accounts'
  later payments; raising an alert on the earlier ones after the fact is a
  job for the alert layer, and still open.

- **Online features see a slightly different window from offline ones.**
  Offline (the `detektive-graph` tool, and training in week 10) the stream is
  one sorted sequence and a payment at time t sees exactly the payments in
  [t − window, t] up to itself. Online, partitions interleave, so a payment
  can also see a few payments from another partition that are a little newer
  than itself (about 0.2 s of real time at p99, measured in week 4). The
  difference is small but is a training-serving skew; week 11 measures it.
- **The window is lost on restart.** The graph lives in memory. A restarted
  consumer resumes from its committed offsets with an empty window, so
  features are low for one window length. The fix is to rewind each
  partition to the offset one window back on startup and rebuild silently;
  planned with the scorer.
- **Account ids are dense small integers** because the replayer assigns them.
  Data from elsewhere needs the same interning in its adapter (week 23).
- **Amounts use fixed, illustrative exchange rates.** Good enough for a ratio
  inside one ring; not for absolute amounts, which a real deployment would
  convert at the day's rate.
- **Gather-scatter outlasts the window** in 39 of HI-Small's 51 attempts. A
  longer window for this one feature would need a second, cheaper store of
  per-account counts; not worth it while the feature is this weak.

## Theory behind it

- **Parallelism and its limits**: data parallelism with rayon (work
  stealing, `par_iter`, `map_init` for per-thread state); Amdahl's law and
  why the serial part sets the ceiling; making a parallel version produce
  exactly the serial answer (snapshots by insertion order, deterministic tie
  breaks).
- **Concurrency costs**: cache lines, true and false sharing, why per-thread
  state beats shared counters and locks in a hot loop.
- **Benchmarking method**: warm-up, repeated runs, medians and confidence
  intervals, noise on shared machines, micro-benchmarks (Criterion) against
  whole-workload timings, comparing only like with like.

- **Graph representations**: adjacency matrix, adjacency list, CSR; which
  operations each makes cheap; why a constantly changing sparse graph uses
  lists.
- **Sliding windows**: tumbling vs sliding vs session windows; evicting by an
  expiry index instead of scanning; why memory is bounded by window size.
- **Watermarks**: event time vs processing time; per-partition watermarks and
  idleness, as in Flink's `WatermarkStrategy.withIdleness` and Kafka Streams'
  stream time.
- **Streaming aggregation**: keeping counts incrementally (add on insert,
  subtract on evict) instead of recomputing; which aggregates allow this
  (counts, sums) and which do not (max, distinct counts without per-key state).
- **Cycle enumeration**: Johnson's algorithm (1975) for all simple cycles of
  a directed graph, and why it is not used directly here: the engine only
  needs cycles through one new payment, bounded in length and time. Temporal
  cycles and time-window pruning (Kumar and Calders' 2SCENT, 2018; Blanuša
  et al.'s work on temporal and hop-constrained cycles); why bounded
  enumeration still needs a budget.
- **Subgraph pattern matching**: finding small fixed shapes (a scatter-gather
  is a "diamond" with many middles) in a large graph; why matching from the
  new edge outwards, instead of over the whole graph, keeps it incremental;
  neighbour-set intersection, and why walking the smaller set and probing
  the larger keeps its cost at the smaller degree.
- **Degree distributions**: heavy tails, power laws and how to fit one
  (Clauset, Shalizi and Newman 2009, "Power-law distributions in empirical
  data"); why hubs dominate the cost of naive graph algorithms.
