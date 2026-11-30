# A graph network (weeks 13 to 16)

Weeks 10 to 12 scored payments with boosted trees on features written by
hand: degrees, fans, cycles, scatter-gathers. Week 13 asks whether a network
that learns from each payment's neighbourhood directly can do better, under
the same rules:

- 60/20/20 split by time, threshold chosen on validation;
- seeds 0, 1 and 2, scored with and without the sparse tail;
- no peeking at the future. A payment is scored from payments that came
  before it in the stream, inside the 4-day window, just as the live engine
  sees them.

That last rule is what separates this from published results on HI-Small.
Egressy et al. (2024) report 63–68 F1 with features or networks computed over
the whole test graph, later payments included.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e "ml[gnn]"
cd ml
python -m detektive_ml.gnn.train ../data/processed/hi_small.parquet --scores
python -m detektive_ml.gnn.train ../data/processed/hi_small.parquet --drop payment_format --scores
# week 14: the network with port numbers, in/out weights and edge updates
python -m detektive_ml.gnn.train ../data/processed/hi_small.parquet --ports --directional --edge-update --scores
```

## What the network sees

For a payment from U to V (`gnn/sampler.py`):

- **hop 1:** the last 8 payments into U, out of U, into V and out of V;
- **hop 2:** for each of those payments' far account W, the last 4 payments
  into W and out of W.

All of them came before the payment being scored, in stream order, and no
more than 4 days before it. Each neighbour carries two kinds of mark:

- how long before the scored payment it was made;
- whether its far account is U or V. These are the "ego IDs" of Egressy et
  al. They let the network see V having paid U before (a payment back and
  forth), and V → W → U (a ring of three).

Every payment, scored or neighbour, is described only by its own features:
amount, currency, method, hour, weekday, and whether it crosses currencies or
banks or goes to the sender's own account. Account ids are never inputs. The
network has to learn from who paid whom, when and how, not from which
account it is.

The network (`gnn/model.py`, 110,846 parameters) does three things:

- **It encodes every payment** with a small MLP.
- **It summarises each hop-1 account W** from W's own recent payments, using
  the mean, the max and the count.
- **It scores the payment.** For each of the four lists around U and V, it
  combines the neighbour payments, each with its account's summary. A final
  MLP then scores the payment from the four results and its own encoding.

It is GraphSAGE-style message passing over a temporal neighbourhood, two hops
deep.

**Training.** One CPU epoch over all 3 million training payments would take
hours. So each epoch sees all 2,297 laundering payments of the training
period, plus a fresh random sample of 20 times as many normal ones. Early
stopping watches PR-AUC on part of validation: all its laundering payments
plus 50,000 normal ones. The threshold and every score below use all of
validation and test.

On the cloud VM's 2 cores, an epoch takes about 47 seconds. Scoring validation
and test, 2 million payments, takes about 11 minutes. One seed, start to
finish, is about 16–19 minutes.

## Results

HI-Small test set, mean ± std over seeds 0, 1 and 2, in percent:

| Model | F1 | PR-AUC | F1 incl. tail | PR-AUC incl. tail |
| --- | --- | --- | --- | --- |
| LightGBM, row + graph features (week 10) | 42.79 ± 0.73 | 39.90 ± 0.53 | 58.61 ± 0.59 | 59.39 ± 0.50 |
| **Graph network** | **53.37 ± 0.35** | **46.26 ± 1.33** | **67.32 ± 0.49** | **62.17 ± 1.09** |
| LightGBM, payment method left out (week 12) | 31.59 ± 0.62 | 28.66 ± 0.12 | 49.98 ± 0.50 | 49.93 ± 0.20 |
| Graph network, payment method left out | 34.47 ± 1.49 | 27.15 ± 1.20 | 50.26 ± 1.40 | 45.79 ± 0.94 |

**With the payment method, the network wins clearly.** It scores 10.6 F1
points above the trees and 6.4 points of PR-AUC. Including the tail (the
number published work reports), it reaches 67.3. That is level with the 63–68
of Egressy et al., while seeing only the past.

**Validation and test agree far better.** The tree model's F1 fell from about
56 on validation to 43 on test. The network goes from 55–61 to 53. At the
seed-0 threshold, precision and recall barely move between the two periods:

| Period | Precision | Recall |
| --- | --- | --- |
| Validation | 69% | 46% |
| Test | 63% | 46% |

**It catches more of every listed pattern.** These are test recalls at the
seed-0 threshold, against the tree model's from week 11:

| Laundering that is... | Trees | Graph network |
| --- | --- | --- |
| not part of any listed pattern | 0.7% | 0.7% |
| GATHER-SCATTER | 65% | 86% |
| SCATTER-GATHER | 65% | 82% |
| STACK | 33% | 65% |
| FAN-OUT | 69% | 91% |
| FAN-IN | 34% | 69% |
| CYCLE | 49% | 62% |
| BIPARTITE | 37% | 60% |
| RANDOM | 42% | 84% |

The 40% of test laundering that belongs to no listed pattern is still out of
reach for both models. That cap is a property of the data, not of the model.

**At a review budget** (seed 0, test period without the tail):

| Alerts a day | Network precision | Network recall | Trees precision | Trees recall |
| --- | --- | --- | --- | --- |
| 25 | 87% | 5.7% | 96% | 6.3% |
| 100 | 84% | 22.0% | 78% | 20.5% |
| 250 | 63% | 41.0% | 55% | 35.8% |
| 1,000 | 22% | 57.3% | 20% | 53.2% |

The trees are slightly better at the very top of the queue, the first 25 a
day. From 100 a day on, the network is better.

**Without the payment method, the network gains little.** F1 rises from 31.6
to 34.5, but PR-AUC falls from 28.7 to 27.2, and including the tail it is
lower again (45.8 against 49.9). At 100 alerts a day it reaches 65% precision
and 17.1% recall, against 62% and 16.3% for the trees. So most of the
network's lead comes from what it does with the payment method. It sees the
method of every neighbouring payment, not just the scored one, so it can
learn patterns like "a first ACH payment from an account that has just
received several ACH payments". On HI-Small, ACH is where the laundering is
(week 12). How much of the lead would carry over to a bank's own data is
open. The run without the payment method is the cautious estimate, and there
the two models are roughly even.

## What this means for the project

- **The network is the better model on HI-Small** by every measure that
  includes the payment method, and its scores hold up from validation to
  test.
- **Its lead depends on IBM's ACH quirk.** Without the method it is only on
  par with the trees, so the honest summary is: better here, not proven
  better in general.
- **It needs things the stream does not have yet.** It reads raw neighbour
  payments, so the stream would have to keep the last few payments per
  account with their features, which the graph engine already almost has. It
  also needs a forward pass costing about 0.3 ms per payment on 2 CPU cores
  in batches of 4,096 (11 minutes for 2 million), against 14 µs for the
  trees. Week 16 measures that cost one payment at a time.

## Checks

- **The sampler matches a brute-force recount.** `tests/test_gnn_sampler.py`
  compares it with a recount, payment by payment, of the last k payments
  before the target, for both hops. It also checks the ego flags, and that
  nothing at or after the target is read.
- **Later payments cannot move a score.** `tests/test_gnn_model.py` rewires
  every payment after a scored one and checks that its score does not move,
  while a later payment's score does.
- **Account ids and labels are never inputs.** Numbers are standardised with
  training-period statistics, and category codes are learned on training
  payments only.

## Week 14: the rest of the Multi-GNN ideas

Egressy et al. (2024) adapt plain message passing to directed multigraphs
like this one with three changes: ego IDs, port numbers and reverse message
passing. Their best models also update the payments (edges) between layers.
Week 13 used the ego IDs. Week 14 adds the rest, plus a third hop, each as a
switch in `gnn/model.py` (`Options`) that can be turned on alone. All of them
keep the week 13 rule: nothing after the scored payment is read.

- **Port numbers.** In each list of neighbours, the first account to appear
  gets port 0, the next new one port 1, and so on. A repeat payment to an
  account already in the list gets that account's port (`sampler.ports`).
  Pooling with mean and max cannot tell eight payments to eight accounts from
  eight payments to one account. With ports it can. Account ids are only
  compared, never used as inputs, as with the ego IDs.
- **Separate weights for payments in and out.** The paper's "reverse message
  passing" lets a network read payments out of an account as well as into it.
  The week 13 network already did that, but it described both directions with
  one function, and at hop 2 it pooled them together. Now each direction has
  its own weights, and hop 2 is pooled per direction.
- **Edge updates.** Before the hop-1 payments are pooled, each one is updated
  with a summary of its near account, U or V, built from all of that
  account's hop-1 payments. So a payment is read in the light of everything
  else its account did, not on its own.
- **A third hop.** Each hop-2 account is summarised from its last 2 payments
  in and out, as each hop-1 account is from hop 2. This also marks rings of
  four.

With every switch off, the code builds the week 13 network, parameter for
parameter. A one-epoch run reproduces week 13's first epoch exactly: loss
0.2223 and watched-validation PR-AUC 43.88.

### Choosing on validation only

Trying several designs and keeping the one with the best test score would leak
the test set into the choice. So the choice was made on validation alone:

- the run without the payment method, since that is the one most likely to
  carry over to a bank's own data;
- seeds 0 and 1;
- the same watched part of validation that early stopping uses;
- training only (`--validation-only` never reads test).

The rule, fixed before the runs: keep the design with the highest mean.

| Design | Watched validation PR-AUC | Seeds 0, 1 |
| --- | --- | --- |
| Week 13 network | 67.85 | 67.28, 68.41 |
| + port numbers | 69.55 | 70.08, 69.02 |
| + separate in/out weights | 68.53 | 68.45, 68.60 |
| + edge updates | 69.80 | 69.57, 70.03 |
| **All three** | **69.97** | 70.03, 69.91 |
| All three + a third hop | 69.37 | seed 0 only |

**Each idea helps on its own, but together they add little.** Each one is
worth 0.7 to 2 points over week 13. All three together beat the best single
one by only 0.2, though with the smallest spread between seeds. All three
are kept, by the rule.

**The third hop was dropped.** An epoch took 4 to 4½ minutes instead of 46
seconds, and seed 0 came out below the two-hop network with the same seed
(69.37 against 70.03). The second seed was stopped, since it would have taken
over an hour and could not have made the hop worth five times the cost.

The kept network has 149,486 parameters, against 110,846. A seed takes about
10% longer than in week 13 (18–21 minutes).

### Results

HI-Small test set, mean ± std over seeds 0, 1 and 2, in percent:

| Model | F1 | PR-AUC | F1 incl. tail | PR-AUC incl. tail |
| --- | --- | --- | --- | --- |
| LightGBM, row + graph features (week 10) | 42.79 ± 0.73 | 39.90 ± 0.53 | 58.61 ± 0.59 | 59.39 ± 0.50 |
| Graph network, week 13 | 53.37 ± 0.35 | 46.26 ± 1.33 | 67.32 ± 0.49 | 62.17 ± 1.09 |
| **Graph network, week 14** | **55.08 ± 2.02** | **48.41 ± 2.40** | **68.69 ± 2.49** | **64.02 ± 2.06** |
| LightGBM, payment method left out (week 12) | 31.59 ± 0.62 | 28.66 ± 0.12 | 49.98 ± 0.50 | 49.93 ± 0.20 |
| Graph network, week 13, payment method left out | 34.47 ± 1.49 | 27.15 ± 1.20 | 50.26 ± 1.40 | 45.79 ± 0.94 |
| **Graph network, week 14, payment method left out** | **39.46 ± 1.08** | **33.35 ± 0.81** | **56.96 ± 1.24** | **52.22 ± 0.81** |

**Without the payment method, the gain is large.** F1 rises by 5.0 points
and PR-AUC by 6.2. In week 13 the network was only level with the trees in
this setting. Now it is ahead of them by 7.9 points of F1 and 4.7 of PR-AUC,
and by 7.0 and 2.3 including the tail. That is the more important result of
the week: the network's lead no longer rests mainly on IBM's ACH quirk. Ports
and edge updates give it more of the structure that the payment method used
to stand in for.

**With the payment method, the gain is small.** F1 rises by 1.7 and PR-AUC by
2.2. That is about one standard deviation, and the seeds now spread more (F1
52.6, 55.2 and 57.5). It is probably real, since every summary number moved
the same way, but it is not established by three seeds.

**At a review budget** (seed 0, test period without the tail; seed 0 is the
weakest of the three with the payment method):

| Alerts a day | Week 14 precision | Week 14 recall | Week 13 precision | Week 13 recall |
| --- | --- | --- | --- | --- |
| 25 | 87% | 5.7% | 87% | 5.7% |
| 100 | 83% | 21.7% | 84% | 22.0% |
| 250 | 62% | 40.9% | 63% | 41.0% |
| 1,000 | 22% | 58.3% | 22% | 57.3% |
| 100, payment method left out | 69% | 18.2% | 65% | 17.1% |

With the payment method, the queue is no different from week 13's. Without
it, 100 alerts a day are 69% laundering, against 65% for week 13's network
and 62% for the trees.

**Recall by pattern** at the seed-0 threshold, with the payment method, holds
or moves up for every listed pattern. Bipartite goes from 60% to 75%, gather-scatter
from 86% to 90%, fan-in from 69% to 72% and rings from 62% to 65%. Laundering
that belongs to no listed pattern, 40% of the test set, is still caught less
than 1% of the time. Without the payment method, recall ranges from 38% for
stacks to 69% for fan-outs.

**The gap between validation and test is about as small as in week 13.** With the payment method,
validation F1 is 57–62 and test F1 53–58. Without it, validation F1 is 45–48
and test F1 38–41.

### What this means

- The network is now the better model in both settings, not only where the
  payment method can give laundering away. Without the method it is about 8
  F1 points ahead of the trees, and that is the estimate most likely to carry
  over to real data.
- The design was chosen on validation, without the payment method, and it
  helped with the method too, if only a little. The test set played no part
  in the choice.
- A deeper neighbourhood is not where the gains are. A third hop cost five
  times as much and did not help, so the live network can stay at two hops.

## Week 15: the network and the trees together

The trees read 21 hand-written graph features: rings, fans and
scatter-gathers, counted over four days. The network reads the payments
around each one directly, but only two hops out and 8 payments deep. Week 15
tries the two obvious ways of putting them together.

1. **Give the network the graph features** (`--graph`): either for the
   scored payment only, or for every payment it reads.
2. **Blend the two models' scores** (`models/blend.py`):
   `w · logit(network) + (1 − w) · logit(trees)`. The weight `w` is chosen on
   validation, from 0 to 1 in steps of 0.05, as the one with the highest
   validation PR-AUC. The threshold is chosen on validation as always, and
   seed n of the network goes with seed n of the trees.

```bash
cd ml
# every seed's scores, from the trees and from the network
python -m detektive_ml.models.graph_boost ../data/processed/hi_small.parquet ../graph.csv \
    --models lgbm --features both --scores-every-seed
python -m detektive_ml.gnn.train ../data/processed/hi_small.parquet \
    --ports --directional --edge-update --scores-every-seed
python -m detektive_ml.models.blend ../data/processed/hi_small.parquet \
    --network results/scores__gnn_ports+dir+edge_k8-4__hi_small__seed{seed}.csv \
    --trees results/scores__lgbm_both__hi_small__seed{seed}.csv
```

### Graph features in the network

They were chosen as in week 14: on the watched part of validation, without
the payment method, with seeds 0 and 1, keeping the highest mean.

| Design | Watched validation PR-AUC | Seeds 0, 1 |
| --- | --- | --- |
| Week 14 network | 69.97 | 70.03, 69.91 |
| + the scored payment's graph features | 72.51 | 71.99, 73.03 |
| + every payment's graph features | **72.89** | 71.63, 74.15 |

Every payment's features won and went to the full protocol. **On test they
did not help.**

| Network (HI-Small test, 3 seeds) | F1 | PR-AUC | F1 incl. tail | PR-AUC incl. tail |
| --- | --- | --- | --- | --- |
| Week 14 network | **55.08 ± 2.02** | **48.41 ± 2.40** | **68.69 ± 2.49** | **64.02 ± 2.06** |
| + every payment's graph features | 50.60 ± 1.08 | 44.52 ± 1.20 | 64.62 ± 0.97 | 61.05 ± 0.59 |
| Week 14 network, payment method left out | 39.46 ± 1.08 | 33.35 ± 0.81 | 56.96 ± 1.24 | 52.22 ± 0.81 |
| + every payment's graph features | 41.34 ± 3.24 | 33.96 ± 3.22 | 58.25 ± 3.99 | 52.61 ± 3.61 |

Without the payment method, the setting they were chosen in, the features do
help on average: F1 rises by 1.9 and PR-AUC by 0.6, and on the whole of
validation PR-AUC rises from 38.5 to 40.7. But the seeds spread from 36.9 to
44.6 F1, three times as wide as before, so the gain is not established. With
the payment method they hurt: F1 falls by 4.5 points, and validation PR-AUC
from 52.2 to 48.8.

In week 14 the design chosen without the payment method was also the best
with it. Here it is not, so from now on a design is checked in both settings
before it is kept.

### Blending the scores

| HI-Small test, 3 seeds | F1 | PR-AUC | F1 incl. tail | PR-AUC incl. tail |
| --- | --- | --- | --- | --- |
| LightGBM, row + graph features (21) | 43.04 ± 0.53 | 40.09 ± 0.36 | 58.79 ± 0.46 | 59.58 ± 0.31 |
| Week 14 network | 55.08 ± 2.02 | 48.41 ± 2.40 | 68.69 ± 2.49 | 64.02 ± 2.06 |
| **Blend: week 14 network + trees** | **58.94 ± 0.44** | **53.38 ± 0.68** | **72.24 ± 0.48** | **69.43 ± 0.45** |
| Blend: network with graph features + trees | 56.41 ± 0.84 | 51.40 ± 0.68 | 70.31 ± 0.43 | 68.09 ± 0.39 |
| LightGBM, payment method left out | 31.27 ± 0.59 | 28.77 ± 0.50 | 49.90 ± 0.49 | 50.06 ± 0.51 |
| Week 14 network, payment method left out | 39.46 ± 1.08 | 33.35 ± 0.81 | 56.96 ± 1.24 | 52.22 ± 0.81 |
| **Blend: week 14 network + trees, method left out** | **39.75 ± 0.35** | **38.18 ± 0.20** | **58.96 ± 0.26** | **58.64 ± 0.11** |
| Blend: network with graph features + trees, method left out | 43.21 ± 2.04 | 38.51 ± 1.62 | 61.79 ± 2.31 | 59.31 ± 1.04 |

**The blend is the best model so far, and the steadiest.** With the payment
method, it adds 3.9 F1 and 5.0 PR-AUC to the network alone, and its spread
over seeds falls from about ±2 to under ±0.7. Validation gave the network
half the weight in every seed. Including the tail, it reaches 72.2 F1, above
the 63–68 that Egressy et al. report with later payments in view.

**Without the payment method, the blend helps PR-AUC, not F1.** PR-AUC rises
from 33.4 to 38.2. The ranking is clearly better, but the threshold
validation chooses is a cautious one (84% precision, 26% recall), so F1
barely moves. The blend with the graph-feature network does a little better
here (43.2 F1, and the higher validation PR-AUC, 47.6 against 46.3), but it
inherits that network's spread.

The two models know different things. The trees count rings and
scatter-gathers over four days. The network sees which payments came just
before, how much, by which method and to whom. Each catches laundering the
other ranks low.

**At a review budget** (seed 0, test period without the tail):

| Alerts a day | Blend | Network alone | Trees alone |
| --- | --- | --- | --- |
| 25 | 100% precision, 6.6% recall | 87%, 5.7% | 97%, 6.4% |
| 100 | **91%, 24.0%** | 83%, 21.7% | 77%, 20.3% |
| 250 | **71%, 46.4%** | 62%, 40.9% | 55%, 36.0% |
| 100, payment method left out | **78%, 20.6%** | 69%, 18.2% | 62%, 16.4% |

At the blend's own threshold, with the method, recall by pattern is
gather-scatter 93%, scatter-gather 90%, fan-out 96%, rings 77%, bipartite
73%, fan-in 72% and stacks 70%. Against the network alone, rings gain the
most (from 65%) and scatter-gathers next (from 82%); bipartite slips by two
points. Laundering that belongs to no listed pattern is still caught 0.2% of
the time.

### What this means

- Combining the two models works, and the cheap way works best: a weighted
  sum of their logits, with the weight chosen on validation.
- Handing the hand-written features to the network does not work as well.
  It makes the network less steady, and worse whenever the payment method is
  there to lean on.
- The live engine should run both models and blend them. The network is in
  the consumer from week 16, in shadow; blending live comes after its cost
  is known.

## Week 16: the network live

Weeks 13 to 15 scored the network in PyTorch, over the whole sorted file,
thousands of payments at a time. A stream gets one payment at a time, and
the scorer has to remember what it needs. Week 16 writes the network out
in Rust (`crates/score/src/network`) and measures what that costs.

### How it works

- **Saving.** Training with `--save DIR` writes `network.safetensors` (every
  weight, as f32) and `network.json`. The JSON holds everything else needed to
  turn a payment into inputs exactly as training did: each numeric input's
  training mean and std, each category's vocabulary, the graph features'
  transform, the options, the neighbour counts, the window and the alert
  threshold. The scorer refuses a file whose format or options it does not
  know.
- **Remembering.** For every account, the scorer keeps its last 8 payments in
  and its last 8 out, as references. For every payment still inside the 4-day
  window, it keeps when it happened, between whom, and its *encoding*: the
  network's first layer applied to the payment's own features. That layer is
  the same wherever a payment is read, and a payment is read by dozens of
  later ones, so it is computed once, when the payment arrives. Payments are
  stored in blocks of 4,096, and a block is dropped once its newest payment
  has left the window.
- **Scoring.** A new payment from U to V reads the last 8 payments in and out
  of U and of V that are inside the window. For each distinct account at the
  far end of those, it reads that account's last 4 each way. Then it runs the
  same layers as PyTorch: messages, pooling, edge updates and the head. Each
  far account is summarised once per payment, even when several of U's or V's
  payments lead to it. Only then is the payment added to the history, so it
  never sees itself or anything after it.
- **No ML runtime.** The network is a handful of small dense layers,
  embeddings and pooling. Written out directly it is under 1,200 lines,
  tests included, and its dot products run in eight lanes that the compiler
  turns into SIMD.

```bash
# save a network (the first seed's), then score HI-Small with it in Rust
cd ml && python -m detektive_ml.gnn.train ../data/processed/hi_small.parquet \
    --ports --directional --edge-update --seeds 0 --scores --save ../models/network
cd .. && cargo run --release -p detektive-score -- data/raw/HI-Small_Trans.csv \
    --network models/network --warm-up 3046861 --batch 0 --network-scores network.csv
```

`--warm-up` puts the training period into the history without scoring it.
`--batch 0` adds payments to the graph one by one, as the consumer does, so
the graph engine's time can be added to the network's.

### Same scores as PyTorch

- **On a small fixture.** `tests/network_parity.rs` runs a small network with
  every option on, graph features included, over the 4,000 payments of the
  scorer's test sample. The scores must match PyTorch's, and the largest
  difference is 5e-8. `scripts/make_network_fixture.py` rebuilds the fixture.
- **On all of HI-Small.** Two networks were run over the whole file: the week
  14 design and the one with graph features. Each scored the 2,031,484
  validation and test payments. Against PyTorch, the largest difference was
  1.2e-6 for each, and no payment changed sides of the threshold apart from
  the one validation payment that sits on it.
- **In the consumer.** The end-to-end test streams the sample through Kafka
  and checks every alert's network score against PyTorch's.

Both sides work in f32. PyTorch adds up its products in a different order,
which accounts for the last digit or so. Reading a different neighbour would
move a score far more.

### What it costs

The week 14 network on HI-Small, payments added one by one, on the 2-core
machine used throughout:

| Per payment | Mean | p50 | p99 | p99.9 |
| --- | --- | --- | --- | --- |
| Network alone | 148 µs | 138 µs | 360 µs | 673 µs |
| Graph engine and network | 160 µs | 145 µs | 421 µs | 1,071 µs |
| Trees alone (week 11) | 14 µs | | 34 µs | |
| Graph engine and trees (week 11) | 21 µs | | 63 µs | |

- **About ten times the trees' cost, and still well under a millisecond.**
  One core scores about 6,700 payments a second with the network, against
  about 70,000 with the trees. HI-Small averages about 3 payments a second,
  and about 7 a second over its busiest four days.
- **Memory: about 720 MB at the peak.** That is the history at its fullest:
  2.28 million payments inside the window, at 64 floats of encoding each,
  plus 515,088 accounts with their last 8 payments each way. The first days
  of HI-Small are its busiest. A bank with ten times the accounts and traffic
  would need several GB. Storing the encodings as 16-bit floats, or the raw
  features instead, would cut that, at some cost in time or precision.
- **The work per payment does not grow with the graph.** It reads at most 4
  lists of 8 payments around the two accounts and 2 lists of 4 around each
  account at their far ends. It grows only with how busy those accounts are.
  That is the tail at p99.9: payments between accounts with full lists, whose
  neighbours have full lists too.

### In the consumer, in shadow

`--network DIR` (or `DETEKTIVE_NETWORK` in compose) makes the consumer score
every payment with the network too. In shadow, the network raises no alerts.
Its score and its own threshold go into every alert the trees raise
(`"network": {"score", "threshold"}`). Its timing, the payments it scored at
or above its threshold, and the history's size go to Prometheus:

- `detektive_network_payments_total` and `detektive_network_over_threshold_total`;
- `detektive_network_seconds`, the time per payment;
- `detektive_network_history_payments` and `detektive_network_history_bytes`.

The Grafana dashboard has a row for them. The smoke test runs the stack with
the fixture network and checks it scored every payment.

Running it in shadow first is deliberate. The network should earn its place
in the alert decision on the stream, next to the trees, before it is given
one. Week 15's blend is how it would get that place.

## Next

- **Blend live:** alert on the week 15 blend in the consumer, behind a flag,
  with the network's share of each alert shown next to the trees' reasons.
- **Explain the network's half of a score.** The trees have TreeSHAP; the
  network has nothing yet. Even "which neighbour payments mattered most"
  would help a reviewer.
- **The laundering in no listed pattern** (40% of the test set) is still
  caught almost never, by any model. What, if anything, sets it apart?
- **Weeks 17–19:** the console mock-up and the storage behind it
  (ClickHouse/Postgres, React console), and drift.
