# A graph network (week 13)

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
  trees. Weeks 14–16 measure that cost one payment at a time.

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

## Next (weeks 14–16)

- **The rest of the Multi-GNN ideas.** That means port numbering (which of an
  account's payments came first), reverse message passing, and edge updates
  between hops, plus a third hop.
- **Use the network and the trees together.** Either give the trees the
  network's score as a feature, or give the network the hand-written graph
  features.
- **The cost of running it live.** A forward pass per payment in the
  consumer, and what it does to latency.
- **More attention to the run without the payment method**, since that is
  the one most likely to carry over to real data.
