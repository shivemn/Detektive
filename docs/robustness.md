# Laundering the models have not seen

The test period measures the models on more of the same. IBM's generator
made the training and the test laundering alike: the same eight shapes,
mostly paid by ACH, through the same kind of account. A score on that test
says the models learned this generator. It does not say what happens when
launderers change their habits, which is the first thing real ones do.

So this plants laundering into HI-Small that differs from the training
laundering in one way at a time, and asks how much of it the models, frozen
as they are, still catch. The data is IBM's synthetic set, and everything
planted in it is synthetic too.

## How it is planted

`detektive_ml.inject` writes a copy of HI-Small with planted payments added
after the original rows, so every original payment keeps its id. The planted
payments fall on 7 to 10 September, after training and before the sparse
tail, where the models have seen no labels. Seven variants, 200
attempts each:

| Variant | What it is |
| --- | --- |
| replayed | a training-period attempt from IBM's patterns file, copied as it was onto other accounts and other days: the control |
| slower | the same attempts with every gap between payments doubled |
| smaller | the same attempts with every amount cut to a tenth |
| cheque | the same attempts paid by cheque instead of ACH |
| chain | a new shape: money passed along 4 to 8 accounts, each keeping 1 to 10%, 1 to 12 hours apart |
| tree | a new shape: one account pays 3, and each of those pays 3 more |
| clique | a new shape: 5 accounts all paying one another, once each way, within two days |

The first four start from the same 46 training attempts (those short enough
to fit the period when slowed), on the same days, so they compare in pairs.
The new shapes take their amount, currency, time of day and payment method
from a training laundering payment.

**On whose accounts.** Planted payments go through ordinary accounts that
were never part of any laundering and are active in the period. They are
chosen so that how busy they are matches the accounts IBM's laundering runs
through, which are busier than most (22 payments over the file at the
median, against 6). A first run on accounts picked without that matching
caught more of everything (31% of replayed payments instead of 21%): quiet
accounts make an attempt stand out, and that would have measured quietness
rather than the shape.

The models and their thresholds are not touched. The file goes through
`detektive-score` like any other: the graph engine in stream order, then the
trees and the graph network, each at its own alert threshold from the model
card.

```bash
cd ml
python -m detektive_ml.inject plant ../data/raw/HI-Small_Trans.csv \
    ../data/raw/HI-Small_Patterns.txt ../data/injected ../models
cd ..
cargo run --release -p detektive-score -- data/injected/HI-Small-planted_Trans.csv \
    --model models --network models/network \
    --scores data/injected/scores.csv --network-scores data/injected/network_scores.csv
cd ml
python -m detektive_ml.inject report ../data/injected ../models
```

## What it catches

"Real" is the yardstick: IBM's own attempts that lie wholly in the same
period, scored in the same run. Payment recall is the share of planted
payments at or above a model's threshold. An attempt counts as caught when
any one of its payments alerts, from either model, because one alert puts the
accounts in front of an analyst. The intervals are 95% bootstrap intervals
over attempts, since the payments in one attempt are not independent.

| Variant | Attempts | Payments | Trees: payments caught | Network: payments caught | Attempts caught |
| --- | ---: | ---: | ---: | ---: | ---: |
| real (IBM's, same period) | 69 | 315 | 60% (50–71) | 71% | 100% |
| replayed | 200 | 476 | 21% (17–25) | 1.7% | 39% (32–46) |
| slower | 200 | 476 | 19% (15–23) | 1.5% | 34% (28–40) |
| smaller | 200 | 476 | 2.7% (1–4) | 0.6% | 8% (4–12) |
| cheque | 200 | 476 | **0%** | 0% | **0%** |
| chain | 200 | 1,028 | 18% (15–21) | 3.8% | 54% (46–61) |
| tree | 200 | 2,400 | 5.2% (4–7) | 3.2% | 39% (32–46) |
| clique | 200 | 4,000 | 61% (58–63) | 35% | 100% |

Planting changed the alerts on 34 of the 5,078,345 original payments, all of
them new alerts on the planted accounts' own ordinary payments, and no
original alert went away.

## What it says

**The models lean on who is paying, not only on what the payments look
like.** The same attempts that IBM's data catches at 60% are caught at 21%
once they run through ordinary accounts. IBM's laundering happens around
other laundering: 837 of the 2,225 laundering payments in this period touch
an account that had already laundered before it, and the graph features see
those neighbours. A planted attempt on clean accounts has none of that. Real launderers often use fresh mule
accounts, so the replayed row is closer to the hard case than the test
period is.

**The graph network is the extreme case.** It catches 71% of IBM's own
laundering in this period and under 2% of the same attempts on other
accounts. It scores a payment from the accounts' recent history, and the
most likely reading is that what it learned is, mostly, that accounts which
laundered before launder again. That
is a real signal in production too (an account caught once stays watched),
but it means the network's lead over the trees on the test period says little
about catching an attempt on accounts with a clean past.

**The payment method decides everything.** Paid by cheque instead of ACH, not
one planted payment alerts, from either model. 87% of HI-Small's laundering
is ACH, against 12% of ordinary payments, and the models took the shortcut.
The ablation in the results table already showed it (F1 falls from 43 to 32
without the payment method); this shows what the shortcut costs: anyone who
changes how they pay walks past both models.

**Amount matters a lot, time hardly at all.** Cut to a tenth, attempts almost
vanish (2.7% of payments). Slowed to half speed, they are caught about as
often as before (19% against 21%), because the 4-day graph window still
holds them.

**New shapes are caught when they make the graph features fire.** A clique
closes rings in every direction, and the ring features catch most of it. A
chain closes no ring, but each hop is a fresh pair passing on almost the
same amount within hours, and half the chains get at least one alert. A
two-level fan-out is the hardest: small amounts, no ring, nothing gathered.

## What to do about it

These are findings about what the models learned, not bugs in the pipeline,
and they set the next work rather than being fixed here:

- **Payment method.** Train without it as a feature, or with it randomly
  swapped on a share of laundering payments, and measure what that costs on
  the test period against what it buys here.
- **Account history in the network.** Train it with the history of
  laundering accounts thinned, or on attempts replayed onto clean accounts as
  above, so it has to learn shapes.
- **Small amounts.** Features relative to each account's usual amounts would
  see a small attempt as unusual for those accounts, which raw amounts do
  not.
- **Use this as a test.** A new model should be scored here as well as on the
  test period, with the variants above as a regression check.

## Limits

- 46 source attempts, each used about four times; the paired variants share
  that sample's quirks.
- Planted accounts carry on with their ordinary payments as before, as mules
  that are also real customers would. Accounts opened only to launder, with
  no other activity, are not tried here.
- The new shapes are three of many. They use the same currencies and the same
  payment methods as training laundering, so they test shape, not style.
