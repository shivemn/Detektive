# Running beside a bank's system

Synthetic data can show the method works. Only a bank's own payments can
show what it catches. The way to find out without risk is a shadow pilot:
Detektive reads a copy of the bank's payments and scores every one, inside
the bank, and changes nothing. Its scores are then set against the alerts
the bank's existing rules raised, and against what the bank's analysts
concluded about them.

This page covers getting the bank's data in, running in shadow mode, and
comparing the result with the existing rules. Sending alerts on to a case
manager once a bank goes further is in [marble.md](marble.md).

## Principles

- **Observe only.** In shadow mode the consumer publishes no alerts. Nothing
  reaches an analyst, nothing goes back to the payment system, and turning
  Detektive off changes nothing for the bank.
- **The data stays where it is.** Everything runs on the bank's own servers
  (the same `docker compose` stack), so payment data never leaves it. For an
  Indian bank that also keeps it in India, as the RBI requires of payment
  data.
- **Pseudonymised before it moves.** Account numbers can be replaced by keyed
  hashes as the export is read. The same account always gets the same name,
  so the graph is unchanged, and without the secret nobody can recover the
  number.
- **Every score is kept, not only alerts.** The comparison has to be possible
  at any threshold after the fact, so the consumer writes one small record
  per payment, tagged with the model that produced it.

## Getting payments in

### From an export

A bank's payment export, whatever its columns, is rewritten in the format the
rest of Detektive reads by a mapping file:

```bash
cd ml
DETEKTIVE_SALT='a long secret kept by the bank' \
  python -m detektive_ml.adapters mapped export.csv adapters/my-bank.toml ../data/raw/bank_Trans.csv
```

`ml/adapters/example-bank.toml` is a worked example for a typical Indian
export (debit and credit account, IFSC codes, amount with thousands
separators, channel such as UPI, NEFT or RTGS, and an optional column of
what was already reported as suspicious). Copy it and change the names. The
mapping file says:

| Section | What it holds |
| --- | --- |
| `[columns]` | which column is the time (and its format), sender, receiver, their banks, amount, currency, channel and, optionally, a label and the bank's own payment reference |
| `[defaults]` | values for columns the export does not have, such as the currency |
| `[methods]` | each channel onto one of the seven payment methods the engine knows; different channels must stay different |
| `[currencies]` | each currency code onto the engine's names |
| `[labels]` | label values onto 1 (known suspicious) and 0 |
| `[privacy]` | `hash_accounts = true` to pseudonymise, with the secret in `DETEKTIVE_SALT` |

It refuses rather than guesses: a channel or currency with no mapping stops
the run with a list of the values, and rows without a readable time, both
accounts and an amount are counted and left out, never filled in. It reports
what it read, wrote and dropped.

With a `reference` column mapped, it also writes `bank_Trans.references.csv`:
the bank's own id for each payment against the number Detektive gives it.
That is how the bank's alerts are matched to Detektive's scores later. It
links the pseudonymised data back to the bank's records, so it stays with
the bank, like the secret.

The result can be scored as a file (`detektive-score bank_Trans.csv --model
models --scores scores.csv`), replayed into the stream at any speed
(`detektive-replay`), or used to train a model on the bank's own data with the
same pipeline as HI-Small. Models trained on IBM's synthetic data are a
starting point only: [validation.md](validation.md) shows how little a model
carries from one dataset to another, and a pilot should retrain.

### Live, from the payment system

For a live pilot, a connector inside the bank writes each payment, as it is
made, to the `payments` topic as JSON:

```json
{"tx_id": 18, "ts": 1793714520, "src": 1, "dst": 0, "src_bank": 4, "dst_bank": 9,
 "amount": 49000.0, "currency": "INR", "received_amount": 49000.0,
 "received_currency": "INR", "format": "ach"}
```

| Field | Meaning |
| --- | --- |
| `tx_id` | the payment's number, unique; a repeat is dropped as a duplicate |
| `ts` | when it was made, in seconds since 1970 (UTC) |
| `src`, `dst` | sender and receiver as numbers: the connector keeps a table from account to number |
| `src_bank`, `dst_bank` | their banks as numbers (optional) |
| `amount`, `currency` | what the sender paid; currency as an ISO code (`INR`, `USD`, `EUR` and so on) |
| `received_amount`, `received_currency` | what the receiver got |
| `format` | `ach`, `wire`, `cheque`, `cash`, `credit_card`, `reinvestment` or `bitcoin`, mapped from the channel as in the export mapping |

Key each message by the sender's number, so one sender's payments stay in
order. Messages that do not parse go to `payments-dead-letter`, and Prometheus
alerts on them ([slo.md](slo.md)). No label is sent: in a live stream nobody
knows yet.

## Shadow mode

```bash
DETEKTIVE_MODEL=/models DETEKTIVE_NETWORK=/models/network \
  docker compose -f compose.yaml -f deploy/pilot/compose.shadow.yaml up -d --build
```

`deploy/pilot/compose.shadow.yaml` starts the consumer with `--shadow` and
the store with `--scores-topic scores`. The consumer then:

- scores every payment, with the trees and the graph network, exactly as it
  would for real;
- writes every score to the `scores` topic: the payment's number, both scores
  and the model they came from (its card's training time), for example
  `{"tx_id":18,"score":0.0123,"network":0.0410,"model":"2026-11-30T09:12:44Z"}`;
- publishes no alerts, whatever its alerts topic says.

The store keeps the scores in ClickHouse's `scores` table, one row per
payment and model, beside the payments themselves. Comparing two models is
reading two models' rows; a payment scored twice (after a restart) is kept
once.

**Nothing is lost on a crash.** Scores are sent to the broker without
waiting for each one and confirmed in groups of 2,000. The consumer stores a
payment's offset only once the score for it is confirmed, so a crash can make
it score a few payments again, never skip writing one. A test runs the
scorer's sample through a shadow consumer and checks that every payment has
exactly one score, equal to LightGBM's, that no alert was published, and that
a restart finds nothing left to read.

## Comparing with the bank's rules

The bank's monitoring system already raises some number of alerts a day, and
its team already works through them. That number is the budget: the
comparison gives Detektive the same number each day, its highest-scored
payments, and asks what the team would have found working those instead.

It needs three things from the pilot period: the payments that were
replayed, Detektive's scores (from the store) and the rules' alerts, as a CSV
with the payment each was raised on, the rule, and the outcome of its
investigation:

```
reference,rule,outcome
T0091822,large cash deposit,dismissed
T0091840,rapid movement,confirmed
T0091877,structuring,
```

`outcome` is `confirmed` (found suspicious, whatever happened next),
`dismissed`, or empty while still open. Alerts can name payments by `tx_id`
instead of `reference`; a payment raised by two rules counts as one alert.

```bash
cd ml
python -m detektive_ml.shadow_report ../data/raw/bank_Trans.csv rule_alerts.csv \
  --references ../data/raw/bank_Trans.references.csv \
  --clickhouse http://localhost:8123 --from "2026-11-01 00:00" --out ../results/shadow
```

It reads the scores straight from ClickHouse (or from a file with `--scores`)
and writes `report.md`, `report.json`, a day-by-day `daily.csv` and
`review.csv`. The report sets out how many alerts the two lists share, what
the investigations found among the rules' alerts, and how many of the
confirmed ones Detektive would also have raised.

**The part nobody has looked at.** Detektive's alerts that the rules did not
raise were never investigated: in shadow mode nobody saw them. Whether they
are worth anything is exactly what the pilot is for, and it is not
something a model's own scores can answer. So the report puts a random
sample of them (100 by default) in `review.csv`. Once analysts have worked
those like any other alert and filled in the outcome column,

```bash
python -m detektive_ml.shadow_report ... --reviewed ../results/shadow/review.csv
```

turns the sample into an estimate, with a 95% interval, of how many confirmed
cases the whole set holds. The sample is random, not the top of the list, so
the estimate is fair to the set as a whole. A hundred alerts with about a
third confirmed gives an interval about ±9 points wide; more narrows it.

### Trying it on HI-Small

Without a bank there are no rule alerts, so `detektive_ml.rules` makes some:
large payments, large cash, structuring just under the large-payment line,
money passed straight through an account in a day, an account paying ten or
more payees in a day, and large cross-currency payments. None of them looks
at the graph. Their lines are set from the amounts in the training period, as
banks set theirs from volumes, without looking at any label, and every
alert's outcome is filled in from the label, as if investigations always
found the truth:

```bash
python -m detektive_ml.rules ../data/raw/HI-Small_Trans.csv rule_alerts.csv \
  --calibrate-until "2022-09-06 13:36" --from "2022-09-08 16:12" \
  --until "2022-09-11 00:00" --outcomes-from-labels
python -m detektive_ml.shadow_report ../data/raw/HI-Small_Trans.csv rule_alerts.csv \
  --clickhouse http://localhost:8123 --from "2022-09-08 16:12" \
  --until "2022-09-11 00:00" --truth --review-from-labels
```

The period is HI-Small's test period without its sparse tail (the same one
every other result uses): 1,014,774 payments over three days, 1,143 of them
laundering. The scores are the shadow run's: the tree model, scoring the
replayed stream.

| At 515 alerts a day | Rules | Detektive |
| --- | ---: | ---: |
| Alerts | 1,545 | 1,545 |
| Raised by both | 9 | 9 |
| Laundering among them | 6 | 423 |
| Share of alerts that were laundering | 0.4% | 27.4% |
| Share of the period's laundering caught | 0.5% | 37.0% |

With `--review-from-labels`, the sample is reviewed from the labels too:
27 of 100 confirmed, so an estimated 415 confirmed cases (296 to 560) among
Detektive's 1,536 alerts the rules did not raise. The true number is 422.

Scoring the same file in strict time order instead (`detektive-score`)
catches 428 rather than 423: in the stream, payments from three partitions
arrive slightly out of order, which moves a few graph features. On those
scores, six different random samples each gave an interval that held the
true number.

What this shows is that the method works, not that Detektive beats a bank's
rules. These rules are a simple stand-in, and HI-Small gives them little to
find: its laundering is seldom cash (2% of it, against 10% of ordinary
payments) and seldom among the very largest payments (its 90th percentile
amount is about half that of ordinary payments), which is where rules about
amounts look. A bank's rules are tuned on years of its own outcomes, and
catch what its investigators have learned to look for. The real number
comes only from a bank's own alerts and outcomes.

Two more things limit it. The comparison is by payment, while many banks
alert on an account or a customer over a period; an account-level version
would group Detektive's scores the same way. And a reviewed sample from a
pilot is only as good as the investigations: analysts who know which alerts
came from the model may judge them differently, so they should not be told.

## Not done yet

- **A connector for a particular payment system.** The event format above is
  the contract; writing to it from a bank's systems is the bank's side.
- **Retraining on the bank's data** works with the existing pipeline, but
  needs labels: the reports the bank has already filed, or its analysts'
  verdicts from the pilot.
