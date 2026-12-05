# Running beside a bank's system

Synthetic data can show the method works. Only a bank's own payments can
show what it catches. The way to find out without risk is a shadow pilot:
Detektive reads a copy of the bank's payments and scores every one, inside
the bank, and changes nothing. Its scores are then set against the alerts
the bank's existing rules raised, and against what the bank's analysts
concluded about them.

This page covers getting the bank's data in and running in shadow mode. The
comparison with the existing rules is the next step.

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
| `[columns]` | which column is the time (and its format), sender, receiver, their banks, amount, currency, channel and, optionally, a label |
| `[defaults]` | values for columns the export does not have, such as the currency |
| `[methods]` | each channel onto one of the seven payment methods the engine knows; different channels must stay different |
| `[currencies]` | each currency code onto the engine's names |
| `[labels]` | label values onto 1 (known suspicious) and 0 |
| `[privacy]` | `hash_accounts = true` to pseudonymise, with the secret in `DETEKTIVE_SALT` |

It refuses rather than guesses: a channel or currency with no mapping stops
the run with a list of the values, and rows without a readable time, both
accounts and an amount are counted and left out, never filled in. It reports
what it read, wrote and dropped.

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

## Not done yet

- **The comparison**: Detektive's scores against the existing rules' alerts
  and the analysts' conclusions, at the same alert budget. That is the next
  step.
- **A connector for a particular payment system.** The event format above is
  the contract; writing to it from a bank's systems is the bank's side.
- **Retraining on the bank's data** works with the existing pipeline, but
  needs labels: the reports the bank has already filed, or its analysts'
  verdicts from the pilot.
