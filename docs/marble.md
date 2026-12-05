# Alerts into Marble

Detektive's own console is enough to try it and to run a small queue. A bank
that already works its alerts in a case manager will want Detektive's alerts
there too, beside the rest, with the same assignment, notes and reporting.
The forwarder does that for [Marble](https://github.com/checkmarble/marble),
an open-source decision engine and case manager for fraud and AML teams.

It reads the alerts topic and sends each alert to Marble as an object of its
own type, `detektive_alerts`. From there Marble's scenarios decide what
happens to it: a rule such as "score at least 0.5, or a ring" can send the
decision to review and open a case in an analyst's inbox, using whatever else
Marble knows about the accounts.

## Setting it up

1. **Run Marble.** For a first try, its own compose file, from a clone of
   its repository:

   ```bash
   docker compose -f docker-compose-dev.yaml --env-file .env.dev.example up -d
   ```

   Its API is then on port 8080 and its app on 3000. Redpanda Console and
   Grafana use those ports in Detektive's stack, so move them (below).

2. **Add the table.** In Marble's data model, create a table named
   `detektive_alerts` with these fields:

   | Field | Type | Nullable |
   | --- | --- | --- |
   | `object_id` | String | no |
   | `updated_at` | Timestamp | no |
   | `paid_at` | Timestamp | no |
   | `sender_account` | String | no |
   | `receiver_account` | String | no |
   | `amount` | Float | no |
   | `currency` | String | no |
   | `amount_inr` | Float | yes |
   | `payment_method` | String | no |
   | `score` | Float | no |
   | `threshold` | Float | no |
   | `network_score` | Float | yes |
   | `pattern` | String | no |
   | `shortest_cycle` | Int | no |
   | `scatter_gather` | Int | no |
   | `receiver_fan_in` | Int | no |
   | `sender_fan_out` | Int | no |
   | `reasons` | String | no |

   Every Marble table has `object_id` and `updated_at`. Here the object id
   is the payment's tx_id, and `updated_at` is the payment's time, so a
   repeat carries the same time and changes nothing. `pattern` is `ring`, `scatter-gather`, `fan-in`, `fan-out`,
   `back-and-forth` or `none`, and `reasons` is the alert's reasons in words,
   one after another. If the bank's accounts are already in Marble, link
   `sender_account` and `receiver_account` to them, so rules and cases can
   use what is known about each account.

3. **Make an API key** in Marble's settings.

4. **Optionally, a scenario** with `detektive_alerts` as its trigger object,
   and a workflow that opens a case for decisions to review. Marble can run
   it on a schedule over the alerts it has received; to have each alert
   decided as it arrives instead, give the forwarder the scenario's id.

5. **Start the forwarder**, on top of the base stack:

   ```bash
   MARBLE_API_KEY=... CONSOLE_PORT=8081 GRAFANA_PORT=3001 \
     docker compose -f compose.yaml -f deploy/marble/compose.marble.yaml up -d --build
   ```

   `MARBLE_URL` defaults to a Marble API on the same machine
   (`http://host.docker.internal:8080`); `MARBLE_SCENARIO` takes the
   scenario's id. Outside Docker the same settings are flags:
   `detektive-forward --marble-url ... --marble-api-key ...`.

## How it behaves

- **Batches.** Alerts go in batches of up to 100 (Marble's limit for one
  call), at least once a second.
- **Nothing is lost.** Offsets are committed only once Marble has taken the
  whole batch, so a crash can send a batch again, never skip one. Marble
  keeps one current object per `object_id`, so a repeat leaves it as it
  was.
- **Marble down or busy.** No answer, 429 or a 5xx is retried, waiting half
  a second and doubling up to 30 seconds, for as long as it takes. Alerts
  wait in the topic meanwhile.
- **Marble refuses.** Anything else (a wrong key, a field the data model
  does not have) stops the forwarder with Marble's message: the next alert
  would be refused for the same reason. Nothing from the failed batch is
  committed, so once it is fixed the forwarder starts where it stopped.
- **Decisions repeat.** A decision is not keyed the way an object is, so
  after a crash an alert can be decided twice. Running the scenario on
  Marble's schedule instead avoids that.
- **Shadow mode sends nothing**, because in shadow mode the consumer
  publishes no alerts. The forwarder is for when alerts go to people.

## What is tested, and what is not

The tests run the forwarder against librdkafka's mock broker and a small
server that answers like Marble's public API (v1): the ingestion and
decision routes, the `X-API-Key` header, 1 to 100 objects a call, a 503
before it accepts, a 400 for a refusal. They check that every alert arrives
exactly once with every field, that a restart sends nothing more, that a
scenario gets one decision request per alert, and that a refused batch is
there to send again. It has not yet been run against a live Marble, so the
data model above has not been checked by Marble itself.

## Tazama

[Tazama](https://github.com/tazama-lf) was the other open-source candidate.
It is a transaction monitoring engine more than a case manager: payments
come in as ISO 20022 messages through its own API, and its rule and typology
processors score them. Detektive would fit there as one more rule processor,
which is a larger piece of work than handing over alerts, and is not done.
