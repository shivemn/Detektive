# The analyst console

The console is where an alert becomes a decision. An analyst picks an alert,
reads why it fired and how the money moved, and decides, then goes on to the
next. All of it happens on one screen, from the keyboard if they like.

**A clickable version** runs on 80 recorded HI-Small alerts with no stack
behind it; `npm run build:demo` builds it (below). HI-Small is synthetic data
from IBM's simulator, not real payments.

```
+-----------------+-----------------------------------+------------------+
| queue           | ₹13,57,703  A-183187 → A-9905      | why it fired     |
| 0.992 Very high |                                   |  paid by ACH ███ |
| Scatter-gather  |   A-324812 ──> 9 accounts ──> A-9905 |  ...             |
| 0.991 ...       |        (time runs left to right)  | in the graph     |
|                 | how the money moved (timeline)    | decision G F N   |
+-----------------+-----------------------------------+------------------+
```

## The three panes

- **Queue (left).** Open alerts, highest score first, filtered by status
  (open, decided, all) and pattern. Each row shows:
  - the score with a word beside it ("Very high"), so risk is never shown by
    colour alone;
  - sender and receiver;
  - the amount in rupees;
  - the pattern, in its colour;
  - the time in IST.

  New alerts appear as the store writes them, sorted into place and briefly
  marked.
- **The case (centre).** The alerted payment in rupees, with the original
  amount and currency beside it, and the graph network's score in shadow.
  Below it, the payments around the alert are drawn with money moving left
  to right.
  - For a ring, the accounts are in the order the money reached them, ending
    at the receiver.
  - For anything else, five columns: who paid the sender, the sender, the
    accounts in between, the receiver, and whom the receiver paid. Within a
    column the earliest payment is on top.
  - The pattern is drawn in its colour and the alerted payment in ink.
    Everything else in the window is faded.
  - Several payments between the same two accounts are one line, labelled
    with how many there were and their total.
  - Clicking an account opens its activity.

  Under the picture, the pattern's payments as a timeline: when each was made
  and how long before the alert.
- **Decision (right).** The five reasons in words, each with a bar for how
  far it pushed the score. Hovering a reason lights up the payments it is
  about: the receiver's payers for a fan-in reason, the ring for a ring
  reason, the payment itself for its amount, method or time. Then the graph
  facts, the decision buttons with a note, and every earlier verdict with who
  gave it and when.

## On smaller screens

The three panes fit from a 1024-pixel window up: below about 1560 pixels the
pattern counts in the top bar go (the queue's filter has them), then the side
panes narrow and the timeline drops its original-currency and time-before
columns. On a phone the queue and the alert take turns: tap an alert to open
it, "All alerts" to go back. The alert then reads top to bottom: the payment,
the picture, why it fired and the decision, and every payment of the pattern
last. A tap does what pointing does with a mouse, on a reason or a payment.

A large pattern is drawn zoomed out to fit, and its labels are scaled back
up so they stay readable. When a pattern has more than eight payments, their
labels show only when pointed at; the timeline below lists them all.

On a demo (recorded or public), the analyst is filled in as "Guest", since
nothing is stored, and a short note on first visit says what the screen
shows and which keys to use. The top bar of the recording says how many of
the dataset's alerts it holds, rather than counting the rest as open.

## Keys

| Key | Does |
| --- | --- |
| J, K | next and previous alert |
| G | genuine |
| F | false alarm |
| N | needs more |
| A | take the alert (assign it to yourself) |
| Esc | close an account |

After a verdict the queue moves straight to the next alert. A decision needs
the analyst's name, typed once at the top; the browser remembers it.

## Design rules

From the blueprint: a calm, dense instrument for people who read alerts all
day.

- **Colour means one thing each.** Neutral greys for structure. One
  red-to-amber scale for risk only. One hue per pattern, the same in the
  queue, the chips and the graph: ring violet, scatter-gather teal, fan-in
  blue, fan-out magenta.
- **Numbers line up.** Amounts, account ids, times and scores are in tabular
  monospaced figures, right-aligned in tables.
- **Rupees first,** grouped in lakhs and crores (₹13,57,703; ₹4.91 L on a
  graph label), with the original amount and currency beside them.
- **Light and dark,** following the system unless switched.

## Running it

```bash
# with the stack: the API serves the built console
docker compose up -d --build        # http://localhost:8090

# working on it: Vite proxies /api to an API on :8090
cd console && npm install && npm run dev

npm run typecheck && npm test       # types; formatting and layout tests
npm run build                       # console/dist, what the API serves

# the clickable demo: record a running API, then one self-contained file
npm run snapshot                    # demo-snapshot.json (not committed)
npm run build:demo                  # dist-demo/index.html
```

React and TypeScript, built with Vite. The graph is drawn with Cytoscape.js
using fixed positions from `src/layout.ts`, so the picture is the same every
time an alert is opened. The demo build swaps the API for the recorded
snapshot (`src/demo.ts`). Verdicts there last only until the page is closed,
and a few held-back alerts arrive every 20 seconds to show the live queue.

Against an API started with `--read-only`, as in the public demo
([demo.md](demo.md)), the console reads everything from the API as usual but
keeps decisions in the browser (`src/local.ts`): they are laid over the queue
and the case view so the console behaves the same, and nothing is stored. A
banner says so.

## Known gaps

- **No sign-in**, as noted in [storage.md](storage.md).
- **The network does not explain itself.** Its score is shown, but the
  reasons are the trees'.
- **One queue for everyone.** There are no teams, workloads or
  service-level timers yet.
