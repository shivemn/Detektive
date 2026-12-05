# Recording the demo video

A two-to-three-minute screen recording of the live demo, for the README and
for anyone who will not click a link. One take per shot is enough; cut
between them.

**Before recording.** Restart the replay (`sudo bash deploy/demo/cycle.sh` on the
server) and wait about ten minutes, so the queue has a few dozen alerts and
more are arriving. Use a 1920 × 1080 window, the dark theme, and your name
in the analyst box. Turn off notifications.

| # | Time | On screen | Say (or caption) |
| ---: | --- | --- | --- |
| 1 | 0:00–0:15 | The console, queue on the left, a new alert sliding in | "Detektive scores every payment in a stream and raises alerts for laundering rings. This is IBM's synthetic AML data, replayed live." |
| 2 | 0:15–0:45 | Open the top alert. The ring drawn left to right, pattern highlighted | "Each alert shows the payments around it, in time order. Here money leaves this account, passes through three others and comes back within hours." |
| 3 | 0:45–1:10 | Hover the reasons one by one, each lighting up its part of the graph | "The reasons are what moved the score, in words. Hovering one shows which payments it is about." |
| 4 | 1:10–1:30 | Click an account: its payments in and out, the other alerts it appears in | "An account view answers the next question: is this part of something bigger?" |
| 5 | 1:30–1:45 | Press F (false alarm) on one, G (genuine) on the next; the queue moves on | "A verdict is one key. In a deployment, verdicts are the labels the next model learns from." |
| 6 | 1:45–2:15 | Grafana at /grafana: payments per second, latency, drift row | "Behind it: about 29,000 payments a second, under a millisecond each, with drift and service objectives watched live." |
| 7 | 2:15–2:40 | The README's robustness table | "And where it fails: laundering paid by cheque instead of ACH gets through completely. The write-up has what that means and what would fix it." |
| 8 | 2:40–2:50 | The repository page | "The code, the results and how to run it are on GitHub." |

Keep every claim to what the README says, and say "synthetic data" at least
once. Upload to YouTube as unlisted or public, and link it under "Try it" in
the README.
