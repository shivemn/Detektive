# The public demo

A live Detektive anyone can open: IBM's HI-Small replayed as a payment stream,
scored as it arrives, with alerts reaching the console while you watch. It is
the full stack from `compose.yaml`, behind HTTPS, on one free server.

The data is IBM's synthetic set. Nothing in the demo is a real payment, and
the console says so.

## What a visitor gets

- **The console**, at the server's address: the queue filling up, case views
  with the ring drawn and the reasons for each score, account views.
  Decisions work, but the API is read-only (`--read-only`), so they are kept
  in the visitor's browser and gone when the tab closes. Nobody can write to
  the shared database, so nobody can leave anything there for the next
  visitor to see.
- **Grafana**, at `/grafana`: the stream and service dashboards, read-only.
  There is no login form; the admin password is in the server's `.env`.

Nothing else is reachable. `deploy/demo/compose.demo.yaml` removes every
published port of the base stack (ClickHouse, Postgres, Redpanda, Prometheus,
the services' metrics) and does not start Redpanda Console. Caddy is the only
thing listening, on 80 and 443, with a certificate from Let's Encrypt. A CI
check (`.github/workflows/demo.yml`) fails if any other service publishes a
port.

**The replay restarts every three hours.** `deploy/demo/cycle.sh` empties the
stream, the tables and the cases, then replays HI-Small at 200 times real
speed: the busy days take about an hour and a half, a few alerts a minute,
then the sparse last days pass quietly. A systemd timer runs it. During a
restart the console is down for a minute or two.

## Setting it up on Oracle Cloud

Oracle's Always Free tier includes an Arm server with up to 4 cores and 24 GB
of memory at no cost, which runs the whole stack with room to spare. Any
Ubuntu server with Docker will do; these steps are for Oracle.

1. **Sign up** for Oracle Cloud's Free Tier. It asks for a card to check you
   are a person; Always Free resources are not charged. The home region you
   pick is permanent, and free Arm capacity differs by region.

2. **Create the server.** Compute, Instances, Create instance:
   - Image: Canonical Ubuntu 24.04 (the aarch64 build).
   - Shape: VM.Standard.A1.Flex, 4 OCPUs and 24 GB. 2 OCPUs and 12 GB also
     work, more slowly.
   - Networking: a public IPv4 address.
   - SSH keys: upload your public key, or save the generated one.
   - Boot volume: 100 GB is plenty (the Always Free allowance is 200 GB).

   "Out of capacity" means no free Arm servers in that availability domain
   right now: try another one in the list, try later, or ask for fewer cores.

3. **Open the web ports.** In the instance's subnet, open its security list
   and add two ingress rules from `0.0.0.0/0`: TCP port 80 and TCP port 443.
   (The server's own firewall is opened by the setup script.)

4. **Fetch the code and the data.** On the server (`ssh ubuntu@<ip>`):

   ```bash
   git clone https://github.com/shivemn/detektive && cd detektive
   sudo apt-get update && sudo apt-get install -y pipx unzip && pipx install kaggle
   mkdir -p ~/.kaggle   # then copy your kaggle.json there from your computer:
                        #   scp kaggle.json ubuntu@<ip>:~/.kaggle/
   ~/.local/bin/kaggle datasets download -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml \
       -f HI-Small_Trans.csv -p data/raw
   # Kaggle sends large files zipped
   cd data/raw && unzip -o '*.zip' && rm -f ./*.zip && cd ../..
   ```

   Or copy `HI-Small_Trans.csv` from your own computer with `scp`.

5. **Run the setup.**

   ```bash
   bash deploy/demo/setup.sh
   ```

   It installs Docker, opens ports 80 and 443 in the server's firewall,
   writes `.env` with a host name made from the server's address
   (`203-0-113-7.sslip.io` for 203.0.113.7, a free service that turns IP
   addresses into names, so Let's Encrypt can issue a certificate), fetches
   the trained models from the `models-hi-small-v1` release, builds the image
   (20 to 30 minutes the first time, on Arm), starts everything and installs
   the timer. It prints the address when it is done.

   With a domain of your own, point it at the server and run
   `DEMO_HOST=demo.example.com bash deploy/demo/setup.sh` instead.

## Running it

From the repository on the server:

```bash
# what is running
sudo docker compose -f compose.yaml -f deploy/demo/compose.demo.yaml ps
# follow the consumer (or store, api, caddy)
sudo docker compose -f compose.yaml -f deploy/demo/compose.demo.yaml logs -f consumer
# restart the replay now, or at another speed
sudo DEMO_SPEED=100 bash deploy/demo/cycle.sh
# when the next restart is due
systemctl list-timers detektive-demo.timer
# after pulling new code
git pull && sudo docker compose -f compose.yaml -f deploy/demo/compose.demo.yaml up -d --build
```

Oracle may reclaim an Always Free server it considers idle for a week (low
processor, network and memory use), and this demo is light work for a server
that size. If Oracle warns you, upgrading the account to Pay As You Go keeps
the same free allowance and ends the reclaiming.

## The recorded demo

Hosted at [detektive-demo.pages.dev](https://detektive-demo.pages.dev), on
Cloudflare Pages: upload the folder holding `dist-demo/index.html` as a
Pages project and it is live.

The console also builds as a single HTML file that needs no server: a
snapshot of alerts, case views and accounts recorded from a running API
(`npm run snapshot`, then `npm run build:demo`; see
[console.md](console.md)). It works offline and can be put on any static
host. It is the fallback when the live demo is down, and the easiest thing to
attach to an application.
