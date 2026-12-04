# Beyond HI-Small

Everything up to here was measured on one synthetic dataset, IBM's HI-Small.
That proves the method on one generator. This page asks whether it holds up on
three other datasets, each a different kind of evidence:

| Dataset | What it is | What it can show |
| --- | --- | --- |
| IBM LI-Small | the same generator, a fifth as much laundering | whether the models survive a lower laundering rate |
| SAML-D | a separate simulator, built with AML specialists, 17 typologies | whether the method is more than one generator's quirks |
| Elliptic | real Bitcoin transactions, labelled by Elliptic | whether the method works on real data at all |

None of them is bank payments in India; none replaces a pilot.

Two questions for each, kept apart because they are different claims:

- **Transfer.** The models as shipped, trained on HI-Small, scoring the other
  dataset unchanged (`detektive_ml.transfer`). Reported at the model card's
  threshold, at a threshold re-chosen on the other dataset's validation period
  (what a bank could do with a few weeks of labels and no retraining), and as
  PR-AUC, which needs no threshold at all.
- **Method.** The same pipeline trained on the other dataset under the same
  protocol: graph engine in stream order, LightGBM with the HI-Small settings,
  60/20/20 time split, threshold from validation, three seeds.

The numbers come from `results/`, one JSON file per run.

## LI-Small: the same generator, less laundering

LI-Small has 6.9 million payments and 0.05% laundering, half HI-Small's
rate. Its test period has 791 laundering payments, and 925 with its sparse
tail.

| Model | F1 | PR-AUC | F1 incl. tail | PR-AUC incl. tail |
| --- | ---: | ---: | ---: | ---: |
| Trees trained on LI-Small (3 seeds) | 15.7 ± 0.1 | 11.2 ± 0.1 | 25.5 ± 0.2 | 20.2 ± 0.1 |
| Trees trained on HI-Small, as shipped | 17.5 | 12.3 | 29.3 | 23.6 |
| Trees trained on HI-Small, recalibrated | 17.8 | 12.3 | 29.5 | 23.6 |
| Graph network trained on HI-Small, as shipped | 22.9 | 16.2 | 35.1 | 27.5 |
| Published, trained on LI-Small: LightGBM + graph features | | | 20.8 ± 1.5 | |
| Published: XGBoost + graph features | | | 27.3 ± 0.3 | |
| Published: Multi-PNA with edge updates, the best network | | | 33.1 ± 2.6 | |

The published rows are from Egressy et al. (2024), who report the test
period with its tail; their split and settings are not exactly Detektive's,
so they are a reference, not a race.

What it says:

- **LI-Small is much harder, for everyone.** The published models keep a third
  to a half of their HI-Small scores here, and so do Detektive's (25.5 against
  58.6 with the tail). At half the rate, each laundering payment hides among
  twice as many ordinary ones.
- **The HI-Small models do better on LI-Small than models trained on it.**
  HI-Small has more laundering to learn from (5,177 payments against 3,565)
  at twice the rate, from the same generator, and that outweighs training on
  the right base rate. The model card's threshold needed almost no
  adjustment: 17.5 as shipped, 17.8 recalibrated.
- **The graph network transfers best**: 22.9 against the trees' 17.5, and 35.1
  with the tail, at the level of the best published network, without seeing
  a single LI-Small label. Its weakness on planted laundering
  ([robustness.md](robustness.md)) is accounts with a clean past; LI-Small's
  laundering comes from the same generator as HI-Small's, accounts and habits
  alike.

## SAML-D: a different simulator

SAML-D has 9.5 million payments over ten months, 0.10% laundering, in 17
typologies (structuring, smurfing, cash withdrawals, layered fan-in and
fan-out, cycles, behavioural changes and more), with sender and receiver in
18 countries. `detektive_ml.adapters` rewrites it in IBM's format; what
changes on the way (banks become countries, and the payment types and
currencies without an IBM equivalent borrow unused IBM names) is in its
docstring. Its last days are not sparse, so there is no tail to report.

Its test period (19 June to 23 August 2023) has 2,143 laundering payments.

| Model | F1 | Precision | Recall | PR-AUC |
| --- | ---: | ---: | ---: | ---: |
| Trees on one-row features only, trained on SAML-D (3 seeds) | 14.9 ± 0.1 | 92.9 | 8.1 | 9.8 |
| Trees on row and graph features, trained on SAML-D (3 seeds) | **65.4 ± 0.1** | 89.1 | 51.7 | 62.6 |
| Trees trained on HI-Small, as shipped | 0.2 | 0.1 | 0.6 | 0.1 |
| Graph network trained on HI-Small, as shipped | 0.1 | 0.1 | 0.0 | 0.1 |

The SAML-D paper (Oztas et al. 2023) publishes the data, not a model score,
so there is no published number to set these against.

What it says:

- **The method carries over; the models do not.** Retrained on SAML-D, the
  same pipeline scores 65.4, higher than on HI-Small. The models trained on
  HI-Small score nothing at all (PR-AUC 0.1%, the laundering rate itself, so
  no better than chance). Two simulators, built by different people, encode
  laundering differently, and a model learns its own simulator's encoding.
  The borrowed names for some payment types and currencies are not the
  reason: on the 1.36 million test payments whose type and currencies all
  have a true IBM equivalent, the shipped trees are still at chance (PR-AUC
  0.09% against a laundering rate of 0.09%).
- **The graph features are what work.** Without them the trees reach 14.9;
  with them, 65.4. The four strongest features are all graph features (fan-in
  and in-degree of the receiver, fan-out and out-degree of the sender),
  computed by the same engine in stream order. On HI-Small the same step was
  worth about 27 points; here it is worth 50.
- **So a bank would retrain, not reuse.** A model trained on synthetic data
  is a starting point at best. What travels between datasets is the engine
  and the training pipeline, which is what Detektive ships.

## Elliptic: real Bitcoin transactions

The Elliptic data set has 203,769 Bitcoin transactions, of which 46,564 are
labelled; 4,545 of those are illicit (scams, ransomware, dark markets). It
is the only real data here, and it is not bank payments: nodes are
transactions, edges are flows of coins between them, and time is 49 steps
about two weeks apart. There are no accounts, so the graph engine's rings,
fan-in and scatter-gather between accounts have nothing to run on. What
carries over is the method: boosted trees on each transaction's own features
plus features of its neighbourhood, under the same protocol
(`detektive_ml.elliptic`).

The split is the data set paper's: time steps 1 to 34 to train, 35 to 49 to
test, F1 on the illicit class (Weber et al. 2019). Detektive holds steps 29
to 34 out of training to choose the threshold, as it does everywhere, and
reports three seeds. The paper's models used the default threshold of 0.5,
so the same models at 0.5 are shown too.

| Features | Detektive, threshold from validation | Detektive, at 0.5 | Published random forest |
| --- | ---: | ---: | ---: |
| Local: the transaction's own 94 features | 69.4 ± 2.1 | 73.6 | 69.4 |
| All: plus Elliptic's 72 neighbour aggregates | 76.2 ± 1.9 | 78.7 | 78.8 |
| Local plus neighbourhood features built here from the edges | 74.9 ± 1.3 | 78.5 | |
| Published GCN / EvolveGCN, for reference | | | 62.8 / 72.0 |

What it says:

- **The trees match the published random forest**: 69.4 on local features
  (the same as the paper) and 78.7 against 78.8 on all features at the paper's
  threshold. On real data, the method is where the strongest published
  baseline is, and ahead of the published graph networks.
- **Neighbourhood features do the work there too.** Built from nothing but
  the edges (degrees, two-hop reach, the average of the neighbours'
  features), they lift F1 from 69.4 to 74.9, most of the way to Elliptic's
  own aggregates, which use data that is not public.
- **Choosing the threshold on validation costs a few points here.** The
  validation steps (29 to 34) are few and unlike the test steps, so the
  threshold they pick is worse than 0.5. The protocol keeps it anyway: on a
  real deployment there is no test set to pick from.
- **Nothing survives the dark-market shutdown.** Up to step 42 the trees on
  all features catch 61 to 98% of each step's illicit transactions. From step
  43 they catch almost none: about 7 of the 169 illicit transactions in steps
  43 to 49, 4%. The paper saw the same: when a
  major dark market closed, the illicit activity that followed looked like
  nothing in training. This is the planted-laundering result again, on real
  data: models catch what they have seen.

## What this adds up to

| Level of proof | Status |
| --- | --- |
| The method works on one dataset | HI-Small, every page before this one |
| It is not one generator's quirks | SAML-D, a separate simulator: retrained, the same pipeline scores 65.4 F1 and the graph features add 50 points; the HI-Small models score nothing there |
| It survives a lower laundering rate | LI-Small: harder for every model, Detektive's included; the HI-trained network transfers at about the published level |
| It works on real data | Elliptic: the same method matches the published random forest; the account-level engine itself has no real bank data to run on |
| It catches what it has not seen | No: [robustness.md](robustness.md), and Elliptic's dark-market shutdown |
| It works on real payments | Only a shadow-mode pilot can show that |

## Reproducing

```bash
# LI-Small: in-domain and transfer
cd ml && python -m detektive_ml.prepare ../data/raw/LI-Small_Trans.csv ../data/processed/li_small.parquet
cd .. && cargo run --release -p detektive-graph -- data/raw/LI-Small_Trans.csv --batch 4096 --features li_graph.csv
cargo run --release -p detektive-score -- data/raw/LI-Small_Trans.csv --model models --network models/network \
    --scores li_scores.csv --network-scores li_network_scores.csv
cd ml && python -m detektive_ml.models.graph_boost ../data/processed/li_small.parquet ../li_graph.csv --models lgbm
python -m detektive_ml.transfer ../data/processed/li_small.parquet ../models \
    --trees ../li_scores.csv --network ../li_network_scores.csv --name li_small

# SAML-D: rewrite it in IBM's format first, then the same steps
python -m detektive_ml.adapters saml-d ../data/raw/SAML-D.csv ../data/raw/SAML-D_Trans.csv

# Elliptic: the three elliptic_txs_*.csv files in data/raw
python -m detektive_ml.elliptic ../data/raw
```

Training on SAML-D's 9.5 million payments needs about 5 GB of memory and
about 20 minutes per seed on two cores.
