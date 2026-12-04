# Data

Nothing in this folder is committed. Download the data yourself.

## IBM Transactions for Anti-Money Laundering (AMLworld)

Source: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
Licence: Community Data License Agreement – Sharing 1.0

The data is **synthetic**. It comes from IBM's agent-based simulator, not from a
real bank. Every claim in this repo about accuracy is a claim about this
simulator unless it says otherwise.

Put the files here:

```
data/raw/HI-Small_Trans.csv      # 5,078,345 transactions, start here
data/raw/HI-Small_Patterns.txt   # the laundering attempts, by pattern type
```

Then convert the CSV to Parquet once (much faster to load afterwards):

```
python -m detektive_ml.prepare data/raw/HI-Small_Trans.csv data/processed/hi_small.parquet
```

The other sizes (LI-Small, HI-Medium, ...) follow the same file naming and
load the same way.

## Other datasets, for validation

Used by [docs/validation.md](../docs/validation.md). Check each source page for
its licence before using the data for anything beyond research.

**IBM LI-Small**, from the same Kaggle page as HI-Small: the same generator
with about half as much laundering.

```
data/raw/LI-Small_Trans.csv      # 6,924,049 transactions
data/raw/LI-Small_Patterns.txt
```

**SAML-D** (Oztas et al., 2023), a separate synthetic simulator:
https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml

```
data/raw/SAML-D.csv              # 9,504,852 transactions
```

It is rewritten in IBM's format before anything else reads it:

```
python -m detektive_ml.adapters saml-d data/raw/SAML-D.csv data/raw/SAML-D_Trans.csv
```

**Elliptic** (Weber et al., 2019), real Bitcoin transactions labelled by
Elliptic: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set

```
data/raw/elliptic_txs_features.csv
data/raw/elliptic_txs_classes.csv
data/raw/elliptic_txs_edgelist.csv
```

All three download with Kaggle's command-line tool (`pip install kaggle`,
then an API token from your Kaggle settings), for example:

```
kaggle datasets download -d ellipticco/elliptic-data-set -p data/raw --unzip
```
