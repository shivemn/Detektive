"""The payment stream as arrays a graph network can sample from.

Payments are kept in stream order: sorted by time, then by tx_id, the order
the replayer sends them and the graph engine sees them. A payment's position
in that order is its index everywhere in this package. "Earlier" always means
a smaller index: two payments in the same minute are ordered as the stream
orders them, exactly as in the engine.

Each payment carries the features it has by itself, the same ones the tree
models use. Numbers are standardised with training-period means, and
categories become small integer codes learned on training payments (0 is kept
for values training never saw).
"""

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from detektive_ml.baselines.raw_xgb import row_features
from detektive_ml.split import sparse_tail_start, time_split

NUMERIC = ("log_amount_paid", "log_amount_received", "log_amount_ratio", "cross_currency", "same_bank",
           "self_transfer")
CATEGORICAL = ("payment_format", "payment_currency", "receiving_currency", "hour", "weekday")


@dataclass
class Stream:
    src: np.ndarray  # int64 account index
    dst: np.ndarray
    ts: np.ndarray  # int64 seconds
    numeric: np.ndarray  # float32 (n, len(NUMERIC))
    categorical: np.ndarray  # int64 (n, len(CATEGORICAL)), 0 = unseen
    cardinality: list[int]  # codes per categorical column, unseen included
    y: np.ndarray  # int8
    tx_ids: np.ndarray
    train: slice
    val: slice
    test: slice
    tail: np.ndarray | None  # over the test slice: in the sparse tail
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.src)


def build_stream(df: pl.DataFrame, drop: tuple[str, ...] = ()) -> Stream:
    """`df` as prepared by `detektive_ml.data.load`. `drop` blanks the named
    categorical columns (every payment gets the unseen code), which is how a
    model is trained without the payment method."""
    unknown = [d for d in drop if d not in CATEGORICAL]
    if unknown:
        raise ValueError(f"can only drop categorical columns {CATEGORICAL}, not {unknown}")
    df = df.sort(["timestamp", "tx_id"])
    split = time_split(df.select("timestamp", "is_laundering"))
    ts = df["timestamp"].dt.epoch("s").to_numpy().astype(np.int64)
    a = int(np.searchsorted(ts, int(split.val_start.timestamp()), "left"))
    b = int(np.searchsorted(ts, int(split.test_start.timestamp()), "left"))
    n = df.height

    accounts = pl.concat([df["src"], df["dst"]]).unique().sort()
    index = {k: i for i, k in enumerate(accounts.to_list())}
    src = df["src"].replace_strict(index, return_dtype=pl.Int64).to_numpy()
    dst = df["dst"].replace_strict(index, return_dtype=pl.Int64).to_numpy()

    rows = row_features(df).with_columns(
        pl.col("amount_ratio").clip(1e-6, 1e6).log().alias("log_amount_ratio"),
    )
    numeric = rows.select(NUMERIC).to_numpy().astype(np.float32)
    mean = numeric[:a].mean(axis=0)
    std = numeric[:a].std(axis=0) + 1e-6
    numeric = (numeric - mean) / std

    categorical = np.zeros((n, len(CATEGORICAL)), dtype=np.int64)
    cardinality = []
    for j, c in enumerate(CATEGORICAL):
        values = rows[c].cast(pl.String)
        seen = values.head(a).unique().sort().to_list()
        codes = {v: k + 1 for k, v in enumerate(seen)}
        cardinality.append(len(codes) + 1)
        if c not in drop:
            categorical[:, j] = values.replace_strict(codes, default=0, return_dtype=pl.Int64).to_numpy()

    tail_start = sparse_tail_start(df.select("timestamp"))
    tail = ts[b:] >= int(tail_start.timestamp()) if tail_start else None
    info = split.summary()
    info["sparse_tail_start"] = str(tail_start) if tail_start else None
    info["accounts"] = len(index)
    if drop:
        info["dropped"] = list(drop)
    return Stream(src, dst, ts, numeric, categorical, cardinality,
                  df["is_laundering"].to_numpy().astype(np.int8), df["tx_id"].to_numpy(),
                  slice(0, a), slice(a, b), slice(b, n), tail, info)
