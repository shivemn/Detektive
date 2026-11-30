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
    graph: np.ndarray | None = None  # float32 (n, graph features), if given
    graph_names: tuple[str, ...] = ()
    inputs: dict = field(default_factory=dict)  # how raw values became inputs, for scoring elsewhere

    @property
    def n(self) -> int:
        return len(self.src)


def graph_inputs(graph: pl.DataFrame, tx_ids: np.ndarray, train_end: int,
                 inputs: dict | None = None) -> tuple[np.ndarray, tuple[str, ...]]:
    """The graph engine's features for each payment, in stream order. They
    are counts, lengths and percentages, all at least 0, so each is taken as
    log(1 + x) and standardised with training-period statistics, like the
    row features."""
    names = tuple(c for c in graph.columns if c != "tx_id")
    order = pl.DataFrame({"tx_id": tx_ids}).join(graph, on="tx_id", how="left", maintain_order="left")
    if order.select(pl.any_horizontal(pl.col(names).is_null()).any()).item():
        raise ValueError("the graph features do not cover every payment")
    x = order.select(pl.col(names).cast(pl.Float32).clip(lower_bound=0).log1p()).to_numpy()
    del order
    mean, std = x[:train_end].mean(axis=0, dtype=np.float64), x[:train_end].std(axis=0, dtype=np.float64) + 1e-6
    mean, std = mean.astype(np.float32), std.astype(np.float32)
    x -= mean
    x /= std
    if inputs is not None:
        inputs["graph"] = {"names": list(names), "mean": mean.tolist(), "std": std.tolist()}
    return x, names


def build_stream(df: pl.DataFrame, drop: tuple[str, ...] = (), graph: pl.DataFrame | None = None) -> Stream:
    """`df` as prepared by `detektive_ml.data.load`. `drop` blanks the named
    categorical columns (every payment gets the unseen code), which is how a
    model is trained without the payment method. `graph` (tx_id and the graph
    engine's features) adds those features to every payment."""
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
    inputs = {"numeric": {"names": list(NUMERIC), "mean": mean.tolist(), "std": std.tolist()}, "vocab": {}}

    categorical = np.zeros((n, len(CATEGORICAL)), dtype=np.int64)
    cardinality = []
    for j, c in enumerate(CATEGORICAL):
        values = rows[c].cast(pl.String)
        seen = values.head(a).unique().sort().to_list()
        codes = {v: k + 1 for k, v in enumerate(seen)}
        cardinality.append(len(codes) + 1)
        inputs["vocab"][c] = seen  # code k + 1 is seen[k]; 0 is anything else
        if c not in drop:
            categorical[:, j] = values.replace_strict(codes, default=0, return_dtype=pl.Int64).to_numpy()

    tail_start = sparse_tail_start(df.select("timestamp"))
    tail = ts[b:] >= int(tail_start.timestamp()) if tail_start else None
    info = split.summary()
    info["sparse_tail_start"] = str(tail_start) if tail_start else None
    info["accounts"] = len(index)
    if drop:
        info["dropped"] = list(drop)
    tx_ids = df["tx_id"].to_numpy()
    g, names = graph_inputs(graph, tx_ids, a, inputs) if graph is not None else (None, ())
    return Stream(src, dst, ts, numeric, categorical, cardinality,
                  df["is_laundering"].to_numpy().astype(np.int8), tx_ids,
                  slice(0, a), slice(a, b), slice(b, n), tail, info, g, names, inputs)
