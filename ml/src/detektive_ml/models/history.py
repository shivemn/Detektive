"""Offline, point-in-time account behaviour for the tree challenger.

At each payment, look back independently at outgoing and incoming activity
for both endpoints. The order matches the Rust replay (timestamp, tx_id).
Only the preceding 24 hours are eligible. No raw account codes are output.
"""

import numpy as np
import polars as pl


def history_features(df: pl.DataFrame) -> pl.DataFrame:
    """Build prefix-only features. Call with the entire *ordered* stream.

    The sorted index is just a fast offline implementation of per-account
    queues. A lower bound on the current position excludes the current event
    even on self-transfers and equal timestamp ties.
    """
    n = len(df)
    if not n:
        raise ValueError("history requires at least one payment")
    ts = df["timestamp"].dt.epoch("us").to_numpy()
    tx = df["tx_id"].to_numpy()
    if np.any((ts[1:] < ts[:-1]) | ((ts[1:] == ts[:-1]) & (tx[1:] <= tx[:-1]))):
        raise ValueError("expected strict (timestamp, tx_id) order")
    if df.select(pl.any_horizontal(pl.col("src", "dst", "timestamp", "tx_id").is_null()).any()).item():
        raise ValueError("missing event key or endpoint")
    # Joint dictionary for each pair of roles. The codes only identify
    # equality, so introducing future accounts cannot change older results.
    def encode(left, right):
        x = pl.concat([df[left], df[right]]).cast(pl.Categorical).to_physical().to_numpy()
        return x[:n], x[n:]

    src, dst = encode("src", "dst")
    paid, received = encode("payment_currency", "receiving_currency")
    method = df["payment_format"].cast(pl.Categorical).to_physical().to_numpy()
    out = (src, dst, paid, np.log1p(df["amount_paid"].to_numpy()))
    inc = (dst, src, received, np.log1p(df["amount_received"].to_numpy()))
    positions = np.arange(n, dtype=np.int64)
    hour = 3_600_000_000
    windows = {h: np.searchsorted(ts, ts - h * hour) for h in (1, 24)}
    columns = {}
    for direction, (who, peer, currency, value) in (("out", out), ("in", inc)):
        order = np.argsort(who, kind="stable")
        keys = who[order].astype(np.int64) * n + order
        for end, (current, other, unit, amount) in (("src", out), ("dst", inc)):
            prefix = f"{end}_{direction}_"
            offset = current.astype(np.int64) * n
            stop = np.searchsorted(keys, offset + positions)
            for hours, start in windows.items():
                count = stop - np.searchsorted(keys, offset + start)
                columns[prefix + f"count_{hours}h"] = count.astype(np.float32)
            seen = columns[prefix + "count_24h"] > 0
            # Unseen lookups use the current index only as a safe placeholder.
            previous = np.where(seen, order[np.maximum(0, stop - 1)], positions)
            gap = (ts - ts[previous]) / 60_000_000
            same_unit = currency[previous] == unit
            for name, feature in (
                ("minutes", gap),
                ("same_method", method[previous] == method),
                ("same_peer", peer[previous] == other),
                ("log_amount_delta", np.where(same_unit, amount - value[previous], np.nan)),
            ):
                columns[prefix + name] = np.where(seen, feature, np.nan).astype(np.float32)
    return pl.DataFrame(columns)
