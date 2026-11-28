"""Each payment's recent neighbourhood, as it stood when the payment arrived.

For a payment from U to V, the network looks at:

- hop 1: the last `k1` payments into U, out of U, into V and out of V;
- hop 2: for each of those payments' other account W, the last `k2`
  payments into W and out of W.

Every one of them came *before* the payment being scored in the stream, and
inside the window (no older than the window length before it). Nothing later
is ever read, so a score could have been computed live. Hop 2 is read as of
the scored payment's arrival too, not as of the hop-1 payment's.

It also marks where a neighbour is one of the payment's own two accounts.
That lets the network see a payment back and forth (V had paid U), and rings
of three (V paid W, and W paid U).

Lookups are vectorised. Each account's payments in and out are kept in stream
order (a CSR layout), keyed by (account, position). "The last k before
position i" is then one binary search plus a slice, for a whole batch at
once.
"""

from dataclasses import dataclass

import numpy as np

from detektive_ml.gnn.data import Stream


class Index:
    """One direction (payments out of, or into, each account) in stream order."""

    def __init__(self, account: np.ndarray, accounts: int):
        self.n = len(account)
        # stable sort: each account's payments stay in stream order
        self.order = np.argsort(account, kind="stable")
        self.keys = account[self.order].astype(np.int64) * self.n + self.order
        counts = np.bincount(account, minlength=accounts)
        self.start = np.concatenate([[0], np.cumsum(counts)])

    def recent(self, accounts: np.ndarray, before: np.ndarray, oldest: np.ndarray, k: int,
               ts: np.ndarray) -> np.ndarray:
        """Positions of the last `k` payments of each account that came before
        position `before` and no earlier than time `oldest`; -1 where there
        are fewer. Shape: accounts.shape + (k,), oldest first."""
        shape = accounts.shape
        a = accounts.reshape(-1).astype(np.int64)
        b = before.reshape(-1).astype(np.int64)
        lo = self.start[a]
        hi = np.searchsorted(self.keys, a * self.n + b, side="left")
        slots = hi[:, None] - k + np.arange(k)[None, :]
        valid = slots >= lo[:, None]
        pos = self.order[np.clip(slots, 0, len(self.order) - 1)]
        valid &= ts[pos] >= oldest.reshape(-1)[:, None]
        pos = np.where(valid, pos, -1)
        return pos.reshape(*shape, k)


@dataclass
class Batch:
    target: np.ndarray  # (B,) positions of the payments scored
    hop1: np.ndarray  # (B, 4, k1): into U, out of U, into V, out of V
    hop1_ego: np.ndarray  # (B, 4, k1) the other account is the payment's other end
    hop2: np.ndarray  # (B, 4, k1, 2, k2): into W, out of W
    hop2_ego: np.ndarray  # (B, 4, k1, 2, k2, 2): the other account is U, is V


class Sampler:
    def __init__(self, s: Stream, window: int, k1: int = 8, k2: int = 4):
        self.s = s
        self.window = window
        self.k1, self.k2 = k1, k2
        accounts = int(max(s.src.max(), s.dst.max())) + 1
        self.out = Index(s.src, accounts)
        self.into = Index(s.dst, accounts)

    def _both(self, accounts, before, oldest, k):
        """Into and out of each account: shape accounts.shape + (2, k)."""
        i = self.into.recent(accounts, before, oldest, k, self.s.ts)
        o = self.out.recent(accounts, before, oldest, k, self.s.ts)
        return np.stack([i, o], axis=-2)

    def other_end(self, pos: np.ndarray, outgoing: np.ndarray) -> np.ndarray:
        """The account at the far end of each payment: the receiver of a
        payment out, the sender of a payment in; -1 for no payment."""
        safe = np.maximum(pos, 0)
        w = np.where(outgoing, self.s.dst[safe], self.s.src[safe])
        return np.where(pos >= 0, w, -1)

    def sample(self, target: np.ndarray) -> Batch:
        s = self.s
        u, v = s.src[target], s.dst[target]
        oldest = s.ts[target] - self.window
        ends = np.stack([u, v], axis=1)  # (B, 2)
        before = np.repeat(target[:, None], 2, axis=1)
        h1 = self._both(ends, before, np.repeat(oldest[:, None], 2, axis=1), self.k1)  # (B, 2, 2, k1)
        h1 = h1.reshape(len(target), 4, self.k1)  # U in, U out, V in, V out
        outgoing = np.array([False, True, False, True])[None, :, None]
        w = self.other_end(h1, outgoing)
        far = np.where(np.arange(4)[None, :, None] < 2, v[:, None, None], u[:, None, None])
        hop1_ego = (w == far) & (h1 >= 0)

        shape = w.shape
        before2 = np.broadcast_to(target[:, None, None], shape)
        oldest2 = np.broadcast_to(oldest[:, None, None], shape)
        h2 = self._both(np.maximum(w, 0), before2, oldest2, self.k2)  # (B, 4, k1, 2, k2)
        h2 = np.where((h1 >= 0)[..., None, None], h2, -1)
        z = self.other_end(h2, np.array([False, True])[None, None, None, :, None])
        hop2_ego = np.stack([z == u[:, None, None, None, None], z == v[:, None, None, None, None]], axis=-1)
        hop2_ego &= (h2 >= 0)[..., None]
        return Batch(target, h1, hop1_ego, h2, hop2_ego)
