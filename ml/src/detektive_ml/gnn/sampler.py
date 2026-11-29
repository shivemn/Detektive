"""Each payment's recent neighbourhood, as it stood when the payment arrived.

For a payment from U to V, the network looks at:

- hop 1: the last `k1` payments into U, out of U, into V and out of V;
- hop 2: for each of those payments' other account W, the last `k2`
  payments into W and out of W;
- hop 3 (optional): for each hop-2 payment's other account Z, the last `k3`
  payments into Z and out of Z.

Every one of them came *before* the payment being scored in the stream, and
inside the window (no older than the window length before it). Nothing later
is ever read, so a score could have been computed live. Deeper hops are read
as of the scored payment's arrival too, not as of the hop-1 payment's.

It also marks where a neighbour is one of the payment's own two accounts.
That lets the network see a payment back and forth (V had paid U), rings of
three (V paid W, and W paid U) and, with a third hop, rings of four. Within
each list, every neighbour also gets a port number (see `ports`).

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




def ports(far: np.ndarray) -> np.ndarray:
    """Port numbers within each list of neighbours (last axis, oldest first).

    The first account to appear in a list gets port 0, the next new one port
    1, and so on. A payment to or from an account already seen in the list
    gets that account's port. So the network can tell eight payments to eight
    accounts from eight payments to the same one, which mean and max pooling
    alone cannot. Ids are only compared, never used as inputs. Missing
    entries (-1) get port 0 and are masked anyway."""
    k = far.shape[-1]
    missing = far < 0
    f = np.where(missing, -1 - np.arange(k), far)  # missing entries never match
    first = (f[..., :, None] == f[..., None, :]).argmax(axis=-2)  # first i with f[i] == f[j]
    new = (first == np.arange(k)) & ~missing
    rank = np.cumsum(new, axis=-1) - 1
    return np.where(missing, 0, np.take_along_axis(rank, first, axis=-1))


@dataclass
class Batch:
    """Hop h (0-based) has shape (B, 4, k1) for h = 0, then adds (2, k) per
    hop: (B, 4, k1, 2, k2), (B, 4, k1, 2, k2, 2, k3). The 4 lists are into U,
    out of U, into V and out of V; each 2 is into W, out of W."""

    target: np.ndarray  # (B,) positions of the payments scored
    hops: list[np.ndarray]  # payment positions, -1 where there are fewer
    egos: list[np.ndarray]  # hop 0: far end is the other account; deeper: (..., 2) far end is U, is V
    ports: list[np.ndarray]  # port number of the far end within its list


class Sampler:
    def __init__(self, s: Stream, window: int, ks: tuple[int, ...] = (8, 4)):
        if len(ks) < 2:
            raise ValueError("need at least two hops")
        self.s = s
        self.window = window
        self.ks = tuple(ks)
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
        b = len(target)
        u, v = s.src[target], s.dst[target]
        oldest = s.ts[target] - self.window
        k1 = self.ks[0]
        ends = np.stack([u, v], axis=1)  # (B, 2)
        before = np.repeat(target[:, None], 2, axis=1)
        h = self._both(ends, before, np.repeat(oldest[:, None], 2, axis=1), k1)  # (B, 2, 2, k1)
        h = h.reshape(b, 4, k1)  # U in, U out, V in, V out
        far = self.other_end(h, np.array([False, True, False, True])[None, :, None])
        other = np.where(np.arange(4)[None, :, None] < 2, v[:, None, None], u[:, None, None])
        hops, egos, port = [h], [(far == other) & (h >= 0)], [ports(far)]

        for k in self.ks[1:]:
            extra = (slice(None),) + (None,) * (far.ndim - 1)
            shape = far.shape
            before = np.broadcast_to(target[extra], shape)
            old = np.broadcast_to(oldest[extra], shape)
            h = self._both(np.maximum(far, 0), before, old, k)  # shape + (2, k)
            h = np.where((far >= 0)[..., None, None], h, -1)
            outgoing = np.array([False, True])[(None,) * far.ndim + (slice(None), None)]
            far = self.other_end(h, outgoing)
            deeper = (slice(None),) + (None,) * (far.ndim - 1)
            ego = np.stack([far == u[deeper], far == v[deeper]], axis=-1) & (h >= 0)[..., None]
            hops.append(h)
            egos.append(ego)
            port.append(ports(far))
        return Batch(target, hops, egos, port)
