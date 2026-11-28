"""A two-hop graph network over each payment's recent neighbourhood.

The network works in three steps:

1. **Encode every payment.** It encodes each payment it is shown (the one being
   scored, its neighbours and theirs) from the payment's own features. For a
   neighbour it adds how long before the scored payment it happened, and
   whether its far account is one of the scored payment's two accounts.
2. **Summarise each hop-1 account.** For each hop-1 neighbour W, it combines
   W's recent payments in and out (hop 2) into a summary of W: mean, max and
   how many there were.
3. **Score the payment.** For each of the four lists (into U, out of U, into
   V, out of V), it combines the neighbour payments, each with its far
   account's summary. The four results, with the scored payment's own
   encoding, go to a small network that gives one logit.

This is message passing in the GraphSAGE / GIN family, applied to a temporal
neighbourhood, with the scored payment's two accounts marked as in the "ego
IDs" of Egressy et al. Weeks 14–16 add the paper's other ideas.
"""

import torch
from torch import nn

from detektive_ml.gnn.data import NUMERIC


class PaymentEncoder(nn.Module):
    def __init__(self, cardinality: list[int], dim: int):
        super().__init__()
        sizes = [min(8, max(2, c // 2)) for c in cardinality]
        self.embed = nn.ModuleList(nn.Embedding(c, s) for c, s in zip(cardinality, sizes))
        self.mlp = nn.Sequential(nn.Linear(len(NUMERIC) + sum(sizes), dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        parts = [numeric] + [e(categorical[..., j]) for j, e in enumerate(self.embed)]
        return self.mlp(torch.cat(parts, dim=-1))


def masked_pool(x: torch.Tensor, mask: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    """Mean and max over `dims` where mask is set, plus log(1 + count).
    `x` comes out of a ReLU, so it is never negative: zeroing the masked
    entries leaves the max of the rest unchanged (and 0 when none is left)."""
    m = mask.unsqueeze(-1).to(x.dtype)
    xm = x * m
    count = m.sum(dim=dims)
    mean = xm.sum(dim=dims) / count.clamp(min=1)
    return torch.cat([mean, xm.amax(dim=dims), torch.log1p(count)], dim=-1)


class TemporalGNN(nn.Module):
    def __init__(self, cardinality: list[int], dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.encode = PaymentEncoder(cardinality, dim)
        # hop 2: payment + age + (far end is U, far end is V)
        self.msg2 = nn.Sequential(nn.Linear(dim + 1 + 2, dim), nn.ReLU())
        self.node = nn.Sequential(nn.Linear(2 * dim + 1, dim), nn.ReLU())
        # hop 1: payment + age + far end is the other account + far account's summary
        self.msg1 = nn.Sequential(nn.Linear(dim + 1 + 1 + dim, dim), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(dim + 4 * (2 * dim + 1), 2 * dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, 1),
        )

    def forward(self, t: dict[str, torch.Tensor]) -> torch.Tensor:
        """`t` holds, for B payments (see `train.tensors`):
        x_num/x_cat (B, ...): the payments themselves;
        h1_* (B, 4, k1, ...): hop 1, with age, ego flag and mask;
        h2_* (B, 4, k1, 2, k2, ...): hop 2, likewise."""
        own = self.encode(t["x_num"], t["x_cat"])

        e2 = self.encode(t["h2_num"], t["h2_cat"])
        m2 = self.msg2(torch.cat([e2, t["h2_age"].unsqueeze(-1), t["h2_ego"]], dim=-1))
        w = self.node(masked_pool(m2, t["h2_mask"], dims=(-3, -2)))  # (B, 4, k1, dim)

        e1 = self.encode(t["h1_num"], t["h1_cat"])
        m1 = self.msg1(torch.cat([e1, t["h1_age"].unsqueeze(-1), t["h1_ego"].unsqueeze(-1), w], dim=-1))
        sides = masked_pool(m1, t["h1_mask"], dims=(-2,))  # (B, 4, 2*dim+1)

        return self.head(torch.cat([own, sides.flatten(1)], dim=-1)).squeeze(-1)
