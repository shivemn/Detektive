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
IDs" of Egressy et al. (2024).

Week 14 adds the paper's other ideas as options (`Options`), each of which can
be switched on alone:

- **ports:** each neighbour carries its far account's port number within its
  list (`sampler.ports`), so repeat payments to one account look different
  from payments to many;
- **directional:** payments in and payments out get their own message
  weights. The network already reads both directions; this stops it from
  having to describe both with one function;
- **edge updates:** each hop-1 payment is updated with a summary of its near
  account (U or V) before it is pooled, so a payment is read in the light of
  everything else that account did;
- **a third hop** (a third `ks` entry): each hop-2 account is summarised from
  its own recent payments, as each hop-1 account is from hop 2.

Week 15 adds the graph engine's hand-written features (rings, fans,
scatter-gathers) as an option too: for the scored payment only ("own"), or
for every payment the network reads ("all").

With every option off and two hops, this is the week 13 network, parameter
for parameter.
"""

from dataclasses import dataclass

import torch
from torch import nn

from detektive_ml.gnn.data import NUMERIC


class PaymentEncoder(nn.Module):
    def __init__(self, cardinality: list[int], dim: int, graph: int = 0):
        super().__init__()
        sizes = [min(8, max(2, c // 2)) for c in cardinality]
        self.embed = nn.ModuleList(nn.Embedding(c, s) for c, s in zip(cardinality, sizes))
        self.mlp = nn.Sequential(nn.Linear(len(NUMERIC) + graph + sum(sizes), dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor, graph: torch.Tensor | None = None) -> torch.Tensor:
        parts = [numeric] + ([graph] if graph is not None else []) + [e(categorical[..., j]) for j, e in enumerate(self.embed)]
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


@dataclass(frozen=True)
class Options:
    ports: bool = False
    directional: bool = False
    edge_update: bool = False
    graph: str = "none"  # the graph engine's features: "none", "own" (the scored payment's) or "all"

    def __post_init__(self):
        if self.graph not in GRAPH:
            raise ValueError(f"graph must be one of {GRAPH}")

    @property
    def name(self) -> str:
        on = [n for n, v in (("ports", self.ports), ("dir", self.directional), ("edge", self.edge_update)) if v]
        if self.graph != "none":
            on.append(f"graph-{self.graph}")
        return "+".join(on) or "base"


GRAPH = ("none", "own", "all")


PORT_DIM = 4


class TemporalGNN(nn.Module):
    def __init__(self, cardinality: list[int], dim: int = 64, dropout: float = 0.1,
                 ks: tuple[int, ...] = (8, 4), options: Options | None = None, graph_width: int = 0):
        super().__init__()
        options = options or Options()
        if (options.graph != "none") != (graph_width > 0):
            raise ValueError("graph features need graph_width, and graph_width needs graph features")
        self.ks, self.options = tuple(ks), options
        hops = len(self.ks)
        port = PORT_DIM if options.ports else 0
        pooled = 2 * dim + 1
        # Built deepest hop first, in the order week 13 built them, so the
        # default network starts from the same random weights.
        self.encode = PaymentEncoder(cardinality, dim, graph_width if options.graph == "all" else 0)
        msg, node = {}, {}
        for level in range(hops, 1, -1):
            # payment + age + (far end is U, far end is V) [+ port] [+ far account's summary]
            msg[level] = self._message(dim + 1 + 2 + port + (dim if level < hops else 0), dim)
            node[level] = nn.Sequential(nn.Linear((2 if options.directional else 1) * pooled, dim), nn.ReLU())
        self.deep_msg = nn.ModuleDict({str(k): v for k, v in msg.items()})
        self.deep_node = nn.ModuleDict({str(k): v for k, v in node.items()})
        # hop 1: payment + age + far end is the other account [+ port] + far account's summary
        self.msg1 = self._message(dim + 1 + 1 + port + dim, dim)
        own_graph = dim if options.graph == "own" else 0
        self.head = nn.Sequential(
            nn.Linear(dim + 4 * pooled + own_graph, 2 * dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, 1),
        )
        if options.ports:
            self.port = nn.ModuleList(nn.Embedding(k, PORT_DIM) for k in self.ks)
        if options.edge_update:
            self.near = nn.Sequential(nn.Linear(pooled, dim), nn.ReLU())
            self.update = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU())
        if options.graph == "own":
            self.graph = nn.Sequential(nn.Linear(graph_width, dim), nn.ReLU())

    def _message(self, width: int, dim: int) -> nn.Module:
        def one():
            return nn.Sequential(nn.Linear(width, dim), nn.ReLU())

        return nn.ModuleList([one(), one()]) if self.options.directional else one()

    def forward(self, t: dict[str, torch.Tensor]) -> torch.Tensor:
        """`t` holds, for B payments (see `train.tensors`):
        x_num/x_cat (B, ...): the payments themselves;
        h1_* (B, 4, k1, ...): hop 1, with age, ego flag, port and mask;
        h2_* (B, 4, k1, 2, k2, ...): hop 2, likewise; h3_* if there is a third hop."""
        o = self.options
        every = o.graph == "all"
        own = self.encode(t["x_num"], t["x_cat"], t["x_graph"] if every else None)

        w = None  # summary of each far account of the hop above, from the hop below it
        for level in range(len(self.ks), 1, -1):
            p = f"h{level}"
            parts = [self.encode(t[f"{p}_num"], t[f"{p}_cat"], t[f"{p}_graph"] if every else None),
                     t[f"{p}_age"].unsqueeze(-1), t[f"{p}_ego"]]
            if o.ports:
                parts.append(self.port[level - 1](t[f"{p}_port"]))
            if w is not None:
                parts.append(w)
            x = torch.cat(parts, dim=-1)  # (..., 2, k, width): into and out of each account
            msg = self.deep_msg[str(level)]
            if o.directional:
                m = torch.stack([msg[0](x[..., 0, :, :]), msg[1](x[..., 1, :, :])], dim=-3)
                summary = masked_pool(m, t[f"{p}_mask"], dims=(-2,)).flatten(-2)
            else:
                summary = masked_pool(msg(x), t[f"{p}_mask"], dims=(-3, -2))
            w = self.deep_node[str(level)](summary)

        parts = [self.encode(t["h1_num"], t["h1_cat"], t["h1_graph"] if every else None),
                 t["h1_age"].unsqueeze(-1), t["h1_ego"].unsqueeze(-1)]
        if o.ports:
            parts.append(self.port[0](t["h1_port"]))
        x = torch.cat(parts + [w], dim=-1)  # (B, 4, k1, width)
        if o.directional:  # lists 0 and 2 are payments in, 1 and 3 payments out
            m1 = torch.stack([self.msg1[d % 2](x[:, d]) for d in range(4)], dim=1)
        else:
            m1 = self.msg1(x)
        mask = t["h1_mask"]
        if o.edge_update:
            near = torch.stack([masked_pool(m1[:, 2 * a : 2 * a + 2], mask[:, 2 * a : 2 * a + 2], dims=(1, 2))
                                for a in (0, 1)], dim=1)  # (B, 2, pooled): U, V
            near = self.near(near)[:, [0, 0, 1, 1]].unsqueeze(2).expand(-1, -1, m1.shape[2], -1)
            m1 = m1 + self.update(torch.cat([m1, near], dim=-1))  # still never negative
        sides = masked_pool(m1, mask, dims=(-2,))  # (B, 4, pooled)

        head = [own, sides.flatten(1)]
        if o.graph == "own":
            head.append(self.graph(t["x_graph"]))
        return self.head(torch.cat(head, dim=-1)).squeeze(-1)
