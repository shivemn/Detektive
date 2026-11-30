"""Save a trained graph network for the Rust scorer (week 16).

Two files go in the model directory:

- `network.safetensors`: every weight, as little-endian f32, in the
  safetensors layout (an 8-byte header length, a JSON header, then the data);
- `network.json`: everything else the scorer needs to turn a payment into
  inputs exactly as training did. That covers the neighbour counts, the
  window, the options, each numeric input's training mean and std, each
  category's vocabulary, the graph features' transform and the alert
  threshold.

The Rust side (`crates/score/src/network`) refuses a file whose format or
options it does not know, rather than guessing.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch

from detektive_ml.gnn.data import CATEGORICAL, Stream
from detektive_ml.gnn.model import TemporalGNN

FORMAT = "detektive-network/1"


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header, blobs, offset = {}, [], 0
    for name in sorted(tensors):
        data = np.ascontiguousarray(tensors[name], dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(tensors[name].shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)  # keep the data 8-byte aligned
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    blob = path.read_bytes()
    (n,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8 : 8 + n])
    body = blob[8 + n :]
    return {k: np.frombuffer(body[v["data_offsets"][0] : v["data_offsets"][1]], dtype="<f4").reshape(v["shape"])
            for k, v in header.items()}


def export(model: TemporalGNN, s: Stream, window: int, threshold: float, out: Path, about: dict | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    write_safetensors(out / "network.safetensors", weights)
    o = model.options
    card = {
        "format": FORMAT,
        "ks": list(model.ks),
        "window_seconds": window,
        "dim": int(model.encode.mlp[2].out_features),
        "options": {"ports": o.ports, "directional": o.directional, "edge_update": o.edge_update, "graph": o.graph},
        "numeric": s.inputs["numeric"],
        "categorical": list(CATEGORICAL),
        "vocab": s.inputs["vocab"],
        "dropped": s.info.get("dropped", []),
        "graph": s.inputs.get("graph") if o.graph != "none" else None,
        "threshold": threshold,
        "about": about or {},
    }
    (out / "network.json").write_text(json.dumps(card, indent=2))


def load(out: Path, cardinality: list[int]) -> TemporalGNN:
    """The saved network, back in PyTorch (for checks)."""
    from detektive_ml.gnn.model import Options

    card = json.loads((out / "network.json").read_text())
    graph = card["graph"]
    model = TemporalGNN(cardinality, dim=card["dim"], ks=tuple(card["ks"]), options=Options(**card["options"]),
                        graph_width=len(graph["names"]) if graph else 0)
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in read_safetensors(out / "network.safetensors").items()})
    return model.eval()
