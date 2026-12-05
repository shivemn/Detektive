# Models

Trained models go here, one directory per model or straight in this one
(model.onnx, model.json, model.txt). They are not committed. To make one:

```bash
cargo run --release -p detektive-graph -- data/raw/HI-Small_Trans.csv --batch 4096 --features graph.csv
cd ml && python -m detektive_ml.models.export ../data/processed/hi_small.parquet ../graph.csv ../models
```

See [docs/scoring.md](../docs/scoring.md).

The graph network goes in its own directory (network.safetensors and
network.json), saved by training with `--save`:

```bash
cd ml && python -m detektive_ml.gnn.train ../data/processed/hi_small.parquet \
    --ports --directional --edge-update --graph ../graph.csv --graph-inputs all \
    --seeds 0 --save ../models/network
```

See [docs/gnn.md](../docs/gnn.md).

## The trained models, ready to use

The models the results and the public demo use (trees, graph network and
drift reference, trained on HI-Small) are attached to the GitHub release
`models-hi-small-v1` as `detektive-models-hi-small.tgz`. To use them without
training:

```bash
curl -fsSL https://github.com/shivemn/detektive/releases/download/models-hi-small-v1/detektive-models-hi-small.tgz \
    | tar -xz -C models
```

They are trained on IBM's synthetic data and are for trying Detektive out,
not for scoring real payments: [docs/validation.md](../docs/validation.md)
shows how little a model trained on one dataset carries to another.
