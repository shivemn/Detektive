"""Train and evaluate the temporal graph network.

    python -m detektive_ml.gnn.train data/processed/hi_small.parquet
    python -m detektive_ml.gnn.train data/processed/hi_small.parquet --drop payment_format

Same protocol as the tree models: 60/20/20 split by time, threshold chosen on
validation, seeds 0, 1 and 2, scores with and without the sparse tail.

Every training epoch sees all the laundering payments of the training period
and a fresh random sample of `--negatives` times as many normal ones. Going
through all 3 million training payments every epoch would take hours on two
CPU cores. Early stopping watches PR-AUC on a fixed part of the validation
period: all its laundering payments and 50,000 normal ones. The threshold and
the final scores use all of validation and test.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score

from detektive_ml.data import load
from detektive_ml.evaluate import (DEFAULT_SEEDS, format_summary, save, score_with_tail, summarise)
from detektive_ml.gnn.data import Stream, build_stream
from detektive_ml.gnn.model import TemporalGNN
from detektive_ml.gnn.sampler import Batch, Sampler

WINDOW = 4 * 24 * 3600


def tensors(s: Stream, b: Batch, window: int) -> dict[str, torch.Tensor]:
    """Gather features for a sampled batch. Missing neighbours (-1) read row 0
    and are masked out."""
    t = s.ts[b.target]

    def take(pos: np.ndarray, prefix: str, out: dict):
        safe = np.maximum(pos, 0)
        out[f"{prefix}_num"] = torch.from_numpy(s.numeric[safe])
        out[f"{prefix}_cat"] = torch.from_numpy(s.categorical[safe])
        extra = (slice(None),) + (None,) * (pos.ndim - 1)
        age = (t[extra] - s.ts[safe]) / 3600.0
        out[f"{prefix}_age"] = torch.from_numpy((np.log1p(np.maximum(age, 0)) / np.log1p(window / 3600)).astype(np.float32))
        out[f"{prefix}_mask"] = torch.from_numpy(pos >= 0)

    out: dict[str, torch.Tensor] = {
        "x_num": torch.from_numpy(s.numeric[b.target]),
        "x_cat": torch.from_numpy(s.categorical[b.target]),
    }
    take(b.hop1, "h1", out)
    take(b.hop2, "h2", out)
    out["h1_ego"] = torch.from_numpy(b.hop1_ego.astype(np.float32))
    out["h2_ego"] = torch.from_numpy(b.hop2_ego.astype(np.float32))
    return out


@torch.no_grad()
def predict(model: TemporalGNN, s: Stream, sampler: Sampler, positions: np.ndarray, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = np.empty(len(positions), dtype=np.float64)
    for i in range(0, len(positions), batch):
        part = positions[i : i + batch]
        out[i : i + batch] = torch.sigmoid(model(tensors(s, sampler.sample(part), sampler.window))).numpy()
    return out


def fit(s: Stream, sampler: Sampler, seed: int, *, negatives: int = 20, epochs: int = 15, patience: int = 3,
        batch: int = 512, dim: int = 64, lr: float = 1e-3, log=print) -> TemporalGNN:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = np.arange(s.train.start, s.train.stop)
    pos = train[s.y[train] == 1]
    neg = train[s.y[train] == 0]
    val = np.arange(s.val.start, s.val.stop)
    normal = val[s.y[val] == 0]
    watch = np.concatenate([val[s.y[val] == 1],
                            np.random.default_rng(1234).choice(normal, min(50_000, len(normal)), replace=False)])
    watch.sort()

    model = TemporalGNN(s.cardinality, dim=dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, best_state, waited = -1.0, None, 0
    for epoch in range(epochs):
        started = time.perf_counter()
        model.train()
        chosen = np.concatenate([pos, rng.choice(neg, min(negatives * len(pos), len(neg)), replace=False)])
        rng.shuffle(chosen)
        total = 0.0
        for i in range(0, len(chosen), batch):
            part = chosen[i : i + batch]
            logits = model(tensors(s, sampler.sample(part), sampler.window))
            loss = loss_fn(logits, torch.from_numpy(s.y[part].astype(np.float32)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(part)
        ap = average_precision_score(s.y[watch], predict(model, s, sampler, watch))
        log(f"  epoch {epoch}: loss {total / len(chosen):.4f}, validation PR-AUC (part) {ap * 100:.2f}, "
            f"{time.perf_counter() - started:.0f}s")
        if ap > best:
            best, waited = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="prepared .parquet (or raw .csv)")
    parser.add_argument("--drop", nargs="+", default=[], metavar="COLUMN",
                        help="leave these categorical features out (e.g. payment_format)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--k1", type=int, default=8)
    parser.add_argument("--k2", type=int, default=4)
    parser.add_argument("--negatives", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--threads", type=int, default=0, help="torch threads (0: all)")
    parser.add_argument("--scores", action="store_true", help="write the first seed's validation and test scores")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    s = build_stream(load(args.data), tuple(args.drop))
    sampler = Sampler(s, WINDOW, k1=args.k1, k2=args.k2)
    print(f"{s.n:,} payments, {s.info['accounts']:,} accounts | train {s.train.stop:,} "
          f"({int(s.y[s.train].sum()):,} laundering) | val {s.val.stop - s.val.start:,} | "
          f"test {s.test.stop - s.test.start:,}", flush=True)
    val = np.arange(s.val.start, s.val.stop)
    test = np.arange(s.test.start, s.test.stop)

    runs, trimmed_runs = {}, {}
    name = "gnn" + "".join(f"_no-{d}" for d in args.drop)
    for seed in args.seeds:
        started = time.perf_counter()
        print(f"seed {seed}:", flush=True)
        model = fit(s, sampler, seed, negatives=args.negatives, epochs=args.epochs,
                    log=lambda m: print(m, flush=True))
        p_val = predict(model, s, sampler, val)
        p_test = predict(model, s, sampler, test)
        full, trimmed = score_with_tail(s.y[val], p_val, s.y[test], p_test, s.tail)
        runs[seed], trimmed_runs[seed] = full, trimmed
        print(f"  F1 {trimmed.f1 * 100:.2f}, PR-AUC {trimmed.pr_auc * 100:.2f} | incl. tail F1 {full.f1 * 100:.2f}, "
              f"PR-AUC {full.pr_auc * 100:.2f} | {time.perf_counter() - started:.0f}s", flush=True)
        if args.scores and seed == args.seeds[0]:
            args.out.mkdir(parents=True, exist_ok=True)
            where = np.concatenate([val, test])
            path = args.out / f"scores__{name}__{args.data.stem}.csv"
            pl.DataFrame({"tx_id": s.tx_ids[where], "score": np.concatenate([p_val, p_test])}).sort("tx_id").write_csv(path)
            print(f"  scores written to {path}", flush=True)

    path = save(name, args.data.stem, runs, s.info, args.out, runs_without_tail=trimmed_runs,
                extra={"k1": args.k1, "k2": args.k2, "negatives": args.negatives, "window_hours": WINDOW / 3600,
                       "params": sum(p.numel() for p in TemporalGNN(s.cardinality).parameters())})
    print("  without tail:", format_summary(summarise(list(trimmed_runs.values()))))
    print("  full test   :", format_summary(summarise(list(runs.values()))))
    print(f"  saved {path}")


if __name__ == "__main__":
    main()
