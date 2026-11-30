"""Train and evaluate the temporal graph network.

    python -m detektive_ml.gnn.train data/processed/hi_small.parquet
    python -m detektive_ml.gnn.train data/processed/hi_small.parquet --drop payment_format
    python -m detektive_ml.gnn.train data/processed/hi_small.parquet --ports --validation-only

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
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score

from detektive_ml.data import load
from detektive_ml.evaluate import (
    DEFAULT_SEEDS,
    format_summary,
    save,
    score_with_tail,
    summarise,
)
from detektive_ml.gnn.data import Stream, build_stream
from detektive_ml.gnn.export import export
from detektive_ml.gnn.model import Options, TemporalGNN
from detektive_ml.gnn.sampler import Batch, Sampler

WINDOW = 4 * 24 * 3600


def tensors(s: Stream, b: Batch, window: int, graph: str = "none") -> dict[str, torch.Tensor]:
    """Gather features for a sampled batch. Missing neighbours (-1) read row 0
    and are masked out. `graph` says whose graph-engine features to gather."""
    t = s.ts[b.target]
    out: dict[str, torch.Tensor] = {
        "x_num": torch.from_numpy(s.numeric[b.target]),
        "x_cat": torch.from_numpy(s.categorical[b.target]),
    }
    if graph != "none":
        out["x_graph"] = torch.from_numpy(s.graph[b.target])
    for level, (pos, ego, port) in enumerate(zip(b.hops, b.egos, b.ports), start=1):
        p = f"h{level}"
        safe = np.maximum(pos, 0)
        out[f"{p}_num"] = torch.from_numpy(s.numeric[safe])
        out[f"{p}_cat"] = torch.from_numpy(s.categorical[safe])
        extra = (slice(None),) + (None,) * (pos.ndim - 1)
        age = (t[extra] - s.ts[safe]) / 3600.0
        out[f"{p}_age"] = torch.from_numpy((np.log1p(np.maximum(age, 0)) / np.log1p(window / 3600)).astype(np.float32))
        out[f"{p}_mask"] = torch.from_numpy(pos >= 0)
        out[f"{p}_ego"] = torch.from_numpy(ego.astype(np.float32))
        out[f"{p}_port"] = torch.from_numpy(port)
        if graph == "all":
            out[f"{p}_graph"] = torch.from_numpy(s.graph[safe])
    return out


@torch.no_grad()
def predict(model: TemporalGNN, s: Stream, sampler: Sampler, positions: np.ndarray, batch: int = 0) -> np.ndarray:
    """Scores in batches; by default 4,096 payments with two hops, fewer with
    more, so memory stays about the same."""
    batch = batch or max(256, 4096 // 4 ** (len(sampler.ks) - 2))
    model.eval()
    out = np.empty(len(positions), dtype=np.float64)
    for i in range(0, len(positions), batch):
        part = positions[i : i + batch]
        t = tensors(s, sampler.sample(part), sampler.window, model.options.graph)
        out[i : i + batch] = torch.sigmoid(model(t)).numpy()
    return out


def graph_width(s: Stream, options: Options) -> int:
    if options.graph == "none":
        return 0
    if s.graph is None:
        raise ValueError("graph inputs asked for, but the stream has no graph features (--graph)")
    return s.graph.shape[1]


def watch_set(s: Stream) -> np.ndarray:
    """The part of validation early stopping watches: all its laundering
    payments and a fixed sample of 50,000 normal ones."""
    val = np.arange(s.val.start, s.val.stop)
    normal = val[s.y[val] == 0]
    watch = np.concatenate([val[s.y[val] == 1],
                            np.random.default_rng(1234).choice(normal, min(50_000, len(normal)), replace=False)])
    watch.sort()
    return watch


def fit(s: Stream, sampler: Sampler, seed: int, *, options: Options | None = None, negatives: int = 20,
        epochs: int = 15, patience: int = 3, batch: int = 512, dim: int = 64, lr: float = 1e-3,
        log=print) -> tuple[TemporalGNN, dict]:
    """Returns the model from its best epoch, and a record of the epochs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = np.arange(s.train.start, s.train.stop)
    pos = train[s.y[train] == 1]
    neg = train[s.y[train] == 0]
    watch = watch_set(s)

    options = options or Options()
    model = TemporalGNN(s.cardinality, dim=dim, ks=sampler.ks, options=options, graph_width=graph_width(s, options))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, best_state, waited = -1.0, None, 0
    record = {"epochs": [], "seconds": []}
    for epoch in range(epochs):
        started = time.perf_counter()
        model.train()
        chosen = np.concatenate([pos, rng.choice(neg, min(negatives * len(pos), len(neg)), replace=False)])
        rng.shuffle(chosen)
        total = 0.0
        for i in range(0, len(chosen), batch):
            part = chosen[i : i + batch]
            logits = model(tensors(s, sampler.sample(part), sampler.window, options.graph))
            loss = loss_fn(logits, torch.from_numpy(s.y[part].astype(np.float32)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(part)
        ap = average_precision_score(s.y[watch], predict(model, s, sampler, watch))
        record["epochs"].append(round(ap * 100, 2))
        record["seconds"].append(round(time.perf_counter() - started, 1))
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
    record["best"] = round(best * 100, 2)
    return model, record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="prepared .parquet (or raw .csv)")
    parser.add_argument("--drop", nargs="+", default=[], metavar="COLUMN",
                        help="leave these categorical features out (e.g. payment_format)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--ks", type=int, nargs="+", default=[8, 4],
                        help="neighbours per list at each hop (two or three numbers)")
    parser.add_argument("--ports", action="store_true", help="give neighbours port numbers")
    parser.add_argument("--directional", action="store_true", help="separate weights for payments in and out")
    parser.add_argument("--edge-update", action="store_true", help="update hop-1 payments with their near account")
    parser.add_argument("--graph", type=Path, help="the graph engine's features (CSV from detektive-graph)")
    parser.add_argument("--graph-inputs", choices=["own", "all"], default="own",
                        help="give the graph features of the scored payment only, or of every payment read")
    parser.add_argument("--negatives", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--threads", type=int, default=0, help="torch threads (0: all)")
    parser.add_argument("--validation-only", action="store_true",
                        help="train and report the watched part of validation only, to choose a design; "
                             "never reads test")
    parser.add_argument("--scores", action="store_true", help="write the first seed's validation and test scores")
    parser.add_argument("--scores-every-seed", action="store_true",
                        help="write validation and test scores for every seed (for blending)")
    parser.add_argument("--save", type=Path, metavar="DIR",
                        help="save the first seed's network there for the Rust scorer")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    options = Options(ports=args.ports, directional=args.directional, edge_update=args.edge_update,
                      graph=args.graph_inputs if args.graph else "none")
    ks = tuple(args.ks)

    graph = None
    if args.graph:  # counts: 32 bits are plenty, and halve the memory
        header = pl.read_csv(args.graph, n_rows=1).columns
        graph = pl.read_csv(args.graph, schema_overrides={c: pl.Int64 if c == "tx_id" else pl.Int32 for c in header})
    s = build_stream(load(args.data), tuple(args.drop), graph)
    sampler = Sampler(s, WINDOW, ks=ks)
    params = sum(p.numel() for p in TemporalGNN(s.cardinality, ks=ks, options=options,
                                                  graph_width=graph_width(s, options)).parameters())
    print(f"{s.n:,} payments, {s.info['accounts']:,} accounts | train {s.train.stop:,} "
          f"({int(s.y[s.train].sum()):,} laundering) | val {s.val.stop - s.val.start:,} | "
          f"test {s.test.stop - s.test.start:,} | {options.name}, hops {ks}, {params:,} parameters", flush=True)
    val = np.arange(s.val.start, s.val.stop)
    test = np.arange(s.test.start, s.test.stop)

    variant = "" if options == Options() and ks == (8, 4) else f"_{options.name}_k{'-'.join(map(str, ks))}"
    name = "gnn" + variant + "".join(f"_no-{d}" for d in args.drop)
    extra = {"ks": list(ks), "options": options.name, "negatives": args.negatives,
             "window_hours": WINDOW / 3600, "params": params}

    if args.validation_only:
        records = {}
        for seed in args.seeds:
            print(f"seed {seed}:", flush=True)
            _, records[seed] = fit(s, sampler, seed, options=options, negatives=args.negatives,
                                   epochs=args.epochs, log=lambda m: print(m, flush=True))
        best = np.array([r["best"] for r in records.values()])
        print(f"  watched validation PR-AUC: {best.mean():.2f} ± {best.std(ddof=1) if len(best) > 1 else 0:.2f} "
              f"({', '.join(f'{b:.2f}' for b in best)})")
        args.out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        path = args.out / f"select__{name}__{args.data.stem}__{stamp}.json"
        path.write_text(json.dumps({"model": name, "data": args.data.stem, "seeds": records, **extra}, indent=2))
        print(f"  saved {path}")
        return

    runs, trimmed_runs = {}, {}
    for seed in args.seeds:
        started = time.perf_counter()
        print(f"seed {seed}:", flush=True)
        model, _ = fit(s, sampler, seed, options=options, negatives=args.negatives, epochs=args.epochs,
                       log=lambda m: print(m, flush=True))
        p_val = predict(model, s, sampler, val)
        p_test = predict(model, s, sampler, test)
        full, trimmed = score_with_tail(s.y[val], p_val, s.y[test], p_test, s.tail)
        runs[seed], trimmed_runs[seed] = full, trimmed
        print(f"  F1 {trimmed.f1 * 100:.2f}, PR-AUC {trimmed.pr_auc * 100:.2f} | incl. tail F1 {full.f1 * 100:.2f}, "
              f"PR-AUC {full.pr_auc * 100:.2f} | {time.perf_counter() - started:.0f}s", flush=True)
        if args.save and seed == args.seeds[0]:
            export(model, s, WINDOW, full.threshold, args.save,
                   {"data": args.data.stem, "seed": seed, "name": name, "validation_f1": full.val_f1})
            print(f"  network saved to {args.save}", flush=True)
        if args.scores_every_seed or (args.scores and seed == args.seeds[0]):
            args.out.mkdir(parents=True, exist_ok=True)
            where = np.concatenate([val, test])
            suffix = f"__seed{seed}" if args.scores_every_seed else ""
            path = args.out / f"scores__{name}__{args.data.stem}{suffix}.csv"
            pl.DataFrame({"tx_id": s.tx_ids[where], "score": np.concatenate([p_val, p_test])}).sort("tx_id").write_csv(path)
            print(f"  scores written to {path}", flush=True)

    path = save(name, args.data.stem, runs, s.info, args.out, runs_without_tail=trimmed_runs, extra=extra)
    print("  without tail:", format_summary(summarise(list(trimmed_runs.values()))))
    print("  full test   :", format_summary(summarise(list(runs.values()))))
    print(f"  saved {path}")


if __name__ == "__main__":
    main()
