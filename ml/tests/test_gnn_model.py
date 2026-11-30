import numpy as np
import pytest

torch = pytest.importorskip("torch")

from detektive_ml.data import read_raw_csv  # noqa: E402
from detektive_ml.gnn.data import build_stream, graph_inputs  # noqa: E402
from detektive_ml.gnn.model import Options, TemporalGNN, masked_pool  # noqa: E402
from detektive_ml.gnn.sampler import Sampler  # noqa: E402
from detektive_ml.gnn.train import fit, predict, tensors  # noqa: E402
from detektive_ml.synthetic import write_sample  # noqa: E402


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    path = tmp_path_factory.mktemp("gnn_model") / "s.csv"
    return read_raw_csv(write_sample(path, rows=6000, positive_rate=0.03, seed=2))


def fake_graph(df):
    import polars as pl

    rng = np.random.default_rng(5)
    ids = df["tx_id"].to_numpy()
    g = pl.DataFrame({"tx_id": ids, "fan": rng.integers(0, 50, len(ids)), "cycles": rng.integers(0, 3, len(ids)),
                      "ratio": rng.integers(0, 400, len(ids))})
    return g.sample(fraction=1.0, shuffle=True, seed=1)  # order must not matter


@pytest.fixture(scope="module")
def stream(raw):
    return build_stream(raw)


@pytest.fixture(scope="module")
def graph_stream(raw):
    return build_stream(raw, graph=fake_graph(raw))


def test_graph_inputs_follow_the_stream_order(raw, graph_stream):
    s = graph_stream
    g = fake_graph(raw)
    assert s.graph.shape == (s.n, 3) and s.graph_names == ("fan", "cycles", "ratio")
    # the same transform by hand, row by row in stream order
    by_id = {r[0]: r[1:] for r in g.iter_rows()}
    x = np.log1p(np.array([by_id[i] for i in s.tx_ids], dtype=np.float64))
    train = x[: s.train.stop]
    expected = (x - train.mean(axis=0)) / (train.std(axis=0) + 1e-6)
    assert np.allclose(s.graph, expected, atol=1e-5)
    with pytest.raises(ValueError, match="cover every payment"):
        graph_inputs(g.head(10), s.tx_ids, s.train.stop)


def test_masked_pool_ignores_masked_entries():
    x = torch.tensor([[[1.0], [5.0], [3.0]]]).relu()
    mask = torch.tensor([[True, False, True]])
    mean, mx, count = masked_pool(x, mask, dims=(-2,))[0]
    assert (mean.item(), mx.item()) == (2.0, 3.0)
    assert count.item() == pytest.approx(np.log1p(2))
    nothing = masked_pool(x, torch.zeros_like(mask), dims=(-2,))[0]
    assert nothing.tolist() == [0.0, 0.0, 0.0]


def test_a_payment_with_no_history_still_scores(stream):
    model = TemporalGNN(stream.cardinality, dim=16)
    sampler = Sampler(stream, 3600)
    first = np.array([0])
    out = model(tensors(stream, sampler.sample(first), sampler.window))
    assert out.shape == (1,) and torch.isfinite(out).all()


EVERYTHING = Options(ports=True, directional=True, edge_update=True)
VARIANTS = [Options(), Options(ports=True), Options(directional=True), Options(edge_update=True), EVERYTHING]


def test_the_default_is_the_week_13_network(stream):
    # HI-Small's category counts; same shapes in the same order as week 13, so
    # the same weights from the same seed
    assert sum(p.numel() for p in TemporalGNN([8, 16, 16, 25, 7]).parameters()) == 110_846


@pytest.mark.parametrize("ks", [(8, 4), (4, 3, 2)])
@pytest.mark.parametrize("options", VARIANTS, ids=lambda o: o.name)
def test_every_variant_scores(stream, options, ks):
    model = TemporalGNN(stream.cardinality, dim=16, ks=ks, options=options)
    sampler = Sampler(stream, 10**9, ks=ks)
    out = model(tensors(stream, sampler.sample(np.array([0, 10, 4000])), sampler.window))
    assert out.shape == (3,) and torch.isfinite(out).all()


@pytest.mark.parametrize("graph", ["own", "all"])
def test_graph_features_reach_the_score(graph_stream, graph):
    s = graph_stream
    options = Options(ports=True, directional=True, edge_update=True, graph=graph)
    model = TemporalGNN(s.cardinality, dim=16, options=options, graph_width=3)
    sampler = Sampler(s, 10**9)
    at = np.array([4000])
    before = predict(model, s, sampler, at)
    import dataclasses

    changed = s.graph.copy()
    if graph == "own":
        changed[at] += 3.0
    else:  # a neighbour's features only
        near = sampler.sample(at).hops[0][0]
        changed[near[near >= 0][0]] += 3.0
    assert predict(model, dataclasses.replace(s, graph=changed), sampler, at) != pytest.approx(before)


def test_graph_options_need_graph_features(stream):
    with pytest.raises(ValueError):
        TemporalGNN(stream.cardinality, options=Options(graph="own"))
    with pytest.raises(ValueError):
        Options(graph="some")


@pytest.mark.parametrize("ks,options", [((8, 4), Options()), ((4, 3, 2), EVERYTHING)], ids=["week13", "everything"])
def test_later_payments_do_not_change_a_score(stream, ks, options):
    # the scored payment's neighbourhood is fixed by what came before it, so
    # appending payments after it cannot move its score
    import dataclasses

    s = stream
    model = TemporalGNN(s.cardinality, dim=16, ks=ks, options=options)
    at = np.array([3000])
    before = predict(model, s, Sampler(s, 10**9, ks=ks), at)
    # rewire everything after it onto the payment's own two accounts
    src, dst = s.src.copy(), s.dst.copy()
    src[3001:], dst[3001:] = s.src[3000], s.dst[3000]
    changed = dataclasses.replace(s, src=src, dst=dst)
    after = predict(model, changed, Sampler(changed, 10**9, ks=ks), at)
    # and the change is real: a payment after it does see the difference
    later = np.array([3500])
    assert predict(model, s, Sampler(s, 10**9, ks=ks), later) != pytest.approx(
        predict(model, changed, Sampler(changed, 10**9, ks=ks), later))
    assert before == pytest.approx(after, abs=1e-7)


def test_training_learns_something(tmp_path):
    path = write_sample(tmp_path / "t.csv", rows=8000, positive_rate=0.03, seed=4)
    s = build_stream(read_raw_csv(path))
    sampler = Sampler(s, 4 * 24 * 3600)
    model, _ = fit(s, sampler, seed=0, negatives=10, epochs=3, patience=3, log=lambda _: None)
    test = np.arange(s.test.start, s.test.stop)
    p = predict(model, s, sampler, test)
    from sklearn.metrics import average_precision_score

    assert average_precision_score(s.y[test], p) > 3 * s.y[test].mean()


def test_export_round_trip(graph_stream, tmp_path):
    from detektive_ml.gnn.export import export, load, read_safetensors

    s = graph_stream
    model = TemporalGNN(s.cardinality, dim=16, options=Options(ports=True, directional=True, edge_update=True,
                                                               graph="own"), graph_width=3)
    export(model, s, 10**9, 0.5, tmp_path)
    again = load(tmp_path, s.cardinality)
    sampler = Sampler(s, 10**9)
    at = np.arange(3000, 3050)
    assert np.array_equal(predict(model, s, sampler, at), predict(again, s, sampler, at))
    weights = read_safetensors(tmp_path / "network.safetensors")
    assert set(weights) == set(model.state_dict())
    import json

    card = json.loads((tmp_path / "network.json").read_text())
    assert card["graph"]["names"] == ["fan", "cycles", "ratio"] and card["vocab"]["hour"][0] == "0"
