import numpy as np
import polars as pl
import pytest

from detektive_ml.data import read_raw_csv
from detektive_ml.models.blend import blend, choose_weight, logit, periods, scores_for
from detektive_ml.synthetic import write_sample


def test_logit_inverts_the_sigmoid():
    z = np.array([-25.0, -2.0, 0.0, 3.5, 25.0])
    assert np.allclose(logit(1 / (1 + np.exp(-z))), z, atol=1e-4)


def test_the_weight_goes_to_whichever_model_knows():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    knows = y * 4.0 + rng.normal(size=y.size)
    noise = rng.normal(size=y.size)
    assert choose_weight(y, knows, noise)[0] == 1.0
    assert choose_weight(y, noise, knows)[0] == 0.0
    # two models that each know a different half of the laundering do best together
    half = rng.random(y.size) < 0.5
    a = np.where(half, y * 4.0, 0) + rng.normal(size=y.size)
    b = np.where(~half, y * 4.0, 0) + rng.normal(size=y.size)
    w, curve = choose_weight(y, a, b)
    assert 0.2 < w < 0.8 and curve[w] > max(curve[0.0], curve[1.0])


def test_equal_models_keep_the_trees():
    y = np.array([0, 1, 0, 1, 0])
    same = np.array([0.1, 0.9, 0.2, 0.8, 0.3])
    assert choose_weight(y, same, same)[0] == 0.0


def test_blend_end_to_end(tmp_path):
    df = read_raw_csv(write_sample(tmp_path / "s.csv", rows=6000, positive_rate=0.05, seed=4))
    val, test, tail, _ = periods(df)
    assert val.height and test.height and len(set(val["tx_id"]) & set(test["tx_id"])) == 0
    rng = np.random.default_rng(1)
    both = pl.concat([val, test])
    y = both["is_laundering"].to_numpy()
    good = 1 / (1 + np.exp(-(y * 3 + rng.normal(size=y.size))))
    poor = rng.random(y.size)
    pl.DataFrame({"tx_id": both["tx_id"], "score": good}).write_csv(tmp_path / "net.csv")
    pl.DataFrame({"tx_id": both["tx_id"], "score": poor}).write_csv(tmp_path / "trees.csv")
    y_val, y_test = val["is_laundering"].to_numpy(), test["is_laundering"].to_numpy()
    w, val_ap, full, _ = blend(y_val, scores_for(tmp_path / "net.csv", val), scores_for(tmp_path / "trees.csv", val),
                       y_test, scores_for(tmp_path / "net.csv", test), scores_for(tmp_path / "trees.csv", test), tail)
    assert w >= 0.8 and full.pr_auc > 0.5 and val_ap > 0.5
    pl.DataFrame({"tx_id": val["tx_id"], "score": poor[: val.height]}).write_csv(tmp_path / "short.csv")
    with pytest.raises(ValueError, match="no score"):
        scores_for(tmp_path / "short.csv", test)
