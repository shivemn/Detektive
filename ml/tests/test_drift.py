import numpy as np
import pytest

from detektive_ml.models.drift import (
    assign,
    cdf_at,
    compare,
    edges_of,
    ks,
    psi,
    reference,
    shares,
)


def test_bins_are_right_closed_and_use_real_values():
    values = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    e = edges_of(values)
    assert set(e) <= set(values), "edges are values that occur"
    # a value equal to an edge belongs to the bin it closes
    assert assign(np.array([e[0]]), e)[0] == 0
    assert assign(np.array([e[0] + 1e-9]), e)[0] == 1
    assert assign(np.array([1e9]), e)[0] == len(e)
    assert shares(values, e).sum() == pytest.approx(1.0)


def test_few_distinct_values_give_few_bins():
    flags = np.array([0.0] * 90 + [1.0] * 10)
    e = edges_of(flags)
    assert list(e) == [0.0]
    assert list(shares(flags, e)) == [0.9, 0.1]
    assert len(edges_of(np.array([np.nan]))) == 0
    # a missing value goes in the last bin
    assert list(shares(np.array([np.nan, 0.0]), e)) == [0.5, 0.5]


def test_psi():
    r = np.array([0.25, 0.25, 0.5])
    assert psi(r, r) == 0
    live = np.array([0.5, 0.25, 0.25])
    expected = (0.5 - 0.25) * np.log(2) + (0.25 - 0.5) * np.log(0.5)
    assert psi(r, live) == pytest.approx(expected)
    # an empty bin is floored, not infinite
    assert np.isfinite(psi(r, np.array([0.0, 0.5, 0.5])))


def test_ks():
    assert ks(np.array([0.1, 0.5, 0.9]), np.array([0.1, 0.5, 0.9])) == 0
    assert ks(np.array([0.1, 0.5, 0.9]), np.array([0.3, 0.6, 0.9])) == pytest.approx(0.2)
    assert ks(np.array([]), np.array([])) == 0
    values = np.arange(1, 101, dtype=float)
    assert list(cdf_at(values, np.array([10.0, 50.0]))) == pytest.approx([0.1, 0.5])


def test_a_shift_shows_and_the_rest_does_not():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 2)).astype(np.float32)
    s = rng.random(20000)
    ref = reference(X[:10000], ["same", "moves"], s[:10000], "validation")
    later = X[10000:].copy()
    later[:, 1] += 1.0
    c = compare(ref, later, s[10000:])
    assert c["features"]["same"] < 0.02
    assert c["features"]["moves"] > 0.25
    assert c["score_psi"] < 0.02 and c["score_ks"] < 0.03
    shifted = compare(ref, X[10000:], np.sqrt(s[10000:]))
    assert shifted["score_ks"] > 0.2
