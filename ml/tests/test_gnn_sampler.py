import numpy as np
import pytest

from detektive_ml.data import read_raw_csv
from detektive_ml.gnn.data import build_stream
from detektive_ml.gnn.sampler import Sampler
from detektive_ml.synthetic import write_sample


@pytest.fixture(scope="module")
def stream(tmp_path_factory):
    path = tmp_path_factory.mktemp("gnn") / "s.csv"
    # few accounts, so neighbourhoods are full and rings are common
    write_sample(path, rows=3000, accounts=40, banks=2, seed=5)
    return build_stream(read_raw_csv(path))


def last_k(s, account, column, before, oldest, k):
    """Brute force: positions where `column` is the account, earlier than
    `before`, no older than `oldest`; the last k, oldest first."""
    pos = [j for j in range(before) if column[j] == account and s.ts[j] >= oldest]
    pos = pos[-k:]
    return [-1] * (k - len(pos)) + pos


def test_hops_are_the_last_payments_before_the_target(stream):
    s = stream
    window = 6 * 3600
    sampler = Sampler(s, window, k1=4, k2=3)
    rng = np.random.default_rng(0)
    targets = rng.choice(np.arange(100, s.n), 60, replace=False)
    b = sampler.sample(targets)
    for row, i in enumerate(targets):
        u, v, oldest = s.src[i], s.dst[i], s.ts[i] - window
        expected = [
            last_k(s, u, s.dst, i, oldest, 4),  # into U
            last_k(s, u, s.src, i, oldest, 4),  # out of U
            last_k(s, v, s.dst, i, oldest, 4),  # into V
            last_k(s, v, s.src, i, oldest, 4),  # out of V
        ]
        assert b.hop1[row].tolist() == expected
        for d in range(4):
            for j, e in enumerate(b.hop1[row, d]):
                if e < 0:
                    assert (b.hop2[row, d, j] == -1).all()
                    assert not b.hop1_ego[row, d, j]
                    continue
                w = s.dst[e] if d in (1, 3) else s.src[e]
                assert b.hop1_ego[row, d, j] == (w == (v if d < 2 else u))
                assert b.hop2[row, d, j, 0].tolist() == last_k(s, w, s.dst, i, oldest, 3)
                assert b.hop2[row, d, j, 1].tolist() == last_k(s, w, s.src, i, oldest, 3)


def test_nothing_from_the_future(stream):
    s = stream
    sampler = Sampler(s, 10**9, k1=8, k2=8)
    targets = np.arange(0, s.n, 7)
    b = sampler.sample(targets)
    t = targets[:, None, None]
    assert ((b.hop1 < t) | (b.hop1 == -1)).all()
    assert ((b.hop2 < targets[:, None, None, None, None]) | (b.hop2 == -1)).all()
    # the very first payment has no history at all
    assert (sampler.sample(np.array([0])).hop1 == -1).all()


def test_rings_are_marked(stream):
    s = stream
    sampler = Sampler(s, 10**9, k1=10, k2=10)
    b = sampler.sample(np.arange(s.n))
    # back and forth: V paid U earlier (out of V, ego) <=> into U from V
    assert b.hop1_ego[:, 3].any(), "V had paid U before"
    # ring of three: out of V to W, and W out to U
    assert b.hop2_ego[:, 3, :, 1, :, 0].any()
