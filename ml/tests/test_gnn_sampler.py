import numpy as np
import pytest

from detektive_ml.data import read_raw_csv
from detektive_ml.gnn.data import build_stream
from detektive_ml.gnn.sampler import Sampler, ports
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
    sampler = Sampler(s, window, ks=(4, 3, 2))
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
        assert b.hops[0][row].tolist() == expected
        for d in range(4):
            for j, e in enumerate(b.hops[0][row, d]):
                if e < 0:
                    assert (b.hops[1][row, d, j] == -1).all()
                    assert not b.egos[0][row, d, j]
                    continue
                w = s.dst[e] if d in (1, 3) else s.src[e]
                assert b.egos[0][row, d, j] == (w == (v if d < 2 else u))
                assert b.hops[1][row, d, j, 0].tolist() == last_k(s, w, s.dst, i, oldest, 3)
                assert b.hops[1][row, d, j, 1].tolist() == last_k(s, w, s.src, i, oldest, 3)
                for side, column in ((0, s.dst), (1, s.src)):
                    for m, e2 in enumerate(b.hops[1][row, d, j, side]):
                        if e2 < 0:
                            assert (b.hops[2][row, d, j, side, m] == -1).all()
                            continue
                        z = s.dst[e2] if side == 1 else s.src[e2]
                        assert b.egos[1][row, d, j, side, m].tolist() == [z == u, z == v]
                        assert b.hops[2][row, d, j, side, m, 0].tolist() == last_k(s, z, s.dst, i, oldest, 2)
                        assert b.hops[2][row, d, j, side, m, 1].tolist() == last_k(s, z, s.src, i, oldest, 2)


def test_nothing_from_the_future(stream):
    s = stream
    sampler = Sampler(s, 10**9, ks=(8, 8, 3))
    targets = np.arange(0, s.n, 7)
    b = sampler.sample(targets)
    t = targets[:, None, None]
    assert ((b.hops[0] < t) | (b.hops[0] == -1)).all()
    assert ((b.hops[1] < targets[:, None, None, None, None]) | (b.hops[1] == -1)).all()
    deep = targets[(slice(None),) + (None,) * 6]
    assert ((b.hops[2] < deep) | (b.hops[2] == -1)).all()
    # the very first payment has no history at all
    assert (sampler.sample(np.array([0])).hops[0] == -1).all()


def test_rings_are_marked(stream):
    s = stream
    sampler = Sampler(s, 10**9, ks=(10, 10, 4))
    b = sampler.sample(np.arange(s.n))
    # back and forth: V paid U earlier (out of V, ego) <=> into U from V
    assert b.egos[0][:, 3].any(), "V had paid U before"
    # ring of three: out of V to W, and W out to U
    assert b.egos[1][:, 3, :, 1, :, 0].any()
    # ring of four: out of V to W, W out to Z, and Z out to U
    assert b.egos[2][:, 3, :, 1, :, 1, :, 0].any()


def test_ports_brute_force():
    rng = np.random.default_rng(3)
    far = rng.integers(0, 4, size=(500, 6))
    far[rng.random(far.shape) < 0.2] = -1
    got = ports(far)
    for row, out in zip(far, got):
        seen: list[int] = []
        for f, p in zip(row, out):
            if f < 0:
                assert p == 0
                continue
            if f not in seen:
                seen.append(f)
            assert p == seen.index(f)


def test_ports_mark_repeat_counterparties(stream):
    b = Sampler(stream, 10**9, ks=(8, 4)).sample(np.arange(stream.n))
    far_ports = b.ports[0][b.hops[0] >= 0]
    # few accounts, so lists repeat counterparties: some ports repeat within a list
    assert far_ports.max() < 8 and (far_ports > 0).any()
    assert b.ports[1].shape == b.hops[1].shape
