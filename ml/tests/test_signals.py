import json
import struct

import numpy as np
import pytest

from detektive_ml.case_review import export_queue, group, measure, queue
from detektive_ml.models.augment_history import joined
from detektive_ml.models.signals import read, split


def sample():
    return np.array([(0, 0, 1, 2, 0, 0), (100, 1, 2, 3, 1, 1), (500, 2, 4, 5, 0, 0),
                     (600, 3, 3, 4, 1, 0), (4201, 4, 4, 6, 0, 0), (86399, 5, 7, 7, 0, 0),
                     (86400, 6, 7, 8, 1, 0)],
                    dtype=[(name, "i8") for name in ("ts", "tx", "src", "dst", "y", "ach")])


def test_transitive_grouping_gap_and_day_boundary():
    rows = sample()
    assert group(rows, [6, 3, 4, 1, 0, 5, 2]) == [[0, 1, 2, 3], [4], [5], [6]]
    assert group(rows, [0, 2, 3]) == [[0], [2, 3]]
    with pytest.raises(ValueError):
        group(rows, [1, 1])


def test_budget_labels_attempts_and_export(tmp_path):
    rows = sample()
    scores = np.array([0.8, 0.9, 0.8, 0.7, 0.7, 0.7, 0.6])
    cases = queue(rows, scores, 4)
    assert cases == [[0, 1, 2, 3], [6]]
    stats = measure(rows, cases, np.array([0, 1, 0, 2, 0, 0, 1]))
    assert stats["reached"] == 2 and stats["merged_attempt_cases"] == 1
    assert stats["repeat_attempt_links"] == 1
    assert stats["payments"] == 5 and stats["positive_cases"] == 2
    assert stats["non_ach_hits"] == 2
    rows["y"] = 0
    assert queue(rows, scores, 4) == cases
    dest = tmp_path / "queue.jsonl"
    export_queue(dest, rows, cases, scores)
    first = json.loads(dest.read_text().splitlines()[0])
    assert first["score"] == 0.9
    assert set(first["payments"][0]) == {"tx_id", "time", "src", "dst", "score"}


def test_split_preserves_ties_and_rejects_regression():
    rows = np.repeat(sample(), 2)
    rows["tx"] = np.arange(len(rows))
    a, b, c = split(rows)
    assert a % 2 == b % 2 == 0 and c == len(rows)
    rows["ts"][2] = -1
    with pytest.raises(ValueError):
        split(rows)
    with pytest.raises(ValueError):
        queue(rows, np.full(len(rows), np.nan))


def test_binary_schema_and_join_rejects_label_or_id_drift(tmp_path):
    root = tmp_path / "signals" / "hi"
    root.mkdir(parents=True)
    names = ["self_transfer", "cross_currency"] + [f"feature_{i}" for i in range(24)]
    (root / "features.json").write_text(json.dumps(dict(
        rows=10, version=1, behaviour=names[:16], temporal=names[16:])))
    with (root / "events.bin").open("wb") as stream:
        for i in range(10):
            stream.write(struct.pack("<qIIIBB26f", 100*i, i, i+1, i+2, i%2, 0, *range(26)))
    rows, _ = read(root)
    assert rows[3]["src"] == 4 and rows[3]["x"][25] == 25
    cache = tmp_path / "cache" / "hi"
    cache.mkdir(parents=True)
    meta = dict(transfer=False, features=["self_transfer", "cross_currency"])
    (cache / "matrix.json").write_text(json.dumps(meta))
    np.save(cache / "x.npy", np.zeros((10, 2)))
    args = (root.parent, cache.parent, "hi", dict(matrix=meta))
    for key in ("valid", "ids", "y", "tail"):
        values = dict(ids=np.arange(10), y=np.arange(10) % 2, tail=np.zeros(2, dtype=bool))
        if key == "valid":
            np.savez(cache / "index.npz", **values)
            result = joined(*args)
            assert result[2] == names and result[-1] == list(range(2, 26))
        else:
            values[key][0] = 1
            np.savez(cache / "index.npz", **values)
            with pytest.raises(ValueError, match="unmatched"):
                joined(*args)
