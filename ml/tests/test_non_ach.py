import json

import numpy as np
import pytest

from detektive_ml.models.export_shadow import convert
from detektive_ml.models.non_ach import cohort, feature_indices, report, run


def test_routing_excludes_unknown_and_ach_and_preserves_row_alignment(tmp_path):
    names = ["payment_format", "a", "src_out_same_method", "ring_one_format",
             "dst_in_same_method", "b"]
    cols = feature_indices(names)
    assert cols == [1, 5]
    x = np.arange(30, dtype=np.float32).reshape(5, 6)
    x[:, 0] = [2, 0, -1, 3, 1]
    np.save(tmp_path / "x.npy", x)
    np.savez(tmp_path / "index.npz", y=[0, 1, 1, 0, 1], ids=[5, 8, 1, 3, 4], days=[0, 0, 1, 1, 2])
    data = cohort(tmp_path, {"features": names}, 1, 5, cols)
    np.testing.assert_array_equal(data[0], x[3:, cols])
    for actual, expected in zip(data[1:], [[0, 1], [3, 4], [1, 2], [3, 1]]):
        np.testing.assert_array_equal(actual, expected)
    result = report(data, np.array([0.2, 0.4]), 0.4)
    assert result["tp"] == 1 and result["fp"] == 0
    assert result["by_format_code"]["1"]["hits"] == 1
    assert result["budget"]["5"] == {"reviews": 2, "hits": 1}


def test_rejects_reused_transfer_source(tmp_path):
    for name, transfer in [("hi", False), ("li", True)]:
        root = tmp_path / name
        root.mkdir()
        meta = {"features": ["a"], "transfer": transfer, "raw_sha256": "same"}
        (root / "matrix.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="independent"):
        run(tmp_path / "hi", tmp_path / "li", tmp_path / "out")


def test_export_checks_weights_before_parsing(tmp_path):
    path = tmp_path / "model.txt"
    path.write_text("changed")
    with pytest.raises(ValueError, match="differ from lock"):
        convert(path, "wrong", [], None, 0.5, tmp_path / "model.onnx")
