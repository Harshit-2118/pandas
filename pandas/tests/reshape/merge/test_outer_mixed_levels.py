import pandas as pd
import pytest


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_outer_preserves_unmatched_key(reverse, swap):
    left = pd.DataFrame({"v": [10, 20]}, index=pd.Index(["b", "c"], name="key"))
    idx = pd.MultiIndex.from_tuples([("a", 1), ("b", 2), ("b", 3)], names=["key", "i"])
    right = pd.DataFrame({"w": [1, 2, 3]}, index=idx.swaplevel() if swap else idx)
    a, b = (right, left) if reverse else (left, right)
    got = a.join(b, how="outer")
    expected = a.reset_index().merge(b.reset_index(), on="key", how="outer")
    expected = expected.set_index(right.index.names)
    pd.testing.assert_frame_equal(got.reset_index(), expected.reset_index())


def test_empty_multiindex():
    idx = pd.MultiIndex.from_arrays([[], []], names=["key", "i"])
    result = pd.Index(["a"], name="key").join(idx, how="outer")
    assert len(result) == 1
    assert result[0][0] == "a"
    assert pd.isna(result[0][1])
