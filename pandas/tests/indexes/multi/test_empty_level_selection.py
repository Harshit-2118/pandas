import pandas as pd
import pytest


@pytest.mark.parametrize("key", [([], [3]), ([4], []), ([4], pd.Index([]))])
def test_empty_selection(key):
    df = pd.DataFrame({"v": [1, 2]}, index=pd.MultiIndex.from_tuples([(1, 1), (2, 2)]))
    pd.testing.assert_frame_equal(df.loc[key, :], df.iloc[:0])


def test_missing_without_empty():
    idx = pd.MultiIndex.from_tuples([(1, 1), (2, 2)])
    with pytest.raises(KeyError):
        idx.get_locs(([4], [1]))
