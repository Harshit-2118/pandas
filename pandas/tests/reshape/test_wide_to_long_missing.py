import pandas as pd
import pytest


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_missing_identifier(missing):
    df = pd.DataFrame({"id": ["a", missing, "c"], "extra": [7, 8, 9],
                       "A_1": [1, 2, 3], "A_2": [4, 5, 6]})
    out = pd.wide_to_long(df, "A", i="id", j="year", sep="_").reset_index()
    assert len(out) == 6
    rows = out[out.id.isna()]
    assert rows.A.tolist() == [2, 5]
    assert rows.extra.tolist() == [8, 8]
    assert rows.year.tolist() == [1, 2]


def test_duplicate_missing_identifiers():
    df = pd.DataFrame({"id": [None, None], "A1": [1, 2]})
    with pytest.raises(ValueError, match="uniquely"):
        pd.wide_to_long(df, "A", i="id", j="year")
