import pandas as pd
import pytest


@pytest.mark.parametrize("start", ["1901-01-01", "1901-03-15", "1901-04-01"])
def test_quarter_start_anchor(start):
    days = pd.date_range(start, "1902-12-31", freq="D")
    s = pd.Series(1, index=days)
    result = s.groupby(pd.Grouper(freq="2QS-OCT")).sum()
    expected = pd.date_range("1900-10-01" if start < "1901-04-01" else "1901-04-01",
                             "1902-10-01", freq="6MS")
    assert result.index.tolist() == expected.tolist()
    assert result.sum() == len(s)


def test_single_quarter():
    s = pd.Series([1], index=pd.DatetimeIndex(["2021-02-10"]))
    assert s.resample("QS-OCT").sum().index[0] == pd.Timestamp("2021-01-01")
