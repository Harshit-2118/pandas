import pandas as pd
import pytest


@pytest.mark.parametrize("freq", ["24h", "2M", "3D"])
def test_same_frequency_array(freq):
    idx = pd.PeriodIndex(["2020-01-01", None], freq=freq)
    pd.testing.assert_index_equal(idx.asfreq(freq), idx)


@pytest.mark.parametrize("freq", ["24h", "2M", "3D"])
def test_same_frequency_scalar(freq):
    p = pd.Period("2020-01-01", freq=freq)
    assert p.asfreq(p.freq) == p


def test_different_frequency_end():
    p = pd.Period("2020-01-01", freq="24h")
    assert p.asfreq("h").hour == 23
