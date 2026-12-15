import pandas as pd
import pytest


@pytest.mark.parametrize("value", [23, None])
@pytest.mark.parametrize("size", [0, 3])
def test_assign_arrow_scalar(value, size):
    pa = pytest.importorskip("pyarrow")
    df = pd.DataFrame({"a": pd.array(range(size), dtype="int64[pyarrow]")})
    df["b"] = pa.scalar(value, type=pa.int16())
    expected = pd.Series([value] * size, dtype="int16[pyarrow]", name="b")
    pd.testing.assert_series_equal(df.b, expected)


def test_ordinary_scalar():
    df = pd.DataFrame(index=[1, 2])
    df["a"] = 23
    assert df.a.dtype == "int64"
