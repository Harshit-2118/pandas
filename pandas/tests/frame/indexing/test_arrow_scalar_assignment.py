import pytest

import pandas as pd
import pandas._testing as tm


@pytest.mark.parametrize("size", [0, 3])
@pytest.mark.parametrize("value", [23, None, [1, 2], {"key": 1}, "text"])
def test_assign_arrow_scalar(value, size):
    # GH 52056
    pa = pytest.importorskip("pyarrow")
    scalar = pa.scalar(value, type=pa.int16() if value in (23, None) else None)
    df = pd.DataFrame({"a": pd.array(range(size), dtype="int64[pyarrow]")})
    df["b"] = scalar
    expected = pd.Series([value] * size, dtype=pd.ArrowDtype(scalar.type), name="b")
    tm.assert_series_equal(df["b"], expected)


def test_insert_arrow_scalar():
    # GH 52056
    pa = pytest.importorskip("pyarrow")
    df = pd.DataFrame(index=[4, 1])
    df.insert(0, "a", pa.scalar(23, type=pa.int16()))
    expected = pd.Series([23, 23], dtype="int16[pyarrow]", index=df.index, name="a")
    tm.assert_series_equal(df["a"], expected)


def test_ordinary_scalar():
    df = pd.DataFrame(index=[1, 2])
    df["a"] = 23
    assert df["a"].dtype == "int64"


def test_empty_frame_arrow_union_scalar():
    # GH 52056
    pa = pytest.importorskip("pyarrow")
    scalar = pa.UnionArray.from_dense(
        pa.array([0], type=pa.int8()),
        pa.array([0], type=pa.int32()),
        [pa.array([1])],
    )[0]
    df = pd.DataFrame()
    df["col"] = scalar
    assert df.empty
    assert df["col"].dtype == pd.ArrowDtype(scalar.type)
