import pytest

import pandas as pd
import pandas._testing as tm


@pytest.mark.parametrize("dtype", ["string", "Int64", "category", "float64"])
def test_missing_identifier_order(dtype):
    # GH 31976
    ids = pd.Series([2, None, 1], dtype=dtype)
    df = pd.DataFrame(
        {"id": ids, "extra": [7, 8, 9], "A_1": [1, 2, 3], "A_2": [4, 5, 6]}
    )
    result = pd.wide_to_long(df, "A", i="id", j="year", sep="_")
    expected = pd.DataFrame(
        {
            "id": pd.concat([ids, ids], ignore_index=True),
            "year": [1, 1, 1, 2, 2, 2],
            "extra": [7, 8, 9, 7, 8, 9],
            "A": [1, 2, 3, 4, 5, 6],
        }
    ).set_index(["id", "year"])
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_multiple_stubs_missing_identifier(missing):
    # GH 31976
    df = pd.DataFrame(
        {
            "id": pd.Series(["a", missing], dtype=object),
            "extra": [7, 8],
            "A1": [1, 2],
            "B1": [3, 4],
        }
    )
    result = pd.wide_to_long(df, ["A", "B"], i="id", j="year")
    expected = pd.DataFrame(
        {"id": ["a", None], "year": [1, 1], "extra": [7, 8], "A": [1, 2], "B": [3, 4]}
    ).set_index(["id", "year"])
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_duplicate_missing_identifiers(missing):
    # GH 31976
    df = pd.DataFrame({"id": pd.Series([None, missing], dtype=object), "A1": [1, 2]})
    with pytest.raises(ValueError, match="uniquely"):
        pd.wide_to_long(df, "A", i="id", j="year")


def test_missing_identifier_large_object_integer():
    # GH 31976
    df = pd.DataFrame(
        {
            "id": pd.Series([2**53 + 1, None, 1], dtype=object),
            "extra": [31, 32, 33],
            "A1": [1, 2, 3],
            "A2": [4, 5, 6],
        }
    )
    result = pd.wide_to_long(df, "A", i="id", j="year")
    assert result["extra"].tolist() == [31, 32, 33, 31, 32, 33]
    assert result.index[0][0] == 2**53 + 1
