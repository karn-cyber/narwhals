from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import narwhals as nw
from tests.expr_and_series.map.get_test import int_data, map_frame
from tests.utils import assert_equal_data

if TYPE_CHECKING:
    from tests.utils import Constructor, ConstructorEager

# A key with a null value is still present; a null map has no keys to check.
data = [{"x": 1, "y": 2}, {"x": None}, {"y": 3}, {}, None]
expected = {"a": [True, True, False, False, None]}


def test_contains_key_expr(
    request: pytest.FixtureRequest, constructor: Constructor
) -> None:
    df = nw.from_native(map_frame(request, constructor, data))
    result = df.select(nw.col("a").map.contains_key("x"))
    assert_equal_data(result, expected)
    assert result.collect_schema()["a"] == nw.Boolean


def test_contains_key_series(
    request: pytest.FixtureRequest, constructor_eager: ConstructorEager
) -> None:
    df = nw.from_native(map_frame(request, constructor_eager, data), eager_only=True)
    result = df["a"].map.contains_key("x")
    assert_equal_data({"a": result}, expected)
    assert result.name == "a"
    assert result.dtype == nw.Boolean


def test_contains_key_int_key(
    request: pytest.FixtureRequest, constructor: Constructor
) -> None:
    df = nw.from_native(map_frame(request, constructor, int_data))
    result = df.select(
        x=nw.col("a").map.contains_key(10), y=nw.col("a").map.contains_key(20)
    )
    assert_equal_data(
        result, {"x": [True, False, False, None], "y": [True, True, False, None]}
    )


def test_contains_key_missing_key(
    request: pytest.FixtureRequest, constructor: Constructor
) -> None:
    df = nw.from_native(map_frame(request, constructor, data))
    result = df.select(nw.col("a").map.contains_key("z"))
    assert_equal_data(result, {"a": [False, False, False, False, None]})


def test_contains_key_null_key(
    request: pytest.FixtureRequest, constructor: Constructor
) -> None:
    # Map keys can't be null, so Polars returns false for every non-null map.
    df = nw.from_native(map_frame(request, constructor, data))
    result = df.select(nw.col("a").map.contains_key(None))
    assert_equal_data(result, {"a": [False, False, False, False, None]})


@pytest.mark.parametrize("values", [[[1, 2]], ["ab"]], ids=["list", "string"])
def test_contains_key_non_map(constructor: Constructor, values: list[Any]) -> None:
    df = nw.from_native(constructor({"a": values}))
    with pytest.raises(Exception):  # noqa: B017, PT011
        df.lazy().select(nw.col("a").map.contains_key(1)).collect()


def test_contains_key_arrow_sliced_chunks() -> None:
    pa = pytest.importorskip("pyarrow")
    maps = pa.array(
        [[("x", 0)], [("y", 1), ("x", 2)], [("y", None)]],
        type=pa.map_(pa.string(), pa.int64()),
    )
    validity = pa.array([0, None, 0], type=pa.int32()).buffers()[0]
    # The null map still spans entries holding "x" in the offsets buffer.
    masked = pa.Array.from_buffers(
        maps.type,
        len(maps),
        [validity, maps.buffers()[1]],
        null_count=1,
        children=[maps.values],
    )
    chunks = pa.chunked_array([maps.slice(1), masked.slice(1), maps.slice(2, 0)])
    series = nw.from_native(chunks, series_only=True)
    result = series.map.contains_key("x").to_native()

    assert result.to_pylist() == [True, False, None, False]
    assert result.type == pa.bool_()


def test_contains_key_arrow_zero_chunks() -> None:
    pa = pytest.importorskip("pyarrow")
    chunks = pa.chunked_array([], type=pa.map_(pa.string(), pa.int64()))
    series = nw.from_native(chunks, series_only=True)
    result = series.map.contains_key("x").to_native()

    assert len(result) == 0
    assert result.type == pa.bool_()
