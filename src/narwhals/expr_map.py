from __future__ import annotations

from typing import TYPE_CHECKING, Generic, TypeVar

from narwhals._expression_parsing import ExprKind, ExprNode

if TYPE_CHECKING:
    from narwhals.expr import Expr
    from narwhals.typing import NonNestedLiteral

ExprT = TypeVar("ExprT", bound="Expr")


class ExprMapNamespace(Generic[ExprT]):
    def __init__(self, expr: ExprT) -> None:
        self._expr = expr

    def contains_key(self, key: NonNestedLiteral) -> ExprT:
        """Return whether each map holds `key`.

        A key with a null value still counts. Null maps return null.

        Arguments:
            key: Key to look up. Its type should match the map's key type.

        Examples:
            >>> import polars as pl
            >>> import narwhals as nw
            >>> df_native = pl.DataFrame(
            ...     {
            ...         "a": pl.Series(
            ...             [{"x": 1, "y": 2}, {"x": None}, {"y": 3}, None],
            ...             dtype=pl.Map(pl.String, pl.Int64),
            ...         )
            ...     }
            ... )
            >>> df = nw.from_native(df_native)
            >>> df.with_columns(a_has_x=nw.col("a").map.contains_key("x"))
            ┌──────────────────────────────┐
            |      Narwhals DataFrame      |
            |------------------------------|
            |shape: (4, 2)                 |
            |┌──────────────────┬─────────┐|
            |│ a                ┆ a_has_x │|
            |│ ---              ┆ ---     │|
            |│ map[str, i64]    ┆ bool    │|
            |╞══════════════════╪═════════╡|
            |│ {"x": 1, "y": 2} ┆ true    │|
            |│ {"x": null}      ┆ true    │|
            |│ {"y": 3}         ┆ false   │|
            |│ null             ┆ null    │|
            |└──────────────────┴─────────┘|
            └──────────────────────────────┘
        """
        return self._expr._append_node(
            ExprNode(ExprKind.ELEMENTWISE, "map.contains_key", key=key)
        )

    def get(self, key: NonNestedLiteral) -> ExprT:
        """Return the value for `key` in each map.

        The result is null where the map is null or does not contain `key`.

        Arguments:
            key: Key to look up. Its type should match the map's key type.

        Examples:
            >>> import polars as pl
            >>> import narwhals as nw
            >>> df_native = pl.DataFrame(
            ...     {
            ...         "a": pl.Series(
            ...             [{"x": 1, "y": 2}, {"y": 3}, None],
            ...             dtype=pl.Map(pl.String, pl.Int64),
            ...         )
            ...     }
            ... )
            >>> df = nw.from_native(df_native)
            >>> df.with_columns(a_x=nw.col("a").map.get("x"))
            ┌───────────────────────────┐
            |    Narwhals DataFrame     |
            |---------------------------|
            |shape: (3, 2)              |
            |┌──────────────────┬──────┐|
            |│ a                ┆ a_x  │|
            |│ ---              ┆ ---  │|
            |│ map[str, i64]    ┆ i64  │|
            |╞══════════════════╪══════╡|
            |│ {"x": 1, "y": 2} ┆ 1    │|
            |│ {"y": 3}         ┆ null │|
            |│ null             ┆ null │|
            |└──────────────────┴──────┘|
            └───────────────────────────┘
        """
        return self._expr._append_node(ExprNode(ExprKind.ELEMENTWISE, "map.get", key=key))

    def len(self) -> ExprT:
        """Return the number of entries in each map.

        Entries with null values are counted. Null maps return null.

        Examples:
            >>> import polars as pl
            >>> import narwhals as nw
            >>> df_native = pl.DataFrame(
            ...     {
            ...         "a": pl.Series(
            ...             [{"x": 1, "y": 2}, {"x": None}, {}, None],
            ...             dtype=pl.Map(pl.String, pl.Int64),
            ...         )
            ...     }
            ... )
            >>> df = nw.from_native(df_native)
            >>> df.with_columns(a_len=nw.col("a").map.len())
            ┌────────────────────────────┐
            |     Narwhals DataFrame     |
            |----------------------------|
            |shape: (4, 2)               |
            |┌──────────────────┬───────┐|
            |│ a                ┆ a_len │|
            |│ ---              ┆ ---   │|
            |│ map[str, i64]    ┆ u32   │|
            |╞══════════════════╪═══════╡|
            |│ {"x": 1, "y": 2} ┆ 2     │|
            |│ {"x": null}      ┆ 1     │|
            |│ {}               ┆ 0     │|
            |│ null             ┆ null  │|
            |└──────────────────┴───────┘|
            └────────────────────────────┘
        """
        return self._expr._append_node(ExprNode(ExprKind.ELEMENTWISE, "map.len"))
