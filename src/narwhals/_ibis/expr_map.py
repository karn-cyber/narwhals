from __future__ import annotations

from typing import TYPE_CHECKING

import ibis
import ibis.expr.types as ir

from narwhals._compliant import LazyExprNamespace
from narwhals._compliant.any_namespace import MapNamespace
from narwhals._ibis.utils import lit

if TYPE_CHECKING:
    from narwhals._ibis.expr import IbisExpr
    from narwhals.typing import NonNestedLiteral


class IbisExprMapNamespace(LazyExprNamespace["IbisExpr"], MapNamespace["IbisExpr"]):
    def get(self, key: NonNestedLiteral) -> IbisExpr:
        def func(expr: ir.MapColumn) -> ir.Value:
            return expr.get(lit(key))

        return self.compliant._with_callable(func)

    def len(self) -> IbisExpr:
        def func(expr: ir.Value) -> ir.Value:
            # `length()` would also count arrays and strings.
            if not isinstance(expr, ir.MapValue):
                msg = f"`map.len()` requires a Map expression, found {expr.type()}."
                raise TypeError(msg)
            return expr.length().cast("uint32")

        return self.compliant._with_callable(func)

    def contains_key(self, key: NonNestedLiteral) -> IbisExpr:
        def func(expr: ir.Value) -> ir.Value:
            # `contains()` would also search arrays and strings.
            if not isinstance(expr, ir.MapValue):
                msg = f"`map.contains_key()` requires a Map expression, found {expr.type()}."
                raise TypeError(msg)
            if key is None:
                # `contains()` returns null for a null key; Polars returns false.
                return ibis.cases((expr.notnull(), lit(False)))
            # Ibis annotates `key` as int or str, but it accepts any key type.
            return expr.contains(lit(key))  # pyright: ignore[reportArgumentType]

        return self.compliant._with_callable(func)
