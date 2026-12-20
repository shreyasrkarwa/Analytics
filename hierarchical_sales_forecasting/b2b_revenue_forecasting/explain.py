"""
Explain constraint-induced deltas (BFR-25): a baseline -> final bridge
per node, every cent attributed to a cause.
"""
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting.uplift import _is_node_frame


def _cause_of(row: Dict[str, Any]) -> str:
    if row.get("cause"):
        return str(row["cause"])
    origin, ref, cb = row.get("origin"), row.get("ref"), row.get("caused_by")
    if origin == "user":
        return f"pin:{ref}"
    if origin == "lock":
        return f"lock:{ref}"
    if origin == "absorb":
        return f"absorb_from:{cb or ref}"
    if origin == "floor":
        return "floor"
    if origin == "scale":
        return f"scaled:{ref}"
    return "rounding"


def explain(
    baseline: pd.DataFrame,
    final: pd.DataFrame,
    ledger: Optional[Any] = None,
    node: Optional[str] = None,
    *,
    by: Optional[List[str]] = None,
    value_col: Optional[str] = None,
    row_keys: Optional[List[str]] = None,
    unit: float = 0.01,
) -> pd.DataFrame:
    """
    Why did each node move? One row per (node, cause).

    Parameters
    ----------
    baseline, final : DataFrame
        The frame before and after ``apply_pins`` / ``solve_pins`` (same
        rows). Node frames are explained at every node; flat leaf frames
        are explained per group of the ``by`` columns.
    ledger : DataFrame | list[dict], optional
        The adjustment ledger — ``bfr.ledger(final)`` or
        ``report.ledger``. Defaults to ``final.attrs['ledger']``.
    node : str, optional
        Restrict the output to one node (any level).

    Returns ``DataFrame[<cascade keys>, node, scope, baseline, final,
    delta, cause]`` where ``delta`` is the amount attributed to that
    cause and ``node_delta`` the node's total movement. Causes are
    ``pin:<ref>``, ``lock:<ref>``, ``floor``, ``absorb_from:<ref>`` or
    ``rounding`` — so an UNPINNED sibling that moved names the
    constraint that moved it. For every node the attributed deltas sum
    exactly to ``final - baseline``.
    """
    if ledger is None:
        ledger = final.attrs.get("ledger") or []
    led = ledger if isinstance(ledger, pd.DataFrame) else pd.DataFrame(ledger)
    node_frame = _is_node_frame(final)
    if value_col is None:
        value_col = ("base_quota" if node_frame else
                     "amount" if "amount" in final.columns else "base_quota")
    nd = _cents.decimals(unit)
    rows: List[Dict[str, Any]] = []
    if node_frame:
        keys = list(row_keys if row_keys is not None
                    else final.attrs.get("cascade_row_keys") or [])
        ksr = (pd.Series(list(zip(*(final[c] for c in keys))),
                         index=final.index) if keys
               else pd.Series([()] * len(final), index=final.index))
        par = dict(zip(zip(ksr, final["node_id"]), final["parent"]))
        attributed: Dict[Any, Dict[str, int]] = {}
        if len(led):
            leaf_led = led[led["is_leaf"].astype(bool)] \
                if "is_leaf" in led.columns else led
            ncol = "node" if "node" in leaf_led.columns else "node_id"
            for r in leaf_led.to_dict("records"):
                k = tuple(r.get(c) for c in keys)
                cause = _cause_of(r)
                du = _cents.to_units(r["delta"], unit)
                cur = r[ncol]
                while cur is not None and not (isinstance(cur, float)
                                               and cur != cur):
                    d = attributed.setdefault((k, cur), {})
                    d[cause] = d.get(cause, 0) + du
                    cur = par.get((k, cur))
        b = baseline[value_col].reindex(final.index)
        for ix in final.index:
            n = final.at[ix, "node_id"]
            if node is not None and n != node:
                continue
            k = ksr.at[ix]
            bu = _cents.to_units(b.at[ix], unit)
            fu = _cents.to_units(final.at[ix, value_col], unit)
            if fu == bu:
                continue
            parts = dict(attributed.get((k, n), {}))
            rest = (fu - bu) - sum(parts.values())
            if rest:
                parts["rounding" if abs(rest) <= 5 else "unattributed"] = \
                    parts.get("rounding", 0) + rest
            for cause, du in parts.items():
                if du == 0:
                    continue
                rows.append({**dict(zip(keys, k)), "node": n,
                             "scope": dict(zip(keys, k)),
                             "baseline": _cents.from_units(bu, unit),
                             "final": _cents.from_units(fu, unit),
                             "node_delta": _cents.from_units(fu - bu, unit),
                             "delta": _cents.from_units(du, unit),
                             "cause": cause})
        cols = keys + ["node", "scope", "baseline", "final", "node_delta",
                       "delta", "cause"]
        return pd.DataFrame(rows, columns=cols)
    # ---- flat leaf frames ------------------------------------------------
    by = list(by or [c for c in final.columns
                     if not pd.api.types.is_numeric_dtype(final[c])])
    bu = _cents.units_array(baseline[value_col].reindex(final.index)
                            .to_numpy(), unit)
    fu = _cents.units_array(final[value_col].to_numpy(), unit)
    cause_by_row: Dict[Any, str] = {}
    if len(led) and "row" in led.columns:
        for r in led.to_dict("records"):
            cause_by_row[r["row"]] = _cause_of(r)
    for col in by:
        acc: Dict[Any, Dict[str, Any]] = {}
        for ix, v, b0, f0 in zip(final.index, final[col], bu, fu):
            a = acc.setdefault(v, {"b": 0, "f": 0, "c": {}})
            a["b"] += int(b0)
            a["f"] += int(f0)
            if f0 != b0:
                c = cause_by_row.get(ix, "rounding")
                a["c"][c] = a["c"].get(c, 0) + int(f0 - b0)
        for v, a in acc.items():
            if node is not None and str(v) != str(node):
                continue
            for cause, du in a["c"].items():
                if du == 0:
                    continue
                rows.append({"node": v, "scope": {"level": col},
                             "baseline": _cents.from_units(a["b"], unit),
                             "final": _cents.from_units(a["f"], unit),
                             "node_delta": _cents.from_units(
                                 a["f"] - a["b"], unit),
                             "delta": _cents.from_units(du, unit),
                             "cause": cause})
    return pd.DataFrame(rows, columns=["node", "scope", "baseline", "final",
                                       "node_delta", "delta", "cause"])
