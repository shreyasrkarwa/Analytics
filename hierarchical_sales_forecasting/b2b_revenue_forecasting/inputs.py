"""
Entity -> leaf metric builder with a coverage audit (BFR-20).
"""
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting.errors import BFRError


def build_leaf_metrics(
    entities: pd.DataFrame,
    entity_to_leaf: pd.DataFrame,
    key: str = "entity_id",
    value_cols: Optional[List[str]] = None,
    grain: Optional[List[str]] = None,
    exclude: Optional[Union[pd.Series, Callable[[pd.DataFrame], pd.Series],
                            Dict[str, list]]] = None,
    on_duplicate: str = "error",
    min_coverage: float = 0.95,
    *,
    leaf_col: str = "leaf_id",
    unit: float = 0.01,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build leaf weights from entity-level data (accounts, installed base,
    prior bookings) and an entity -> leaf map.

    Parameters
    ----------
    entities : DataFrame
        ``key`` + ``value_cols`` (+ any extra ``grain`` dimensions such
        as product). Several rows per entity are fine.
    entity_to_leaf : DataFrame
        ``key`` + ``leaf_col`` (+ ancestor columns named in ``grain``).
    grain : list[str]
        Output grain; must include ``leaf_col``. Default ``[leaf_col]``.
    exclude : mask | callable | {column: [values]}
        Entity rows to leave out (reported as ``excluded``).
    on_duplicate : "error" | "flag"
        An entity mapped to two DIFFERENT leaves is a conflict: raise, or
        keep it out of the metrics and report it as ``conflict``.
        Exact duplicate map rows are harmless and dropped.
    min_coverage : float
        Fail if mapped / (total - excluded) is below this for any value
        column.

    Returns ``(leaf_metrics, coverage)``. ``coverage`` has one row per
    value column with ``total == mapped + unmapped + excluded +
    conflict`` to the unit, ``coverage`` and ``ok``.
    """
    if on_duplicate not in ("error", "flag"):
        raise ValueError("on_duplicate must be 'error' or 'flag'.")
    value_cols = list(value_cols or [])
    if not value_cols:
        raise ValueError("value_cols is required.")
    grain = list(grain or [leaf_col])
    if leaf_col not in grain:
        raise ValueError(f"grain must include '{leaf_col}'.")
    for c in [key] + value_cols:
        if c not in entities.columns:
            raise ValueError(f"entities is missing column '{c}'.")
    for c in (key, leaf_col):
        if c not in entity_to_leaf.columns:
            raise ValueError(f"entity_to_leaf is missing column '{c}'.")
    mp = entity_to_leaf.drop_duplicates()
    per_key = mp.groupby(key, sort=False)[leaf_col].nunique()
    conflicts = set(per_key[per_key > 1].index)
    if conflicts and on_duplicate == "error":
        bad = mp[mp[key].isin(conflicts)].sort_values(key)
        raise BFRError(
            f"{len(conflicts)} entit(ies) map to more than one leaf: "
            f"{bad.head(6).to_dict('records')}. Fix the map or pass "
            f"on_duplicate='flag'.")
    mp = mp[~mp[key].isin(conflicts)].drop_duplicates(key)
    e = entities.copy()
    if exclude is None:
        ex = pd.Series(False, index=e.index)
    elif callable(exclude):
        ex = pd.Series(exclude(e), index=e.index).astype(bool)
    elif isinstance(exclude, dict):
        ex = pd.Series(False, index=e.index)
        for c, vals in exclude.items():
            ex |= e[c].isin(list(vals))
    else:
        ex = pd.Series(exclude, index=e.index).astype(bool)
    map_cols = [c for c in mp.columns if c != key and c not in e.columns]
    j = e.merge(mp[[key] + map_cols], on=key, how="left")
    j["_ex"] = ex.to_numpy()
    j["_conf"] = j[key].isin(conflicts).to_numpy()
    j["_mapped"] = j[leaf_col].notna() & ~j["_ex"] & ~j["_conf"]
    miss = [c for c in grain if c not in j.columns]
    if miss:
        raise ValueError(f"grain columns {miss} are in neither frame.")
    units = {c: _cents.units_array(pd.to_numeric(j[c], errors="coerce")
                                   .fillna(0.0).to_numpy(), unit)
             for c in value_cols}
    cov = []
    for c in value_cols:
        u = units[c]
        tot = int(u.sum())
        exc = int(u[j["_ex"].to_numpy()].sum())
        conf = int(u[(j["_conf"] & ~j["_ex"]).to_numpy()].sum())
        mapped = int(u[j["_mapped"].to_numpy()].sum())
        unm = tot - exc - conf - mapped
        base = tot - exc
        cv = mapped / base if base else 1.0
        cov.append({"metric": c,
                    "total": _cents.from_units(tot, unit),
                    "mapped": _cents.from_units(mapped, unit),
                    "unmapped": _cents.from_units(unm, unit),
                    "excluded": _cents.from_units(exc, unit),
                    "conflict": _cents.from_units(conf, unit),
                    "coverage": cv, "min_coverage": min_coverage,
                    "ok": cv >= min_coverage - 1e-12,
                    "n_unmapped_entities": int(
                        j.loc[j[leaf_col].isna() & ~j["_ex"] & ~j["_conf"],
                              key].nunique()),
                    "n_conflict_entities": len(conflicts)})
    coverage = pd.DataFrame(cov)
    m = j[j["_mapped"]].copy()
    for c in value_cols:
        m[c] = units[c][j["_mapped"].to_numpy()]
    leaf_metrics = (m.groupby(grain, sort=False, dropna=False)[value_cols]
                    .sum().reset_index())
    for c in value_cols:
        leaf_metrics[c] = _cents.from_units(leaf_metrics[c].to_numpy(), unit)
    coverage.attrs["conflicts"] = sorted(map(str, conflicts))
    bad = coverage[~coverage["ok"]]
    if len(bad):
        raise BFRError(
            f"Coverage below min_coverage={min_coverage}: "
            f"{bad[['metric', 'coverage', 'unmapped', 'conflict']].to_dict('records')}")
    return leaf_metrics, coverage
