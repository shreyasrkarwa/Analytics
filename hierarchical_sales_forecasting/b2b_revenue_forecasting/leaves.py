"""
Leaf-grain <-> node-grain conversion (BFR-16).

``from_leaves`` turns any existing allocation (custom pools, floors,
exclusive anchors — however it was produced) into the node frame the pin
tools expect, with every ancestor an exact unit sum of its leaves.
``to_leaves`` goes the other way and attaches each leaf's ancestor path.
"""
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents


def from_leaves(df: pd.DataFrame, taxonomy: List[str], value_col: str,
                group_keys: Optional[List[str]] = None,
                base_col: Optional[str] = None,
                metadata_cols: Optional[List[str]] = None,
                level_names: Optional[List[str]] = None,
                unit: float = 0.01) -> pd.DataFrame:
    """
    Load an existing leaf allocation as a pinnable baseline.

    Parameters
    ----------
    df : DataFrame
        One row per (group, leaf): the ``taxonomy`` columns (root ->
        leaf), ``group_keys`` identifying the cascade (product, period,
        measure ...), and the amount in ``value_col``.
    taxonomy : list[str]
        Hierarchy columns from root to leaf. Each group must have exactly
        one root value.
    value_col : str
        The (hedged, final) amount. Becomes ``cascaded_quota``.
    group_keys : list[str]
        Columns identifying one cascade. Stamped on the result as
        ``attrs['cascade_row_keys']`` so ``apply_pins`` / ``transfer`` /
        ``reconcile`` need no ``row_keys=``.
    base_col : str, optional
        Un-hedged amount. Defaults to ``value_col`` (no hedge), which
        also avoids every zero-baseline ratio warning.
    metadata_cols : list[str], optional
        Leaf columns carried through (NaN on ancestors).

    Returns
    -------
    A cascade_many-shaped frame: group keys, node_id, parent, depth,
    level, is_leaf, cascaded_quota, base_quota, hedge_buffer. Parents
    equal their rollups in whole units, and the leaf round trip is
    identical in cents.
    """
    group_keys = list(group_keys or [])
    taxonomy = list(taxonomy)
    need = taxonomy + group_keys + [value_col] + ([base_col] if base_col else [])
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"from_leaves: columns {miss} not found.")
    if df[taxonomy].isna().any().any():
        raise ValueError("from_leaves: taxonomy columns contain nulls — "
                         "every leaf needs a full root-to-leaf path.")
    if df.duplicated(group_keys + taxonomy).any():
        d = df[df.duplicated(group_keys + taxonomy, keep=False)]
        raise ValueError(
            f"from_leaves: {len(d)} rows share a (group, leaf path) — one "
            f"row per leaf per cascade is required. First: "
            f"{d.head(3)[group_keys + taxonomy].to_dict('records')}")
    levels = list(level_names or taxonomy)
    if len(levels) != len(taxonomy):
        raise ValueError("level_names must match taxonomy in length.")
    w = df[group_keys + taxonomy].copy()
    for c in taxonomy:
        w[c] = w[c].astype(str)
    w["_c"] = _cents.units_array(df[value_col].to_numpy(), unit)
    w["_b"] = (_cents.units_array(df[base_col].to_numpy(), unit)
               if base_col else w["_c"].to_numpy())
    w["_o"] = np.arange(len(w))
    if group_keys:
        nroot = w.groupby(group_keys, sort=False, dropna=False)[
            taxonomy[0]].nunique()
        if (nroot != 1).any():
            raise ValueError(
                f"from_leaves: some groups have more than one "
                f"'{taxonomy[0]}' root — add it to group_keys.")
    elif w[taxonomy[0]].nunique() != 1:
        raise ValueError(f"from_leaves: more than one '{taxonomy[0]}' root; "
                         f"pass group_keys.")
    # one id must mean one node inside a cascade
    seen: Dict[Any, Any] = {}
    for d, col in enumerate(taxonomy):
        par = taxonomy[d - 1] if d else None
        sub = w[group_keys + ([par] if par else []) + [col]].drop_duplicates()
        for rec in sub.itertuples(index=False):
            g = tuple(rec[:len(group_keys)])
            nid = rec[-1]
            sig = (d, rec[-2] if par else None)
            if seen.setdefault((g, nid), sig) != sig:
                raise ValueError(
                    f"from_leaves: id '{nid}' appears at two places in the "
                    f"hierarchy (cascade {dict(zip(group_keys, g))}). Node "
                    f"ids must be unique within a cascade.")
    frames = []
    last = len(taxonomy) - 1
    for d, col in enumerate(taxonomy):
        by = group_keys + taxonomy[:d + 1]
        g = (w.groupby(by, sort=False, dropna=False)
             .agg(_c=("_c", "sum"), _b=("_b", "sum"), _o=("_o", "min"))
             .reset_index())
        out = g[group_keys].copy()
        out["node_id"] = g[col]
        out["parent"] = g[taxonomy[d - 1]] if d else None
        out["depth"] = d
        out["level"] = levels[d]
        out["is_leaf"] = d == last
        out["cascaded_quota"] = _cents.from_units(g["_c"].to_numpy(), unit)
        out["base_quota"] = _cents.from_units(g["_b"].to_numpy(), unit)
        out["_o"] = g["_o"]
        frames.append(out)
    q = pd.concat(frames, ignore_index=True)
    q["hedge_buffer"] = (q["cascaded_quota"] - q["base_quota"]).round(
        _cents.decimals(unit))
    q = q.sort_values(["_o", "depth"], kind="stable").reset_index(drop=True)
    if metadata_cols:
        meta = df[group_keys + [taxonomy[-1]] + list(metadata_cols)].copy()
        meta[taxonomy[-1]] = meta[taxonomy[-1]].astype(str)
        meta = meta.rename(columns={taxonomy[-1]: "node_id"})
        meta["is_leaf"] = True
        q = q.merge(meta, on=group_keys + ["node_id", "is_leaf"], how="left")
    q = q.drop(columns=["_o"])
    q["parent"] = q["parent"].where(q["parent"].notna(), None)
    q.attrs["cascade_row_keys"] = list(group_keys)
    q.attrs["unit"] = unit
    q.attrs["dropped_targets"] = []
    q.attrs["combo_report"] = []
    q.attrs["source"] = "from_leaves"
    return q


def to_leaves(quotas_long: pd.DataFrame, value_col: str = "base_quota",
              row_keys: Optional[List[str]] = None, path: bool = True,
              leaf_col: str = "leaf_id", amount_col: str = "amount",
              keep: Optional[List[str]] = None) -> pd.DataFrame:
    """
    The leaf rows of a node frame as a flat allocation: cascade keys,
    ``leaf_col``, ``amount_col`` — plus, with ``path=True``, one column
    per ancestor level (named after the frame's ``level`` values, or
    ``depth_<d>``) holding the ancestor's node id. That is the frame
    ``solve_pins``, ``phase``, ``assign_targets`` and
    ``manager_targets`` work on.
    """
    q = quotas_long
    keys = list(row_keys if row_keys is not None
                else q.attrs.get("cascade_row_keys") or [])
    is_leaf = q["is_leaf"].astype(bool) if "is_leaf" in q.columns else \
        ~q["node_id"].isin(set(q["parent"].dropna()))
    lv = q[is_leaf]
    out = lv[keys].copy()
    out[leaf_col] = lv["node_id"].to_numpy()
    out[amount_col] = lv[value_col].to_numpy()
    for c in keep or []:
        out[c] = lv[c].to_numpy()
    if path:
        if keys:
            kser = pd.Series(list(zip(*(q[c] for c in keys))), index=q.index)
        else:
            kser = pd.Series([()] * len(q), index=q.index)
        par = dict(zip(zip(kser, q["node_id"]), q["parent"]))
        dep = dict(zip(zip(kser, q["node_id"]), q["depth"]))
        lev: Dict[int, str] = {}
        if "level" in q.columns:
            for d, l in zip(q["depth"], q["level"]):
                if isinstance(l, str):
                    lev.setdefault(int(d), l)
        cols: Dict[str, List[Any]] = {}
        maxd = int(lv["depth"].max()) if len(lv) else 0
        names = [lev.get(d, f"depth_{d}") for d in range(maxd)]
        for nm in names:
            cols[nm] = []
        for k, n in zip(kser[is_leaf], lv["node_id"]):
            anc = {}
            cur = par.get((k, n))
            while cur is not None and not (isinstance(cur, float)
                                           and cur != cur):
                anc[int(dep.get((k, cur), -1))] = cur
                cur = par.get((k, cur))
            for d, nm in enumerate(names):
                cols[nm].append(anc.get(d))
        for nm in names:
            if nm not in out.columns:
                out[nm] = cols[nm]
    out = out.reset_index(drop=True)
    out.attrs["unit"] = q.attrs.get("unit", 0.01)
    return out
