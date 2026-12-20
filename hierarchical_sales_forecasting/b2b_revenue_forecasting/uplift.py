"""
Overassignment as a leaf-level uplift layer (BFR-10).

Cascade and pin on the BASE layer (``hedge_multiplier=1.0``), then apply
per-leaf uplift rates here. Rates never compound through manager levels,
may exceed 100%, and every ancestor's uplifted amount is the exact sum of
its leaves — so base-basis locks are untouched and nothing drifts.
"""
import dataclasses
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting.errors import PinConflictError
from b2b_revenue_forecasting.pins import Pin, _scope_eq


@dataclasses.dataclass
class UpliftRule:
    """One rate rule: rows matching every ``match`` column get ``rate``.
    The highest ``priority`` wins; ties go to the later rule. An empty
    ``match`` is the default rate."""
    rate: float
    match: Dict[str, Any] = dataclasses.field(default_factory=dict)
    priority: int = 0
    ref: Optional[str] = None


def _is_node_frame(df: pd.DataFrame) -> bool:
    return {"node_id", "parent", "is_leaf"} <= set(df.columns)


def _rates(leaves: pd.DataFrame, rate, max_rate: float) -> Tuple[np.ndarray, List[Optional[str]]]:
    n = len(leaves)
    src: List[Optional[str]] = [None] * n
    if isinstance(rate, str):
        if rate not in leaves.columns:
            raise ValueError(f"rate column '{rate}' not found.")
        r = pd.to_numeric(leaves[rate], errors="coerce").to_numpy(float)
        if np.isnan(r).any():
            raise ValueError(f"rate column '{rate}' has missing values on "
                             f"{int(np.isnan(r).sum())} leaf row(s).")
        src = [f"column:{rate}"] * n
    elif isinstance(rate, (int, float)) and not isinstance(rate, bool):
        r = np.full(n, float(rate))
        src = ["constant"] * n
    else:
        rules = list(rate)
        if not all(isinstance(x, UpliftRule) for x in rules):
            raise ValueError("rate must be a float, a column name or a list "
                             "of UpliftRule.")
        r = np.full(n, np.nan)
        best = np.full(n, -np.inf)
        for k, rule in enumerate(rules):
            m = np.ones(n, dtype=bool)
            for col, val in rule.match.items():
                if col not in leaves.columns:
                    raise ValueError(f"UpliftRule match column '{col}' not "
                                     f"found.")
                m &= _scope_eq(leaves[col], val).to_numpy()
            take = m & (rule.priority >= best)
            r[take] = rule.rate
            best[take] = rule.priority
            for i in np.where(take)[0]:
                src[i] = rule.ref or f"rule[{k}]"
        if np.isnan(r).any():
            raise ValueError(
                f"{int(np.isnan(r).sum())} leaf row(s) match no UpliftRule "
                f"— add a default rule (UpliftRule(rate, match={{}})).")
    if (r < 0).any():
        raise ValueError("uplift rates must be >= 0.")
    if (r > max_rate + 1e-12).any():
        raise ValueError(f"uplift rate {float(r.max()):.4f} exceeds "
                         f"max_rate={max_rate}.")
    return r, src


def apply_uplift(
    leaves: pd.DataFrame,
    rate: Union[float, str, List[UpliftRule]],
    level: str = "leaf",
    unit: float = 0.01,
    group_keys: Optional[List[str]] = None,
    max_rate: float = 5.0,
    *,
    value_col: Optional[str] = None,
    out_col: str = "uplifted",
    reference: Optional[pd.DataFrame] = None,
    pins: Optional[Sequence[Pin]] = None,
    node_cols: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Add an uplifted layer: ``uplifted = round(base x (1 + rate))`` per
    LEAF, in whole units.

    Parameters
    ----------
    leaves : DataFrame
        A flat leaf frame, or a cascade_many node frame — then ancestors
        get the exact SUM of their leaves' uplifted amounts (rates do not
        compound up the tree).
    rate : float | column name | list[UpliftRule]
        Per-leaf rate; ``1.2`` means +120%. Rates above ``max_rate`` or
        below 0 raise.
    group_keys : list[str]
        Grain of the returned report (typically the hard keys).
    reference : DataFrame, optional
        Previously published uplifted frame; a published cent is kept
        wherever it is still a valid rounding (BFR-15).
    pins : list[Pin], optional
        Uplifted-basis pins to settle EXACTLY: the uplifted cents inside
        the pin's rows are re-split (each leaf moves by less than one
        unit) so they sum to the pin. Use after solving the base layer
        with ``pins_to_base``.

    Returns ``(frame, report)``: the frame gains ``out_col``,
    ``uplift_rate`` and ``uplift_source``; the report has base /
    uplifted totals and the effective rate per ``group_keys``.
    """
    if level != "leaf":
        raise ValueError("Only level='leaf' is supported: overassignment is "
                         "a leaf-level layer and must not compound.")
    df = leaves.copy()
    node_frame = _is_node_frame(df)
    if value_col is None:
        value_col = ("base_quota" if node_frame else
                     "amount" if "amount" in df.columns else "base_quota")
    if value_col not in df.columns:
        raise ValueError(f"value_col '{value_col}' not found.")
    is_leaf = df["is_leaf"].astype(bool).to_numpy() if node_frame \
        else np.ones(len(df), dtype=bool)
    lv = df[is_leaf]
    r, src = _rates(lv, rate, max_rate)
    b = _cents.units_array(lv[value_col].to_numpy(), unit)
    raw = b * (1.0 + r)
    up = np.array([_cents.to_units(x, 1.0) for x in raw], dtype=np.int64)
    if reference is not None and out_col in reference.columns:
        on = [c for c in lv.columns if c in reference.columns
              and c not in (out_col, value_col)
              and not pd.api.types.is_float_dtype(lv[c])]
        mg = lv[on].merge(reference[on + [out_col]].drop_duplicates(on),
                          on=on, how="left")
        refu = mg[out_col].to_numpy()
        for i in range(len(up)):
            if refu[i] == refu[i]:
                ru = _cents.to_units(refu[i], unit)
                if abs(ru - raw[i]) < 1.0 - 1e-9:
                    up[i] = ru
    settled = []
    if pins:
        from b2b_revenue_forecasting.solve import _node_mask, \
            _default_node_cols
        ncols = (["node_id"] if node_frame else
                 node_cols or _default_node_cols(
                     lv, [], {value_col, out_col}))
        pos = {ix: j for j, ix in enumerate(lv.index)}
        for i, p in enumerate(pins):
            if p.basis != "uplifted":
                continue
            ref = p.ref or f"pin[{i}]:{p.node}"
            if node_frame:
                rows_idx = _subtree_leaf_index(df, p, row_keys)
            else:
                m = _node_mask(lv, p.node, ncols)
                for col, val in p.scope.items():
                    m &= _scope_eq(lv[col], val)
                rows_idx = list(lv.index[m])
            js = [pos[ix] for ix in rows_idx if ix in pos]
            if not js:
                raise PinConflictError(f"Uplifted pin {ref} matches no leaf "
                                       f"rows.", pins=[ref])
            tot = _cents.to_units(p.total, unit)
            have = float(raw[js].sum())
            if abs(have - tot) > len(js) + 1e-6:
                raise PinConflictError(
                    f"Uplifted pin {ref} = {p.total:,.2f} but the base "
                    f"layer uplifts to {have * unit:,.2f}. Convert the pin "
                    f"with pins_to_base() and solve the base layer first; "
                    f"this step only settles cents.", pins=[ref],
                    residual=(tot - have) * unit)
            al = _cents.allocate_units(raw[js], tot,
                                       keys=[str(rows_idx[k])
                                             for k in range(len(js))])
            up[js] = al
            settled.append({"pin_ref": ref, "requested": p.total,
                            "effective": _cents.from_units(int(al.sum()),
                                                           unit),
                            "n_leaves": len(js)})
    df[out_col] = np.nan
    df["uplift_rate"] = np.nan
    df["uplift_source"] = None
    df.loc[lv.index, out_col] = _cents.from_units(up, unit)
    df.loc[lv.index, "uplift_rate"] = r
    df.loc[lv.index, "uplift_source"] = src
    if node_frame:
        _rollup_into(df, out_col, row_keys, unit)
        base = df[value_col].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            eff = np.where(base != 0, df[out_col].to_numpy(float) / base - 1,
                           np.nan)
        df.loc[~is_leaf, "uplift_rate"] = eff[~is_leaf]
        df.loc[~is_leaf, "uplift_source"] = "rollup"
    gk = list(group_keys or [])
    lv2 = df[is_leaf]
    if gk:
        g = lv2.groupby(gk, sort=False, dropna=False)
        report = g.agg(base_total=(value_col, "sum"),
                       uplifted_total=(out_col, "sum"),
                       n_leaves=(out_col, "size"),
                       max_rate=("uplift_rate", "max")).reset_index()
    else:
        report = pd.DataFrame([{
            "base_total": lv2[value_col].sum(),
            "uplifted_total": lv2[out_col].sum(), "n_leaves": len(lv2),
            "max_rate": lv2["uplift_rate"].max() if len(lv2) else np.nan}])
    nd = _cents.decimals(unit)
    report["base_total"] = report["base_total"].round(nd)
    report["uplifted_total"] = report["uplifted_total"].round(nd)
    report["effective_rate"] = np.where(
        report["base_total"] != 0,
        report["uplifted_total"] / report["base_total"].replace(0, np.nan)
        - 1, np.nan)
    report.attrs["settled_pins"] = settled
    df.attrs = dict(leaves.attrs)
    return df, report


def _keys_of(df, row_keys):
    keys = list(row_keys if row_keys is not None
                else df.attrs.get("cascade_row_keys") or [])
    if keys:
        return keys, pd.Series(list(zip(*(df[c] for c in keys))),
                               index=df.index)
    return keys, pd.Series([()] * len(df), index=df.index)


def _rollup_into(df: pd.DataFrame, col: str, row_keys, unit: float) -> None:
    """Fill ancestors' ``col`` with the exact unit sum of their leaves."""
    keys, kser = _keys_of(df, row_keys)
    u = {ix: (_cents.to_units(v, unit) if v == v else 0)
         for ix, v in df[col].items()}
    ix_of = dict(zip(zip(kser, df["node_id"]), df.index))
    order = df.sort_values("depth", ascending=False, kind="stable").index
    tot: Dict[Any, int] = {}
    leaf = df["is_leaf"].astype(bool)
    for ix in order:
        if leaf.at[ix]:
            tot[ix] = u[ix]
        p = df.at[ix, "parent"]
        if p is None or (isinstance(p, float) and p != p):
            continue
        pix = ix_of.get((kser.at[ix], p))
        if pix is not None:
            tot[pix] = tot.get(pix, 0) + tot.get(ix, 0)
    for ix in df.index[~leaf]:
        df.at[ix, col] = _cents.from_units(tot.get(ix, 0), unit)


def _subtree_leaf_index(df: pd.DataFrame, pin: Pin, row_keys) -> List[Any]:
    keys, kser = _keys_of(df, row_keys)
    m = df["node_id"] == pin.node
    for col, val in pin.scope.items():
        m &= _scope_eq(df[col], val)
    kids: Dict[Any, List[Any]] = {}
    for ix, k, p in zip(df.index, kser, df["parent"]):
        kids.setdefault((k, p), []).append(ix)
    out = []
    for ix in df.index[m]:
        stack = [ix]
        while stack:
            cur = stack.pop()
            ch = kids.get((kser.at[cur], df.at[cur, "node_id"]))
            if not ch:
                out.append(cur)
            else:
                stack.extend(ch)
    return out


def pins_to_base(
    pins: Sequence[Pin],
    leaves: pd.DataFrame,
    rate: Union[float, str, List[UpliftRule]],
    unit: float = 0.01,
    max_rate: float = 5.0,
    *,
    value_col: Optional[str] = None,
    node_cols: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
) -> List[Pin]:
    """
    Convert uplifted-basis pins to the base layer (BFR-10).

    For a pin over leaves with rates r_i the base total is the amount
    that, with the leaves' current mix, uplifts to the pin:
    ``base = total x sum(b_i) / sum(b_i x (1 + r_i))`` (``total / (1 +
    r)`` when the rate is uniform). The original total is kept in
    ``meta['uplifted_total']``; pass the ORIGINAL pins to
    ``apply_uplift(pins=...)`` afterwards to settle the last cents, so
    the uplifted pin and every parent above it tie exactly.
    Base / cascaded pins pass through unchanged.
    """
    df = leaves
    node_frame = _is_node_frame(df)
    if value_col is None:
        value_col = ("base_quota" if node_frame else
                     "amount" if "amount" in df.columns else "base_quota")
    is_leaf = df["is_leaf"].astype(bool).to_numpy() if node_frame \
        else np.ones(len(df), dtype=bool)
    lv = df[is_leaf]
    r, _ = _rates(lv, rate, max_rate)
    rser = pd.Series(r, index=lv.index)
    out = []
    from b2b_revenue_forecasting.solve import _node_mask, _default_node_cols
    for i, p in enumerate(pins):
        if p.basis != "uplifted":
            out.append(p)
            continue
        if node_frame:
            idx = _subtree_leaf_index(df, p, row_keys)
        else:
            ncols = node_cols or _default_node_cols(lv, [], {value_col})
            m = _node_mask(lv, p.node, ncols)
            for col, val in p.scope.items():
                m &= _scope_eq(lv[col], val)
            idx = list(lv.index[m])
        if not idx:
            raise PinConflictError(
                f"Uplifted pin {p.ref or p.node} matches no leaf rows.",
                pins=[p.ref or p.node])
        b = lv.loc[idx, value_col].to_numpy(float)
        rr = rser.loc[idx].to_numpy(float)
        den = float((b * (1 + rr)).sum())
        if den != 0:
            base = p.total * float(b.sum()) / den
        else:
            base = p.total / (1 + float(rr.mean()))
        meta = dict(p.meta)
        meta.update(uplifted_total=p.total, converted_from="uplifted")
        out.append(p.replace(total=_cents.from_units(
            _cents.to_units(base, unit), unit), basis="base", meta=meta))
    return out
