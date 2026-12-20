"""
Time phasing (BFR-27): period targets -> sub-period targets along
linearity curves, exact to the unit and validated fail-closed.
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting.errors import BFRError, BFRWarning
from b2b_revenue_forecasting.uplift import _is_node_frame, _rollup_into


def _isnull(v) -> bool:
    return v is None or (isinstance(v, float) and v != v) or v is pd.NaT


def phase(
    q: pd.DataFrame,
    curves: pd.DataFrame,
    period_col: str = "period",
    sub_period_col: str = "month",
    key_cols: Optional[List[str]] = None,
    unit: float = 0.01,
    normalize: bool = True,
    on_missing: str = "error",
    calendar: Optional[pd.DataFrame] = None,
    *,
    value_cols: Optional[List[str]] = None,
    weight_col: str = "weight",
    row_keys: Optional[List[str]] = None,
    norm_tolerance: float = 1e-3,
) -> pd.DataFrame:
    """
    Split each period amount across its sub-periods.

    Parameters
    ----------
    q : DataFrame
        A flat leaf frame or a cascade_many node frame carrying
        ``period_col``. On a node frame the LEAVES are phased and every
        ancestor is the exact sum of its leaves per sub-period.
    curves : DataFrame
        ``period_col``, ``sub_period_col``, ``weight_col`` plus the
        scope columns in ``key_cols``. A curve may leave a scope column
        null — it then applies to every value of that column, and the
        most specific curve wins. Optional provenance columns
        ``curve_id`` / ``curve_version`` are carried onto every row.
    key_cols : list[str]
        Columns of ``q`` used to pick a curve (besides the period).
    normalize : bool
        True — weights are rescaled to sum to 1 (a curve summing to
        0.9999999 still produces sub-periods that sum EXACTLY to the
        period); the deviation is reported per row
        (``curve_norm_deviation``) and a warning fires beyond
        ``norm_tolerance``. False — a curve that does not sum to 1
        raises.
    on_missing : "error" | "block"
        A row with no curve never defaults: "error" raises listing the
        missing scopes; "block" leaves those rows out and reports them
        (with their amount) in ``attrs['blocked']``.
    calendar : DataFrame, optional
        ``period_col`` + ``sub_period_col``: the fiscal calendar. Every
        curve must cover exactly the calendar's sub-periods of its
        period — no more, no fewer.

    Always validated, fail-closed: duplicate (scope, period, sub-period)
    rows, negative or missing weights, all-zero curves and calendar
    mismatches raise.
    """
    if on_missing not in ("error", "block"):
        raise ValueError("on_missing must be 'error' or 'block'.")
    key_cols = list(key_cols or [])
    for c in [period_col, sub_period_col, weight_col] + key_cols:
        if c not in curves.columns:
            raise ValueError(f"curves is missing column '{c}'.")
    for c in [period_col] + key_cols:
        if c not in q.columns:
            raise ValueError(f"q is missing column '{c}'.")
    cv = curves.reset_index(drop=True).copy()
    w = pd.to_numeric(cv[weight_col], errors="coerce")
    if w.isna().any():
        raise BFRError(f"curves: {int(w.isna().sum())} weight(s) are "
                       f"missing or not numeric.")
    if (w < 0).any():
        raise BFRError(f"curves: {int((w < 0).sum())} negative weight(s): "
                       f"{cv[w < 0].head(3).to_dict('records')}")
    cv[weight_col] = w
    dupc = key_cols + [period_col, sub_period_col]
    dkey = cv[dupc].astype(object).where(cv[dupc].notna(), "__ALL__")
    if dkey.duplicated().any():
        raise BFRError(
            f"curves: duplicate (scope, period, sub-period) rows: "
            f"{cv[dkey.duplicated(keep=False)].head(4).to_dict('records')}")
    cal: Dict[Any, List[Any]] = {}
    if calendar is not None:
        for c in (period_col, sub_period_col):
            if c not in calendar.columns:
                raise ValueError(f"calendar is missing column '{c}'.")
        for p, g in calendar.groupby(period_col, sort=False):
            cal[p] = list(g[sub_period_col])
    # ---- curve table: (scope tuple, period) -> definition ---------------
    table: Dict[Tuple[tuple, Any], Dict[str, Any]] = {}
    gk = dkey[key_cols + [period_col]].apply(tuple, axis=1) if len(cv) \
        else pd.Series([], dtype=object)
    for gkey, idx in cv.groupby(gk, sort=False).groups.items():
        g = cv.loc[idx]
        scope = tuple(None if v == "__ALL__" else v for v in gkey[:-1])
        period = gkey[-1]
        subs = list(g[sub_period_col])
        ws = g[weight_col].to_numpy(float)
        tot = float(ws.sum())
        if tot <= 0:
            raise BFRError(f"curve {dict(zip(key_cols, scope))} / "
                           f"{period}: weights sum to 0.")
        if period in cal:
            if sorted(map(str, subs)) != sorted(map(str, cal[period])):
                raise BFRError(
                    f"curve {dict(zip(key_cols, scope))} / {period}: has "
                    f"sub-periods {subs} but the calendar says "
                    f"{cal[period]}.")
            order = {str(s): i for i, s in enumerate(cal[period])}
            o = sorted(range(len(subs)), key=lambda i: order[str(subs[i])])
            subs = [subs[i] for i in o]
            ws = ws[o]
        elif calendar is not None:
            raise BFRError(f"curve period '{period}' is not in the "
                           f"calendar.")
        dev = tot - 1.0
        if not normalize and abs(dev) > 1e-9:
            raise BFRError(
                f"curve {dict(zip(key_cols, scope))} / {period}: weights "
                f"sum to {tot!r}, not 1 (normalize=False).")
        table[(scope, period)] = {
            "subs": subs, "w": ws / tot, "dev": dev,
            "id": g["curve_id"].iloc[0] if "curve_id" in g.columns else None,
            "version": (g["curve_version"].iloc[0]
                        if "curve_version" in g.columns else None),
            "scope": ("+".join(f"{k}={v}" for k, v in zip(key_cols, scope)
                               if v is not None) or "all"),
            "spec": sum(v is not None for v in scope)}
    by_period: Dict[Any, List[Tuple[tuple, Dict[str, Any]]]] = {}
    for (scope, period), d in table.items():
        by_period.setdefault(period, []).append((scope, d))
    for p in by_period:
        by_period[p].sort(key=lambda t: -t[1]["spec"])

    def resolve(keyvals, period):
        for scope, d in by_period.get(period, []):
            if all(s is None or s == v or str(s) == str(v)
                   for s, v in zip(scope, keyvals)):
                return d
        return None

    node_frame = _is_node_frame(q)
    if value_cols is None:
        value_cols = ([c for c in ("cascaded_quota", "base_quota", "uplifted")
                       if c in q.columns] if node_frame else
                      [c for c in ("amount", "uplifted") if c in q.columns])
    if not value_cols:
        raise ValueError("No value columns to phase; pass value_cols=.")
    src = q[q["is_leaf"].astype(bool)] if node_frame else q
    gcols = key_cols + [period_col]
    missing, parts, blocked = [], [], []
    big_dev = []
    for pos in _cents.group_positions(src, gcols):
        g = src.iloc[pos]
        kv = tuple(g.iloc[0][c] for c in gcols)
        d = resolve(kv[:-1], kv[-1])
        if d is None:
            missing.append(dict(zip(gcols, kv)))
            if on_missing == "block":
                blocked.append(g.assign(reason="missing_curve"))
            continue
        if abs(d["dev"]) > norm_tolerance:
            big_dev.append((d["scope"], kv[-1], d["dev"]))
        m = len(d["subs"])
        rep = g.loc[g.index.repeat(m)].copy()
        rep[sub_period_col] = d["subs"] * len(g)
        for c in value_cols:
            vals = g[c].to_numpy()
            out = np.empty(len(g) * m)
            for i, v in enumerate(vals):
                if v != v:
                    out[i * m:(i + 1) * m] = np.nan
                    continue
                t = _cents.to_units(v, unit)
                al = _cents.allocate_units(d["w"] * t, t,
                                           keys=[str(s) for s in d["subs"]])
                out[i * m:(i + 1) * m] = _cents.from_units(al, unit)
            rep[c] = out
        rep["curve_id"] = d["id"]
        rep["curve_version"] = d["version"]
        rep["curve_scope"] = d["scope"]
        rep["curve_norm_deviation"] = d["dev"]
        rep["_src"] = np.repeat(g.index.to_numpy(), m)
        parts.append(rep)
    if missing and on_missing == "error":
        raise BFRError(
            f"phase: no curve for {len(missing)} scope/period "
            f"combination(s) — missing curves block, they never default: "
            f"{missing[:8]}")
    import warnings
    if big_dev:
        warnings.warn(
            f"phase: {len(big_dev)} curve(s) were normalised by more than "
            f"{norm_tolerance}: {big_dev[:5]} (see curve_norm_deviation).",
            BFRWarning, stacklevel=2)
    if missing:
        warnings.warn(
            f"phase: {len(missing)} scope/period combination(s) have no "
            f"curve and were BLOCKED (attrs['blocked']).", BFRWarning,
            stacklevel=2)
    if not parts:
        out = src.iloc[:0].copy()
        out[sub_period_col] = []
    else:
        out = pd.concat(parts)
    keys = list(row_keys if row_keys is not None
                else q.attrs.get("cascade_row_keys") or [])
    if node_frame and len(out):
        # ancestors: one row per (ancestor, sub-period), exact leaf sums
        anc = q[~q["is_leaf"].astype(bool)]
        combos = out[keys + [sub_period_col]].drop_duplicates() if keys \
            else out[[sub_period_col]].drop_duplicates()
        if keys:
            a = anc.merge(combos, on=keys, how="inner")
        else:
            a = anc.merge(combos, how="cross")
        for c in value_cols:
            a[c] = 0.0
        for c in ("curve_id", "curve_version", "curve_scope",
                  "curve_norm_deviation"):
            a[c] = None if c != "curve_norm_deviation" else np.nan
        out = pd.concat([out.drop(columns=["_src"]), a], ignore_index=True)
        out = out.reset_index(drop=True)
        nk = keys + [sub_period_col]
        for c in value_cols:
            _rollup_into(out, c, nk, unit)
        if {"cascaded_quota", "base_quota", "hedge_buffer"} <= set(out.columns):
            out["hedge_buffer"] = (out["cascaded_quota"]
                                   - out["base_quota"]).round(
                                       _cents.decimals(unit))
    else:
        out = out.drop(columns=["_src"], errors="ignore").reset_index(
            drop=True)
    out.attrs = dict(q.attrs)
    out.attrs["cascade_row_keys"] = keys + [sub_period_col] if (
        keys or node_frame) else q.attrs.get("cascade_row_keys")
    out.attrs["blocked"] = _cents.Records(
        pd.concat(blocked).to_dict("records") if blocked else [])
    out.attrs["phase_report"] = [
        {"curve_scope": d["scope"], period_col: p, "curve_id": d["id"],
         "curve_version": d["version"], "n_sub_periods": len(d["subs"]),
         "norm_deviation": d["dev"]} for (s, p), d in table.items()]
    return out
