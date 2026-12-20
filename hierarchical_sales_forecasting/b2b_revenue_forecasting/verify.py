"""
`verify` — one zero-tolerance gate for the territory stage and the person
stage (BFR-14 / BFR-35).
"""
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting.errors import VerificationError
from b2b_revenue_forecasting.pins import _scope_eq
from b2b_revenue_forecasting.uplift import _is_node_frame

_COLS = ["check", "scope", "expected", "actual", "gap", "status"]


class _Acc:
    def __init__(self, unit, tol_units, max_detail=200):
        self.rows: List[Dict[str, Any]] = []
        self.unit, self.tol, self.max = unit, tol_units, max_detail
        self._n: Dict[str, int] = {}

    def add(self, check, scope, expected_u, actual_u, tol=None, note=None):
        gap = int(actual_u) - int(expected_u)
        ok = abs(gap) <= (self.tol if tol is None else tol)
        if not ok:
            self._n[check] = self._n.get(check, 0) + 1
            if self._n[check] > self.max:
                return ok
        self.rows.append({
            "check": check, "scope": scope,
            "expected": _cents.from_units(int(expected_u), self.unit),
            "actual": _cents.from_units(int(actual_u), self.unit),
            "gap": _cents.from_units(gap, self.unit),
            "status": "ok" if ok else "FAIL", **({"note": note}
                                                 if note else {})})
        return ok

    def flag(self, check, scope, ok, expected=None, actual=None, note=None):
        self.rows.append({"check": check, "scope": scope,
                          "expected": expected, "actual": actual,
                          "gap": None, "status": "ok" if ok else "FAIL",
                          **({"note": note} if note else {})})


def verify(
    q: pd.DataFrame,
    targets: Optional[pd.DataFrame] = None,
    *,
    grain: Optional[List[str]] = None,
    marginals: Sequence[str] = (),
    unit: float = 0.01,
    tolerance: float = 0.0,
    signed: bool = True,
    pins: Sequence[Any] = (),
    locks: Sequence[Any] = (),
    floors: Optional[str] = None,
    identities: Sequence[Any] = (),
    excluded: Optional[Dict[str, list]] = None,
    people: Any = None,
    value_col: Optional[str] = None,
    target_col: Optional[str] = None,
    node_cols: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
    downstream: Optional[Mapping[str, pd.DataFrame]] = None,
    raise_on_fail: bool = False,
) -> pd.DataFrame:
    """
    Check a plan against everything it must tie to, in whole units.

    Parameters
    ----------
    q : DataFrame
        A cascade_many / from_leaves node frame, or a flat leaf frame.
    targets : DataFrame
        Plan targets at ``grain`` (+ ``target_col``).
    grain : list[str]
        The hard conservation grain shared by ``q`` and ``targets``.
    marginals : list[str]
        Single dimensions that must also tie on their own.
    tolerance : float
        Allowed absolute gap (default 0 — exact). A negative cell that
        is off by one unit fails exactly like a positive one.
    signed : bool
        False additionally fails any negative leaf.
    pins, locks : constraint satisfaction (a pin may sit within its own
        ``tolerance``). Locks need an explicit ``vector``.
    floors : str
        Leaf column holding floors: no leaf may end below its floor.
    identities : list[Identity]
        total == sum(components) at every node / leaf.
    excluded : {column: [values]}
        Matching leaves must hold exactly 0.
    people : PersonTargets
        Person-stage checks: (1) sum(full-seat) + withheld == territory
        per cell and sub-period, (2) personal targets equal what each
        ``downstream`` consumer frame carries, (3) the financial payload
        is unchanged since the people were attached (checksum), (4)
        people / seat counts agree across outputs — plus multi-credit
        roles tying to their covered cells, checked separately from the
        exclusive family.

    Returns ``DataFrame[check, scope, expected, actual, gap, status]``
    (status "ok" / "FAIL"; ``attrs['ok']`` is the overall verdict).
    Structural checks (every rollup level, pool separation by grain,
    signs) run automatically. ``raise_on_fail=True`` raises
    VerificationError.
    """
    tol_u = _cents.to_units(tolerance, unit)
    acc = _Acc(unit, tol_u)
    node_frame = _is_node_frame(q)
    if value_col is None:
        value_col = ("base_quota" if node_frame else
                     "amount" if "amount" in q.columns else "base_quota")
    keys = list(row_keys if row_keys is not None
                else q.attrs.get("cascade_row_keys") or [])
    if node_frame:
        leaves = q[q["is_leaf"].astype(bool)]
        # ---- every rollup level -----------------------------------------
        ksr = (pd.Series(list(zip(*(q[c] for c in keys))), index=q.index)
               if keys else pd.Series([()] * len(q), index=q.index))
        u = _cents.units_array(q[value_col].to_numpy(), unit)
        sums: Dict[Any, int] = {}
        for k, p, x in zip(ksr, q["parent"], u):
            if p is None or (isinstance(p, float) and p != p):
                continue
            sums[(k, p)] = sums.get((k, p), 0) + int(x)
        n_par, bad = 0, 0
        for k, n, x in zip(ksr, q["node_id"], u):
            s = sums.get((k, n))
            if s is None:
                continue
            n_par += 1
            if abs(s - int(x)) > tol_u:
                bad += 1
                acc.add("rollup", {**dict(zip(keys, k)), "node_id": n},
                        int(x), s)
        acc.flag("rollup_levels", {"parents_checked": n_par}, bad == 0,
                 expected=0, actual=bad)
    else:
        leaves = q
    lu = pd.Series(_cents.units_array(leaves[value_col].to_numpy(), unit),
                   index=leaves.index)
    if not signed:
        neg = int((lu < 0).sum())
        acc.flag("sign", {"negative_leaves": neg}, neg == 0, 0, neg)
    # ---- grain totals + marginals ---------------------------------------
    if targets is not None:
        grain = list(grain or [c for c in targets.columns
                               if c in leaves.columns])
        if target_col is None:
            cand = [c for c in targets.columns if c not in grain
                    and pd.api.types.is_numeric_dtype(targets[c])]
            if len(cand) != 1:
                raise ValueError("verify: pass target_col= (could not "
                                 f"infer it from {list(targets.columns)}).")
            target_col = cand[0]
        miss = [c for c in grain if c not in leaves.columns
                or c not in targets.columns]
        if miss:
            raise ValueError(f"verify: grain columns {miss} must be in both "
                             f"q and targets.")
        tu = pd.Series(_cents.units_array(targets[target_col].to_numpy(),
                                          unit), index=targets.index)

        def tied(cols, name):
            if cols:
                e = tu.groupby([targets[c] for c in cols], sort=False,
                               dropna=False).sum()
                a = lu.groupby([leaves[c] for c in cols], sort=False,
                               dropna=False).sum()
            else:
                e = pd.Series({(): int(tu.sum())})
                a = pd.Series({(): int(lu.sum())})
            idx = list(dict.fromkeys(list(e.index) + list(a.index)))
            for k in idx:
                kk = k if isinstance(k, tuple) else (k,)
                acc.add(name, dict(zip(cols, kk)),
                        int(e.get(k, 0)), int(a.get(k, 0)),
                        note=(None if k in e.index else
                              "no target for this scope"))
        tied(grain, "grain_total")
        for m in marginals:
            if m not in leaves.columns or m not in targets.columns:
                raise ValueError(f"verify: marginal '{m}' must be in both "
                                 f"frames.")
            tied([m], f"marginal:{m}")
        tied([], "grand_total")
    # ---- pins / locks -----------------------------------------------------
    if pins or locks:
        from b2b_revenue_forecasting.solve import _node_mask, \
            _default_node_cols
        if node_frame:
            frame, ncols = q, ["node_id"]
        else:
            frame = leaves
            ncols = node_cols or _default_node_cols(
                leaves, grain or [], {value_col, floors})
        fu = pd.Series(_cents.units_array(frame[value_col].to_numpy(), unit),
                       index=frame.index)
        for i, p in enumerate(pins):
            ref = p.ref or f"pin[{i}]:{p.node}"
            if getattr(p, "status", "approved") == "withdrawn":
                continue
            m = _node_mask(frame, p.node, ncols)
            for c, v in p.scope.items():
                m &= _scope_eq(frame[c], v)
            acc.add("pin", {"ref": ref, **p.scope},
                    _cents.to_units(p.total, unit), int(fu[m].sum()),
                    tol=max(tol_u, _cents.to_units(p.tolerance, unit)))
        for lk in locks:
            if lk.vector is None:
                acc.flag("lock", {"ref": lk.ref}, True,
                         note="skipped: lock has no explicit vector")
                continue
            m = _node_mask(frame, lk.node, ncols)
            sub = frame[m]
            for r in lk.vector.to_dict("records"):
                mm = pd.Series(True, index=sub.index)
                for c in lk.grain:
                    mm &= _scope_eq(sub[c], r[c])
                acc.add("lock", {"ref": lk.ref,
                                 **{c: r[c] for c in lk.grain}},
                        _cents.to_units(r[lk.value_col], unit),
                        int(fu[sub.index[mm]].sum()), tol=0)
    # ---- floors / excluded -------------------------------------------------
    if floors is not None:
        if floors not in leaves.columns:
            raise ValueError(f"verify: floors column '{floors}' not in q.")
        fl = _cents.units_array(pd.to_numeric(
            leaves[floors], errors="coerce").fillna(0.0).to_numpy(), unit)
        below = np.where(lu.to_numpy() < fl)[0]
        acc.flag("floors", {"leaves_below_floor": int(len(below))},
                 len(below) == 0, 0, int(len(below)))
        for j in below[:50]:
            acc.add("floor", {"row": leaves.index[j]}, int(fl[j]),
                    int(lu.iloc[j]), tol=0)
    if excluded:
        m = pd.Series(False, index=leaves.index)
        for c, vals in excluded.items():
            if c in leaves.columns:
                m |= leaves[c].isin(list(vals))
        tot = int(lu[m].abs().sum())
        acc.add("excluded_zero", {"leaves": int(m.sum())}, 0, tot, tol=0)
    # ---- cross-measure identities -----------------------------------------
    for idn in identities:
        mc = idn.measure_col
        frame = q if node_frame else leaves
        fu = pd.Series(_cents.units_array(frame[value_col].to_numpy(), unit),
                       index=frame.index)
        ident = [c for c in (keys if node_frame else
                             [c for c in frame.columns
                              if c not in (value_col, mc)
                              and not pd.api.types.is_float_dtype(frame[c])])
                 if c != mc]
        if node_frame:
            ident = ident + ["node_id"]
        names = list(idn.components) + [idn.gap_name]
        comp = fu[frame[mc].isin(names)].groupby(
            [frame.loc[frame[mc].isin(names), c] for c in ident],
            sort=False, dropna=False).sum()
        tot = fu[frame[mc] == idn.total].groupby(
            [frame.loc[frame[mc] == idn.total, c] for c in ident],
            sort=False, dropna=False).sum()
        nbad = 0
        for k, tv in tot.items():
            cv = int(comp.get(k, 0))
            tl = _cents.to_units(idn.tolerance, unit)
            if abs(int(tv) - cv) > tl:
                nbad += 1
                kk = k if isinstance(k, tuple) else (k,)
                acc.add(f"identity:{idn.total}", dict(zip(ident, kk)), cv,
                        int(tv), tol=tl)
        acc.flag(f"identity:{idn.total}", {"nodes_checked": int(len(tot))},
                 nbad == 0, 0, nbad)
    # ---- people -------------------------------------------------------------
    if people is not None:
        _verify_people(acc, people, leaves if not node_frame else None,
                       downstream, unit)
    out = pd.DataFrame(acc.rows)
    for c in _COLS:
        if c not in out.columns:
            out[c] = None
    out = out[_COLS + [c for c in out.columns if c not in _COLS]]
    ok = not bool((out["status"] == "FAIL").any())
    out.attrs["ok"] = ok
    if raise_on_fail and not ok:
        bad = out[out["status"] == "FAIL"]
        raise VerificationError(
            f"verify: {len(bad)} check(s) failed: "
            f"{bad.head(8)[_COLS].to_dict('records')}", checks=out)
    return out


def _verify_people(acc: _Acc, people, leaf_frame, downstream, unit) -> None:
    from b2b_revenue_forecasting.people import frame_checksum
    m = people.meta
    u = m["unit"]
    tcol = m["territory_col"]
    cell = [tcol] + list(m["dims"])
    lt = people.leaf_targets
    a = people.assigned
    ex = a[a["credit_mode"] == "exclusive"]
    # (1) exclusive family conserves to territories, cell by cell
    # keys go through str() value by value: a missing dimension value
    # (None / NaN) must stay a real key, not drop its rows from the check
    def _k(frame):
        return [frame[c].map(str) for c in cell]
    tu = pd.Series(_cents.units_array(lt[m["value_col"]].to_numpy(), u),
                   index=pd.MultiIndex.from_arrays(_k(lt), names=cell))
    au = pd.Series(_cents.units_array(ex["full_seat"].to_numpy(), u),
                   index=ex.index).groupby(
        _k(ex), sort=False, dropna=False).sum()
    wh = people.withheld
    wu = pd.Series(_cents.units_array(wh["amount"].to_numpy(), u),
                   index=wh.index).groupby(
        _k(wh), sort=False, dropna=False).sum() \
        if len(wh) else pd.Series(dtype="int64")
    nbad = 0
    for k, t in tu.items():
        got = int(au.get(k, 0)) + int(wu.get(k, 0))
        if got != int(t):
            nbad += 1
            acc.add("people:cell_conservation", dict(zip(cell, k)), int(t),
                    got, tol=0)
    acc.flag("people:full_seat_plus_withheld_eq_territory",
             {"cells_checked": int(len(tu)), "family": "exclusive"},
             nbad == 0, 0, nbad)
    acc.add("people:territory_total", {"family": "exclusive"},
            int(tu.sum()), int(au.sum()) + int(wu.sum() if len(wu) else 0),
            tol=0)
    # multi-credit roles: tie to covered cells, never mixed with exclusive
    mu = a[a["credit_mode"] == "multi"]
    for role, g in mu.groupby("role_type", sort=False):
        exp = np.array([_cents.to_units(
            _cents.to_units(t, u) * (s / 100.0) * f, 1.0)
            for t, s, f in zip(g["territory_amount"], g["split_pct"],
                               g["time_fraction"])], dtype=np.int64)
        act = _cents.units_array(g["full_seat"].to_numpy(), u)
        acc.add(f"people:multi_credit:{role}",
                {"rows": int(len(g)), "family": "multi"},
                int(exp.sum()), int(act.sum()), tol=0)
        acc.flag(f"people:multi_credit_rows:{role}", {"rows": int(len(g))},
                 bool((exp == act).all()), 0, int((exp != act).sum()))
    # personal settlement
    if "personal" in a.columns:
        gcols = m.get("settlement_group") or ["person_id"]
        fu = _cents.units_array(a["full_seat"].to_numpy(), u).astype(float)
        raw = fu * a["proration_factor"].to_numpy() * \
            a["ramp_factor"].to_numpy()
        per = _cents.units_array(a["personal"].to_numpy(), u)
        nb = 0
        row_ok = bool((np.abs(per - raw) < 1.0 + 1e-6).all())
        for idx in _cents.group_positions(a, gcols):
            if int(per[idx].sum()) != _cents.to_units(float(raw[idx].sum()),
                                                      1.0):
                nb += 1
        acc.flag("people:personal_settlement",
                 {"groups": gcols, "rows_within_one_unit": row_ok},
                 nb == 0 and row_ok, 0, nb)
    # (3) the financial payload did not change underneath the people
    if leaf_frame is not None:
        cols = [c for c in lt.columns if c in leaf_frame.columns]
        same = (len(cols) == len(lt.columns)
                and frame_checksum(leaf_frame, list(lt.columns))
                == m["source_checksum"])
        acc.flag("people:payload_checksum", {"columns": len(cols)}, same,
                 expected=m["source_checksum"][:16],
                 actual=(frame_checksum(leaf_frame, cols)[:16]
                         if cols else None))
    else:
        acc.flag("people:payload_checksum", {}, frame_checksum(lt)
                 == m["source_checksum"], expected=m["source_checksum"][:16],
                 actual=frame_checksum(lt)[:16])
    # (4) people / seat counts
    af = people.assignments.frame
    terr = set(map(str, lt[tcol]))
    roster = af[af["valid"] & ~af["is_vacant"] & (af["role_type"] != "manager")
                & af["territory_id"].astype(str).isin(terr)]
    acc.flag("people:person_count", {}, True,
             expected=int(roster["person_id"].nunique()),
             actual=int(a["person_id"].nunique()),
             note="roster people on targeted territories vs people with "
                  "rows (a person whose territory is fully withheld has "
                  "none)")
    # (2) downstream consumers carry exactly these personal targets
    amt = "personal" if "personal" in a.columns else "full_seat"
    mine = pd.Series(_cents.units_array(a[amt].to_numpy(), u),
                     index=a.index).groupby(a["person_id"].astype(str),
                                            sort=False).sum()
    for name, df in (downstream or {}).items():
        col = next((c for c in ("personal", "target", "amount", "full_seat")
                    if c in df.columns), None)
        if col is None or "person_id" not in df.columns:
            raise ValueError(f"downstream['{name}'] needs person_id and an "
                             f"amount column.")
        theirs = pd.Series(_cents.units_array(df[col].to_numpy(), u),
                           index=df.index).groupby(
            df["person_id"].astype(str), sort=False).sum()
        nb = 0
        for p in dict.fromkeys(list(mine.index) + list(theirs.index)):
            if int(mine.get(p, 0)) != int(theirs.get(p, 0)):
                nb += 1
                acc.add(f"people:downstream:{name}", {"person_id": p},
                        int(mine.get(p, 0)), int(theirs.get(p, 0)), tol=0)
        acc.flag(f"people:downstream:{name}",
                 {"people": int(len(mine)), "column": col}, nb == 0, 0, nb)
        acc.flag(f"people:downstream_count:{name}", {},
                 len(theirs) == len(mine), int(len(mine)), int(len(theirs)))
