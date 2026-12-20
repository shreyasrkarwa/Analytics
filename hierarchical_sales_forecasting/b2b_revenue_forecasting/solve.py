"""
Joint multi-cell pin solver (BFR-05) with locks (BFR-07), floors (BFR-08),
bounded tolerance reconciliation (BFR-09), minimal conflict sets (BFR-13),
reference stability (BFR-15), tie-out suggestions (BFR-24) and
component decomposition (BFR-26).

The model, per connected component of hard cells, in whole units::

    minimise   sum_i w_i * |x_i - anchor_i|
    subject to sum_{i in cell}  x_i = cell total      (never relaxed)
               sum_{i in lock}  x_i = locked amount   (never relaxed)
               sum_{i in pin}   x_i = pin total  (+/- its tolerance)
               x_i >= floor_i                         (yield per priority)
               x_i integer, sign-preserving

It needs an LP/MIP backend — SciPy's HiGHS interface
(``pip install b2b-revenue-forecasting[solver]``).
"""
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting.errors import (
    BFRWarning, EmptyScopeError, PinConflictError,
)
from b2b_revenue_forecasting.pin_api import Lock, pin_ref
from b2b_revenue_forecasting.pins import Pin, _canon, _scope_eq

_OBJECTIVES = ("min_abs_deviation", "min_relative_deviation",
               "proportional", "min_changes_vs_reference")


class SolveReport(pd.DataFrame):
    """Per-hard-cell solve report. Extra tables ride along as attributes:
    ``pins`` (requested / effective per pin), ``reconciliations`` (pins
    moved inside their tolerance), ``floors`` (shortfalls and what they
    yielded to), ``ledger`` (leaf adjustments with causes) and ``ok``."""
    _metadata = ["pins", "reconciliations", "floors", "ledger", "ok"]

    @property
    def _constructor(self):
        return SolveReport


def _require_scipy():
    try:
        from scipy import optimize, sparse  # noqa: F401
        return optimize, sparse
    except Exception as exc:  # pragma: no cover - exercised without scipy
        raise ImportError(
            "solve_pins / suggest_tie_out need an LP/MIP backend. Install "
            "the optional extra:  pip install "
            "'b2b-revenue-forecasting[solver]'  (SciPy >= 1.9, HiGHS)."
        ) from exc


def _node_mask(df: pd.DataFrame, node: str, node_cols: List[str]) -> pd.Series:
    if node in ("*", None):
        return pd.Series(True, index=df.index)
    m = pd.Series(False, index=df.index)
    for c in node_cols:
        col = df[c]
        if pd.api.types.is_numeric_dtype(col):
            continue
        m |= (col == node)
    if not bool(m.any()):
        cn = _canon(node)
        for c in node_cols:
            m |= (df[c].map(_canon) == cn)
    return m


def _default_node_cols(df, hard_keys, skip):
    out = []
    for c in df.columns:
        if c in skip:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or \
                pd.api.types.is_bool_dtype(df[c]):
            continue
        out.append(c)
    return out


class _Problem:
    """Constraint sets of one solve, resolved to positional row indices."""

    def __init__(self, leaves, hard_keys, pins, locks, value_col, node_cols,
                 floors_col, eligibility_col, unit, reference, signed):
        self.df = leaves.reset_index(drop=True)
        df = self.df
        self.unit = unit
        self.hard_keys = list(hard_keys)
        self.value_col = value_col
        miss = [c for c in self.hard_keys + [value_col] if c not in df.columns]
        if miss:
            raise ValueError(f"solve_pins: columns {miss} not in leaves.")
        skip = set(self.hard_keys) | {value_col, floors_col, eligibility_col}
        self.node_cols = list(node_cols) if node_cols else \
            _default_node_cols(df, hard_keys, skip)
        self.b = _cents.units_array(df[value_col].to_numpy(), unit)
        n = len(df)
        self.n = n
        self.floor = np.zeros(n, dtype=np.int64)
        self.has_floor = np.zeros(n, dtype=bool)
        if floors_col:
            if floors_col not in df.columns:
                raise ValueError(f"floors_col '{floors_col}' not in leaves.")
            f = pd.to_numeric(df[floors_col], errors="coerce").fillna(0.0)
            self.floor = _cents.units_array(f.to_numpy(), unit)
            self.has_floor = self.floor != 0
        self.frozen = np.zeros(n, dtype=bool)
        if eligibility_col:
            if eligibility_col not in df.columns:
                raise ValueError(f"eligibility_col '{eligibility_col}' not "
                                 f"in leaves.")
            self.frozen = ~df[eligibility_col].fillna(False).astype(bool) \
                .to_numpy()
        if (self.b < 0).any() and not signed:
            raise ValueError(
                "solve_pins: negative amounts found. Pass signed=True for "
                "frames cascaded with sign_policy='signed' (each leaf "
                "keeps its sign).")
        self.anchor = self.b.copy()
        if reference is not None:
            self.anchor = self._align_reference(reference)
        # hard cells
        if self.hard_keys:
            codes, uniq = pd.factorize(
                pd.MultiIndex.from_frame(df[self.hard_keys].astype(object)
                                         .where(df[self.hard_keys].notna(),
                                                None)))
            self.cell_of = codes
            self.cell_keys = [dict(zip(self.hard_keys, k if isinstance(
                k, tuple) else (k,))) for k in uniq]
        else:
            self.cell_of = np.zeros(n, dtype=np.int64)
            self.cell_keys = [{}]
        self.n_cells = len(self.cell_keys)
        self.cell_rows = [np.where(self.cell_of == c)[0]
                          for c in range(self.n_cells)]
        # pins
        self.pins: List[Dict[str, Any]] = []
        self.skipped: List[Dict[str, Any]] = []
        seen = {}
        for i, p in enumerate(pins or []):
            ref = pin_ref(p, i)
            if p.ref and p.ref in seen:
                raise PinConflictError(
                    f"Duplicate pin ref '{p.ref}'.", pins=[p.ref])
            seen[ref] = i
            if p.status == "withdrawn":
                self.skipped.append({"pin_ref": ref, "status": "withdrawn"})
                continue
            if p.basis != "base":
                raise ValueError(
                    f"Pin {ref}: solve_pins works on the base layer; "
                    f"convert uplifted / cascaded pins first "
                    f"(bfr.pins_to_base).")
            m = _node_mask(df, p.node, self.node_cols)
            for col, val in p.scope.items():
                isnull = val is None or (isinstance(val, float)
                                         and val != val)
                if isnull and p.null == "wildcard":
                    continue
                if col not in df.columns:
                    raise ValueError(f"Pin {ref}: scope column '{col}' not "
                                     f"in leaves.")
                if col in p.coerce and not isnull:
                    val = p.coerce[col](val)
                m &= _scope_eq(df[col], val)
            rows = np.where(m.to_numpy())[0]
            if not len(rows):
                if p.on_empty == "skip":
                    self.skipped.append({"pin_ref": ref,
                                         "status": "skipped_empty"})
                    continue
                raise EmptyScopeError(
                    f"Pin {ref}: node '{p.node}' with scope {p.scope} "
                    f"matches no leaf rows.", pins=[ref],
                    cell=dict(p.scope))
            if p.total < 0 and not signed:
                raise ValueError(f"Pin {ref}: negative total needs "
                                 f"signed=True.")
            self.pins.append({"ref": ref, "rows": rows,
                              "total": _cents.to_units(p.total, unit),
                              "tol": _cents.to_units(p.tolerance, unit),
                              "pin": p, "status": "applied"})
        # locks -> one equality per grain tuple
        self.locks: List[Dict[str, Any]] = []
        for lk in locks or []:
            if lk.basis != "base":
                raise ValueError(f"Lock {lk.ref}: solve_pins enforces base "
                                 f"locks.")
            m = _node_mask(df, lk.node, self.node_cols)
            rows = np.where(m.to_numpy())[0]
            if not len(rows):
                raise EmptyScopeError(
                    f"Lock {lk.ref}: node '{lk.node}' matches no leaf rows "
                    f"— re-key it after a hierarchy change (bfr.remap).",
                    locks=[lk.ref])
            miss = [c for c in lk.grain if c not in df.columns]
            if miss:
                raise ValueError(f"Lock {lk.ref}: grain columns {miss} not "
                                 f"in leaves.")
            if lk.grain:
                tup = [tuple(_canon(v) for v in r) for r in
                       df.loc[rows, lk.grain].itertuples(index=False)]
            else:
                tup = [()] * len(rows)
            groups: Dict[tuple, List[int]] = {}
            for r, t in zip(rows, tup):
                groups.setdefault(t, []).append(int(r))
            want = None
            if lk.vector is not None:
                want = {tuple(_canon(r[c]) for c in lk.grain):
                        _cents.to_units(r[lk.value_col], unit)
                        for r in lk.vector.to_dict("records")}
                ghost = [k for k in want if k not in groups and want[k] != 0]
                if ghost:
                    raise PinConflictError(
                        f"Lock {lk.ref}: vector tuples {ghost[:5]} match no "
                        f"leaf rows.", locks=[lk.ref],
                        cell=dict(zip(lk.grain, ghost[0])))
            for t, rs in groups.items():
                rs = np.array(rs)
                tot = int(self.b[rs].sum()) if want is None \
                    else int(want.get(t, 0))
                self.locks.append({"ref": lk.ref, "rows": rs, "total": tot,
                                   "tuple": dict(zip(lk.grain, t))})
        # a pin on exactly a locked set
        lock_sets = {tuple(l["rows"].tolist()): l for l in self.locks}
        by_ref: Dict[str, List[Dict[str, Any]]] = {}
        for l in self.locks:
            by_ref.setdefault(l["ref"], []).append(l)
        union = {ref: (tuple(sorted(set(np.concatenate(
            [l["rows"] for l in ls]).tolist()))), sum(l["total"] for l in ls))
            for ref, ls in by_ref.items()}
        for p in self.pins:
            key = tuple(p["rows"].tolist())
            hit = lock_sets.get(key)
            tot = hit["total"] if hit else None
            if hit is None:
                srt = tuple(sorted(key))
                for ref, (rs, t) in union.items():
                    if rs == srt:
                        tot, hit = t, {"ref": ref}
            if hit is not None:
                p["status"] = ("ignored_locked" if tot != p["total"]
                               else "applied_locked")
                p["lock"] = hit["ref"]

    def _align_reference(self, reference):
        df = self.df
        vc = self.value_col
        if vc not in reference.columns:
            raise ValueError(f"reference needs the '{vc}' column.")
        on = [c for c in df.columns if c in reference.columns and c != vc
              and not pd.api.types.is_float_dtype(df[c])]
        if not on:
            raise ValueError("reference shares no key columns with leaves.")
        ref = reference[on + [vc]].drop_duplicates(on)
        mg = df[on].merge(ref, on=on, how="left")
        out = self.b.copy()
        has = mg[vc].notna().to_numpy()
        out[has] = _cents.units_array(mg.loc[has, vc].to_numpy(), self.unit)
        return out

    # connected components of hard cells linked by pins / locks
    def components(self, mode: str) -> List[List[int]]:
        if mode == "none":
            return [list(range(self.n_cells))]
        par = list(range(self.n_cells))

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        if mode == "by_component":
            for cons in self.active_pins() + self.locks:
                cs = np.unique(self.cell_of[cons["rows"]])
                for c in cs[1:]:
                    ra, rb = find(int(cs[0])), find(int(c))
                    if ra != rb:
                        par[rb] = ra
        groups: Dict[int, List[int]] = {}
        for c in range(self.n_cells):
            groups.setdefault(find(c), []).append(c)
        return list(groups.values())

    def active_pins(self):
        return [p for p in self.pins if p["status"] != "ignored_locked"]

    def split_by_cell(self):
        """decompose='by_hard_cell': pins spanning cells are pre-split
        proportional to the baseline so every cell solves alone."""
        new = []
        for p in self.pins:
            cs = np.unique(self.cell_of[p["rows"]])
            if len(cs) <= 1 or p["status"] == "ignored_locked":
                new.append(p)
                continue
            base = [int(self.b[p["rows"][self.cell_of[p["rows"]] == c]].sum())
                    for c in cs]
            al = _cents.allocate_units(base, p["total"],
                                       keys=[str(c) for c in cs])
            for c, a in zip(cs, al):
                q = dict(p)
                q["rows"] = p["rows"][self.cell_of[p["rows"]] == c]
                q["total"] = int(a)
                q["part_of"] = p["ref"]
                new.append(q)
        self.pins = new


def _solve_component(P: _Problem, cells: List[int], objective: str,
                     time_limit_s: Optional[float], signed: bool,
                     rounding_policy: str, max_corr_units: int,
                     relax_floors: bool, exceptions: set,
                     elastic: Optional[str] = None,
                     drop: Optional[set] = None,
                     integer: bool = True,
                     pin_scale: bool = False,
                     spread: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Build and solve one component. ``elastic='pins'`` lets every pin
    slip at a cost (tie-out / residual); ``drop`` removes constraints by
    id (conflict-set search); ``integer=False`` is the fast LP used for
    feasibility probes."""
    optimize, sparse = _require_scipy()
    rows = np.concatenate([P.cell_rows[c] for c in cells])
    n = len(rows)
    pos = {int(r): j for j, r in enumerate(rows)}
    b = P.b[rows].astype(float)
    anchor = P.anchor[rows].astype(float)
    drop = drop or set()
    in_comp = set(rows.tolist())
    pins = [p for p in P.active_pins()
            if int(p["rows"][0]) in in_comp and ("p", id(p)) not in drop]
    locks = [l for l in P.locks if int(l["rows"][0]) in in_comp
             and ("l", id(l)) not in drop]
    # ---- variables: y (n) | d (n) | e+ e- (per elastic pin) | s (floors)
    floor = P.floor[rows].astype(float)
    has_floor = P.has_floor[rows].copy()
    for p in pins:
        if p["ref"] in exceptions:
            for r in p["rows"]:
                has_floor[pos[int(r)]] = False
    use_floor = has_floor & (("f", 0) not in drop)
    tol = []
    for p in pins:
        if elastic == "pins":
            tol.append(None)                         # free slack, costed
        elif rounding_policy == "min_correction":
            tol.append(p["tol"] if p["tol"] > 0 else max_corr_units)
        else:
            tol.append(p["tol"])
    e_idx = [k for k, t in enumerate(tol) if t is None or t > 0]
    ne = len(e_idx)
    s_rows = np.where(use_floor)[0] if relax_floors else np.array([], int)
    ns = len(s_rows)
    nk = 1 if pin_scale else 0
    ng = n if spread is not None else 0
    nv = 2 * n + 2 * ne + ns + 2 * nk + ng
    oy, od, oe, os_, ok_ = 0, n, 2 * n, 2 * n + 2 * ne, 2 * n + 2 * ne + ns
    og = ok_ + 2 * nk
    lb = np.full(nv, 0.0)
    ub = np.full(nv, np.inf)
    # y bounds: keep sign, respect floors, freeze ineligible
    lo = np.where(b >= 0, 0.0, -np.inf) if signed else np.zeros(n)
    hi = np.where(b < 0, 0.0, np.inf) if signed else np.full(n, np.inf)
    if not relax_floors:
        lo = np.where(use_floor, np.maximum(lo, floor), lo)
    fr = P.frozen[rows]
    lb[oy:oy + n] = np.where(fr, 0.0, lo - b)
    ub[oy:oy + n] = np.where(fr, 0.0, hi - b)
    for j, k in enumerate(e_idx):
        cap = np.inf if tol[k] is None else float(tol[k])
        ub[oe + 2 * j] = cap
        ub[oe + 2 * j + 1] = cap
    A_r, A_c, A_v, lo_c, hi_c = [], [], [], [], []
    ncon = 0

    def add(cols, vals, lo_, hi_):
        nonlocal ncon
        A_r.extend([ncon] * len(cols))
        A_c.extend(cols)
        A_v.extend(vals)
        lo_c.append(lo_)
        hi_c.append(hi_)
        ncon += 1
    for c in cells:                                   # hard conservation
        js = [pos[int(r)] for r in P.cell_rows[c]]
        add(js, [1.0] * len(js), 0.0, 0.0)
    for l in locks:
        js = [pos[int(r)] for r in l["rows"]]
        rhs = l["total"] - float(P.b[l["rows"]].sum())
        add(js, [1.0] * len(js), rhs, rhs)
    emap = {k: j for j, k in enumerate(e_idx)}
    for k, p in enumerate(pins):
        js = [pos[int(r)] for r in p["rows"]]
        cols, vals = list(js), [1.0] * len(js)
        rhs = p["total"] - float(P.b[p["rows"]].sum())
        if k in emap and not pin_scale:
            j = emap[k]
            cols += [oe + 2 * j, oe + 2 * j + 1]
            vals += [-1.0, 1.0]                       # sum y - e+ + e- = rhs
        if pin_scale:                # pin total = T * (1 + k+ - k-)
            cols += [ok_, ok_ + 1]
            vals += [-float(p["total"]), float(p["total"])]
        add(cols, vals, rhs, rhs)
    for j in range(n):                                # d >= |b + y - anchor|
        off = b[j] - anchor[j]
        add([oy + j, od + j], [1.0, -1.0], -np.inf, -off)
        add([oy + j, od + j], [-1.0, -1.0], -np.inf, off)
    for q, j in enumerate(s_rows):                    # s >= floor - x
        add([oy + j, os_ + q], [1.0, 1.0], floor[j] - b[j], np.inf)
    if ng:                                 # g >= |b + y - proportional|
        sp = spread[rows].astype(float)
        for j in range(n):
            off = b[j] - sp[j]
            add([oy + j, og + j], [1.0, -1.0], -np.inf, -off)
            add([oy + j, og + j], [-1.0, -1.0], -np.inf, off)
    if objective == "min_relative_deviation":
        w = 1.0 / np.maximum(np.abs(anchor), 1.0)
    else:
        w = np.ones(n)
    c_obj = np.zeros(nv)
    stage = ("scale" if nk else "slack" if (ne and not pin_scale)
             else "floor" if ns else "dev")
    if stage == "scale":
        c_obj[ok_:ok_ + 2] = 1.0
        ub[ok_ + 1] = 1.0
    elif stage in ("slack", "floor"):
        if ne:
            c_obj[oe:oe + 2 * ne] = 1.0
        if ns:
            c_obj[os_:os_ + ns] = 1.0
    else:
        c_obj[od:od + n] = w
    integrality = np.zeros(nv)
    if integer:
        integrality[oy:oy + n] = 1
        integrality[oe:oe + 2 * ne] = 1
    A = sparse.csr_matrix((A_v, (A_r, A_c)), shape=(ncon, nv))
    cons = optimize.LinearConstraint(A, np.array(lo_c), np.array(hi_c))
    opts: Dict[str, Any] = {"disp": False}
    if time_limit_s is not None:
        opts["time_limit"] = float(time_limit_s)
    t0 = time.time()

    holds: List[Any] = []

    def run(c_vec, extra=None):
        cs = [cons] + holds + ([extra] if extra is not None else [])
        return optimize.milp(c_vec, constraints=cs, integrality=integrality,
                             bounds=optimize.Bounds(lb, ub), options=opts)
    res = run(c_obj)
    out: Dict[str, Any] = {"rows": rows, "pins": pins, "locks": locks,
                           "status": "infeasible", "y": None,
                           "time": 0.0, "e": {}, "s": {}, "k": 0.0}

    def st(r):
        if r.status == 1:
            return "timeout"
        if r.status in (2, 3) or r.x is None:
            return "infeasible"
        return "solved" if r.status == 0 else "infeasible"
    status = st(res)
    if status == "solved" and stage != "dev":
        # lexicographic second stage: hold the first optimum, then
        # minimise deviation from the anchor
        opt1 = float(res.fun)
        row = np.zeros(nv)
        row[c_obj != 0] = 1.0
        hold = optimize.LinearConstraint(
            sparse.csr_matrix(row), -np.inf, opt1 + (0.5 if integer and
                                                     stage != "scale"
                                                     else 1e-9 + abs(opt1)
                                                     * 1e-9))
        c2 = np.zeros(nv)
        c2[od:od + n] = w
        res2 = run(c2, hold)
        if st(res2) == "solved":
            res = res2
            holds.append(hold)
        elif st(res2) == "timeout":
            status = "timeout"
    if status == "solved" and ng and integer:
        # final tie-break: among the minimum-movement solutions take the
        # one closest to a proportional spread (never one arbitrary leaf)
        dev = float(np.dot(w, np.abs(b + np.rint(res.x[oy:oy + n])
                                     - anchor)))
        row = np.zeros(nv)
        row[od:od + n] = w
        holds.append(optimize.LinearConstraint(
            sparse.csr_matrix(row), -np.inf, dev + 0.25))
        c3 = np.zeros(nv)
        c3[og:og + n] = 1.0
        res3 = run(c3)
        if st(res3) == "solved":
            res = res3
    out["time"] = time.time() - t0
    out["status"] = status
    if status != "solved":
        return out
    x = res.x
    y = np.rint(x[oy:oy + n]).astype(np.int64) if integer else x[oy:oy + n]
    out["y"] = y
    out["objective"] = float(np.abs(b + y - anchor).sum())
    for k, j in emap.items():
        ev = x[oe + 2 * j] - x[oe + 2 * j + 1]
        out["e"][id(pins[k])] = int(np.rint(ev)) if integer else float(ev)
    for q, j in enumerate(s_rows):
        sv = x[os_ + q]
        if sv > 1e-6:
            out["s"][int(rows[j])] = sv
    if nk:
        out["k"] = float(x[ok_] - x[ok_ + 1])
    if integer:                       # exact verification in integers
        xi = P.b[rows] + y
        for c in cells:
            js = [pos[int(r)] for r in P.cell_rows[c]]
            if int(y[js].sum()) != 0:
                out["status"] = "infeasible"
        for l in locks:
            js = [pos[int(r)] for r in l["rows"]]
            if int(xi[js].sum()) != l["total"]:
                out["status"] = "infeasible"
        if not pin_scale:
            for k, p in enumerate(pins):
                js = [pos[int(r)] for r in p["rows"]]
                e = out["e"].get(id(p), 0)
                if int(xi[js].sum()) != p["total"] + e:
                    out["status"] = "infeasible"
    return out


def _conflict_set(P, cells, signed, max_probe: int = 400):
    """Deletion filter -> an irreducible infeasible subset of
    pins / locks / floors (hard-cell conservation is never dropped)."""
    in_comp = set(np.concatenate([P.cell_rows[c] for c in cells]).tolist())
    pins = [p for p in P.active_pins() if int(p["rows"][0]) in in_comp]
    locks = [l for l in P.locks if int(l["rows"][0]) in in_comp]
    items = [("p", id(p)) for p in pins] + [("l", id(l)) for l in locks]
    has_f = bool(P.has_floor[list(in_comp)].any())
    if has_f:
        items.append(("f", 0))
    if len(items) > max_probe:
        return ([p["ref"] for p in pins], sorted({l["ref"] for l in locks}),
                has_f, False)
    keep = list(items)

    def infeasible(active):
        dropped = set(items) - set(active)
        r = _solve_component(P, cells, "min_abs_deviation", None, signed,
                             "exact", 0, False, set(), drop=dropped,
                             integer=False)
        return r["status"] != "solved"
    for it in list(items):
        trial = [k for k in keep if k != it]
        if infeasible(trial):
            keep = trial
    kp = {k[1] for k in keep if k[0] == "p"}
    kl = {k[1] for k in keep if k[0] == "l"}
    return ([p["ref"] for p in pins if id(p) in kp],
            sorted({l["ref"] for l in locks if id(l) in kl}),
            ("f", 0) in keep, True)


def _ipf_anchor(P: _Problem, iters: int = 200) -> np.ndarray:
    """objective='proportional': an IPF warm preference — every set is
    rescaled to its total in turn, so baseline mix is kept inside every
    intersection and zeros stay zero."""
    x = P.b.astype(float).copy()
    sets = [(l["rows"], float(l["total"])) for l in P.locks] + \
           [(p["rows"], float(p["total"])) for p in P.active_pins()] + \
           [(P.cell_rows[c], float(P.b[P.cell_rows[c]].sum()))
            for c in range(P.n_cells)]
    for rows, tot in sets:                 # seed all-zero sets with money
        if tot != 0 and float(np.abs(x[rows]).sum()) == 0:
            x[rows] = tot / len(rows)
    for _ in range(iters):
        worst = 0.0
        for rows, tot in sets:
            s = float(x[rows].sum())
            if s != 0:
                x[rows] *= tot / s
                worst = max(worst, abs(s - tot))
        if worst < 0.25:
            break
    return np.rint(x).astype(np.int64)


def solve_pins(
    leaves: pd.DataFrame,
    hard_keys: List[str],
    pins: Sequence[Pin],
    locks: Sequence[Lock] = (),
    floors_col: Optional[str] = None,
    eligibility_col: Optional[str] = None,
    objective: str = "min_abs_deviation",
    unit: float = 0.01,
    time_limit_s: Optional[float] = None,
    backend: str = "highs",
    *,
    value_col: Optional[str] = None,
    node_cols: Optional[List[str]] = None,
    priority: Tuple[str, ...] = ("lock", "pin", "floor"),
    floor_exceptions: Sequence[Any] = (),
    rounding_policy: str = "exact",
    max_correction_per_pin: float = 0.99,
    fallback: str = "local",
    reference: Optional[pd.DataFrame] = None,
    decompose: str = "by_component",
    warm_start: Optional[pd.DataFrame] = None,
    n_jobs: int = 1,
    signed: bool = False,
) -> Tuple[pd.DataFrame, "SolveReport"]:
    """
    Solve every pin, lock and floor of a plan JOINTLY, in whole units.

    Parameters
    ----------
    leaves : DataFrame
        Leaf grain: the ``hard_keys``, any number of soft-split columns
        (segment, sub-region, team, leaf id ...) and the amount
        (``value_col``; default "amount", else "base_quota").
        ``bfr.to_leaves(quotas_long)`` produces it from a cascade.
    hard_keys : list[str]
        The hard conservation grain. Every hard cell's total is
        conserved exactly; everything inside it is a recommendation that
        pins may reshape.
    pins : list[Pin]
        ``Pin.node`` is matched against the soft-split columns
        (``node_cols``; default: every non-numeric, non-hard column) and
        ``Pin.scope`` narrows it — so pins on different splits may
        overlap freely. ``Pin("*", total, scope={...})`` pins a pure
        scope. ``Pin.tolerance`` bounds how far the effective total may
        sit from the requested one.
    locks : list[Lock]
        Equality per ``Lock.grain`` tuple; never relaxed.
    floors_col : str, optional
        Leaf floors (committed reserves). See ``priority``.
    eligibility_col : str, optional
        Boolean column; False rows are frozen at their baseline.
    objective
        "min_abs_deviation" (default), "min_relative_deviation",
        "proportional" (IPF preference, then nearest integers) or
        "min_changes_vs_reference" (stay on ``reference`` cents).
    priority, floor_exceptions  (BFR-08)
        Only ("lock", "pin", "floor") is supported. A pin set BELOW the
        floors it covers raises with both refs unless its ref is listed
        in ``floor_exceptions``. A floor made unreachable by a
        combination of locks / pins yields — the report lists each
        ``floor_shortfall`` and what it ``yielded_to``.
    rounding_policy, max_correction_per_pin  (BFR-09)
        "exact" — pins hold exactly (or within their own ``tolerance``).
        "min_correction" — every pin may move by up to its tolerance
        (default ``max_correction_per_pin``) and the TOTAL absolute
        correction is minimised first. Locks and hard cells never move.
    fallback  (BFR-09)
        "local" (default) — an unsolvable component is left at its
        baseline and reported; the others still solve. "global" — raise
        PinConflictError.
    reference, warm_start  (BFR-15 / BFR-26)
        Previously published leaves. With
        ``objective="min_changes_vs_reference"`` unaffected leaves keep
        their published cents exactly. A ``warm_start`` that already
        satisfies a component is accepted without solving.
    decompose  (BFR-26)
        "by_component" (default) solves independent groups of hard cells
        separately — a timeout fails closed for that component only.
        "by_hard_cell" pre-splits pins that span cells; "none" solves
        everything at once.

    Returns
    -------
    (leaves_out, report)
        ``leaves_out`` — a copy with the solved amounts.
        ``report`` — one row per hard cell: status in {solved,
        unchanged, infeasible, timeout}, the minimal conflicting set
        (``conflict_pins`` / ``conflict_locks`` / ``conflict_floors``),
        ``residual`` and solve time; plus ``report.pins``,
        ``report.reconciliations``, ``report.floors``, ``report.ledger``
        and ``report.ok``.
    """
    if objective not in _OBJECTIVES:
        raise ValueError(f"objective must be one of {_OBJECTIVES}.")
    if tuple(priority) != ("lock", "pin", "floor"):
        raise ValueError("Only priority=('lock', 'pin', 'floor') is "
                         "supported.")
    if rounding_policy not in ("exact", "min_correction"):
        raise ValueError("rounding_policy must be 'exact' or "
                         "'min_correction'.")
    if fallback not in ("local", "global"):
        raise ValueError("fallback must be 'local' or 'global'.")
    if decompose not in ("by_hard_cell", "by_component", "none"):
        raise ValueError("decompose must be 'by_hard_cell', 'by_component' "
                         "or 'none'.")
    if backend not in ("highs", "scipy", "auto"):
        raise ValueError("backend must be 'highs' (SciPy's HiGHS).")
    if objective == "min_changes_vs_reference" and reference is None:
        raise ValueError("objective='min_changes_vs_reference' needs "
                         "reference=<previously published leaves>.")
    _require_scipy()
    if value_col is None:
        value_col = ("amount" if "amount" in leaves.columns else "base_quota")
    P = _Problem(leaves, hard_keys, list(pins), list(locks), value_col,
                 node_cols, floors_col, eligibility_col, unit,
                 reference if objective == "min_changes_vs_reference"
                 else None, signed)
    if decompose == "by_hard_cell":
        P.split_by_cell()
    if objective == "proportional":
        P.anchor = _ipf_anchor(P)
    exceptions = set()
    for ex in floor_exceptions or ():
        exceptions.add(ex if isinstance(ex, str) else ex[0])
    # ---- a pin below the floors it covers ------------------------------
    for p in P.active_pins():
        fsum = int(P.floor[p["rows"]][P.has_floor[p["rows"]]].sum())
        if fsum > p["total"] + p["tol"] and p["ref"] not in exceptions \
                and p.get("part_of") not in exceptions:
            cell = P.cell_keys[int(P.cell_of[p["rows"][0]])]
            raise PinConflictError(
                f"Pin {p['ref']} ({_cents.from_units(p['total'], unit):,.2f}) "
                f"is below the floors it covers "
                f"({_cents.from_units(fsum, unit):,.2f}) in {cell}. List "
                f"the pin in floor_exceptions to approve it.",
                cell=cell, pins=[p["ref"]], floors=[floors_col or "floor"],
                residual=_cents.from_units(fsum - p["total"], unit))
    warm = None
    if warm_start is not None:
        Pw = _Problem(leaves, hard_keys, [], [], value_col, node_cols,
                      None, None, unit, warm_start, True)
        warm = Pw.anchor
    comps = P.components(decompose)
    spread = (_ipf_anchor(P) if objective in ("min_abs_deviation",
                                              "min_relative_deviation")
              else None)
    x = P.b.copy()
    max_corr = _cents.to_units(max_correction_per_pin, unit)
    cell_rep: Dict[int, Dict[str, Any]] = {}
    eff: Dict[int, int] = {}
    floors_rep: List[Dict[str, Any]] = []
    cause_comp: Dict[int, List[str]] = {}

    def work(ci, cells):
        rows = np.concatenate([P.cell_rows[c] for c in cells])
        in_comp = set(rows.tolist())
        cpins = [p for p in P.active_pins() if int(p["rows"][0]) in in_comp]
        clocks = [l for l in P.locks if int(l["rows"][0]) in in_comp]
        info = {"status": "unchanged", "conflict_pins": [],
                "conflict_locks": [], "conflict_floors": False,
                "residual": 0.0, "time": 0.0, "n_pins": len(cpins),
                "n_locks": len(clocks), "component": ci}
        res = None
        if not cpins and not clocks and not (
                P.has_floor[rows] & (P.b[rows] < P.floor[rows])).any() \
                and not (objective == "min_changes_vs_reference"
                         and (P.anchor[rows] != P.b[rows]).any()):
            return info, None
        if warm is not None:                     # accept a valid warm start
            cand = warm[rows]
            okw = True
            for c in cells:
                okw &= int(warm[P.cell_rows[c]].sum()) == \
                    int(P.b[P.cell_rows[c]].sum())
            for l in clocks:
                okw &= int(warm[l["rows"]].sum()) == l["total"]
            for p in cpins:
                okw &= abs(int(warm[p["rows"]].sum()) - p["total"]) <= p["tol"]
            okw &= not (P.has_floor[rows] & (cand < P.floor[rows])).any()
            okw &= not (cand < 0).any() or signed
            if okw:
                info["status"] = "solved"
                info["warm_start"] = True
                return info, {"rows": rows, "y": cand - P.b[rows],
                              "pins": cpins, "e": {id(p): int(
                                  warm[p["rows"]].sum()) - p["total"]
                                  for p in cpins}, "s": {}}
        res = _solve_component(P, cells, objective, time_limit_s, signed,
                               rounding_policy, max_corr, False, exceptions,
                               spread=spread)
        info["time"] = res["time"]
        if res["status"] == "infeasible" and P.has_floor[rows].any():
            r2 = _solve_component(P, cells, objective, time_limit_s, signed,
                                  rounding_policy, max_corr, True,
                                  exceptions, spread=spread)
            info["time"] += r2["time"]
            if r2["status"] == "solved":
                res = r2
                res["floors_relaxed"] = True
        info["status"] = res["status"]
        if res["status"] == "infeasible":
            cp, cl, cf, minimal = _conflict_set(P, cells, signed)
            el = _solve_component(P, cells, "min_abs_deviation", None,
                                  signed, "exact", 0, False, exceptions,
                                  elastic="pins", integer=False)
            resid = (sum(abs(v) for v in el["e"].values())
                     if el["status"] == "solved" else float("nan"))
            info.update(conflict_pins=cp, conflict_locks=cl,
                        conflict_floors=cf, minimal=minimal,
                        residual=_cents.from_units(int(round(resid)), unit)
                        if resid == resid else float("nan"))
            return info, None
        if res["status"] != "solved":
            return info, None
        return info, res

    jobs = list(enumerate(comps))
    if n_jobs and n_jobs > 1 and len(jobs) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=int(n_jobs)) as ex:
            results = list(ex.map(lambda a: work(*a), jobs))
    else:
        results = [work(*a) for a in jobs]
    for (ci, cells), (info, res) in zip(jobs, results):
        for c in cells:
            cell_rep[c] = info
        if res is None:
            continue
        rows = res["rows"]
        x[rows] = P.b[rows] + np.asarray(res["y"], dtype=np.int64)
        for p in res["pins"]:
            eff[id(p)] = p["total"] + int(res["e"].get(id(p), 0))
        refs = [p["ref"] for p in res["pins"]]
        for r in rows:
            cause_comp[int(r)] = refs
        if res.get("floors_relaxed") or res.get("s"):
            lk = [l for l in P.locks if int(l["rows"][0]) in set(rows.tolist())]
            for r in rows:
                if P.has_floor[r] and x[r] < P.floor[r]:
                    floors_rep.append({
                        **P.cell_keys[int(P.cell_of[r])],
                        **{c: P.df.at[int(r), c] for c in P.node_cols[:3]},
                        "floor": _cents.from_units(int(P.floor[r]), unit),
                        "amount": _cents.from_units(int(x[r]), unit),
                        "floor_shortfall": _cents.from_units(
                            int(P.floor[r] - x[r]), unit),
                        "yielded_to": "lock" if lk else "pin"})
    for p in P.active_pins():                    # approved exceptions
        if p["ref"] in exceptions:
            for r in p["rows"]:
                if P.has_floor[r] and x[r] < P.floor[r]:
                    floors_rep.append({
                        **P.cell_keys[int(P.cell_of[r])],
                        **{c: P.df.at[int(r), c] for c in P.node_cols[:3]},
                        "floor": _cents.from_units(int(P.floor[r]), unit),
                        "amount": _cents.from_units(int(x[r]), unit),
                        "floor_shortfall": _cents.from_units(
                            int(P.floor[r] - x[r]), unit),
                        "yielded_to": f"pin:{p['ref']} (exception)"})
    out = P.df.copy()
    out[value_col] = _cents.from_units(x, unit)
    out.index = leaves.index
    out.attrs = dict(leaves.attrs)
    # ---- report ---------------------------------------------------------
    rep_rows = []
    for c in range(P.n_cells):
        info = cell_rep[c]
        rep_rows.append({
            **P.cell_keys[c], "component": info["component"],
            "status": info["status"], "n_leaves": int(len(P.cell_rows[c])),
            "n_pins": info["n_pins"], "n_locks": info["n_locks"],
            "conflict_pins": list(info["conflict_pins"]),
            "conflict_locks": list(info["conflict_locks"]),
            "conflict_floors": bool(info["conflict_floors"]),
            "residual": info["residual"],
            "total": _cents.from_units(int(x[P.cell_rows[c]].sum()), unit),
            "solve_time_s": round(info["time"], 4)})
    report = SolveReport(rep_rows)
    pin_rows = []
    for p in P.pins:
        cells_ = np.unique(P.cell_of[p["rows"]])
        sts = {cell_rep[int(c)]["status"] for c in cells_}
        if p["status"] == "ignored_locked":
            status, e_tot = "ignored_locked", int(x[p["rows"]].sum())
        elif sts <= {"solved"}:
            status, e_tot = "applied", int(x[p["rows"]].sum())
        else:
            status, e_tot = ("infeasible" if "infeasible" in sts
                             else "timeout"), int(x[p["rows"]].sum())
        pin_rows.append({
            "pin_ref": p.get("part_of", p["ref"]), "node": p["pin"].node,
            "scope": dict(p["pin"].scope),
            "requested": _cents.from_units(p["total"], unit),
            "effective": _cents.from_units(e_tot, unit),
            "delta": _cents.from_units(e_tot - p["total"], unit),
            "status": status, "policy": rounding_policy,
            "lock": p.get("lock")})
    for s in P.skipped:
        pin_rows.append({**s, "node": None, "scope": None,
                         "requested": np.nan, "effective": np.nan,
                         "delta": np.nan, "policy": rounding_policy,
                         "lock": None})
    report.pins = pd.DataFrame(pin_rows)
    report.reconciliations = (
        report.pins[(report.pins["status"] == "applied")
                    & (report.pins["delta"].fillna(0) != 0)]
        [["pin_ref", "requested", "effective", "delta", "policy"]]
        .reset_index(drop=True) if len(pin_rows) else pd.DataFrame(
            columns=["pin_ref", "requested", "effective", "delta", "policy"]))
    report.floors = pd.DataFrame(floors_rep)
    # ---- ledger with causes (BFR-18 / BFR-25) ---------------------------
    led = []
    ch = np.where(x != P.b)[0]
    if len(ch):
        owner: Dict[int, Tuple[int, str]] = {}
        for p in P.active_pins():
            if int(x[p["rows"]].sum()) == int(P.b[p["rows"]].sum()):
                continue
            for r in p["rows"]:
                cur = owner.get(int(r))
                if cur is None or len(p["rows"]) < cur[0]:
                    owner[int(r)] = (len(p["rows"]), f"pin:{p['ref']}")
        lock_of = {}
        for l in P.locks:
            for r in l["rows"]:
                lock_of.setdefault(int(r), l["ref"])
        for r in ch:
            r = int(r)
            if r in owner:
                cause = owner[r][1]
            elif P.has_floor[r] and P.b[r] < P.floor[r] <= x[r]:
                cause = "floor"
            else:
                refs = cause_comp.get(r, [])
                if refs:
                    cause = "absorb_from:" + "+".join(refs[:5]) + (
                        f"+{len(refs) - 5} more" if len(refs) > 5 else "")
                elif r in lock_of:
                    cause = f"lock:{lock_of[r]}"
                else:
                    cause = "reference" if reference is not None \
                        else "rounding"
            led.append({**P.cell_keys[int(P.cell_of[r])],
                        **{c: P.df.at[r, c] for c in P.node_cols},
                        "row": leaves.index[r],
                        "before": _cents.from_units(int(P.b[r]), unit),
                        "after": _cents.from_units(int(x[r]), unit),
                        "delta": _cents.from_units(int(x[r] - P.b[r]), unit),
                        "cause": cause})
    report.ledger = pd.DataFrame(led)
    bad = report[report["status"].isin(["infeasible", "timeout"])]
    report.ok = not len(bad)
    out.attrs["ledger"] = _cents.Records(led)
    if len(bad):
        first = bad.iloc[0]
        cell = {k: first[k] for k in P.hard_keys}
        msg = (f"solve_pins: {len(bad)} hard cell(s) could not be solved "
               f"({dict(bad['status'].value_counts())}); first {cell}: "
               f"conflicting pins {first['conflict_pins']}, locks "
               f"{first['conflict_locks']}"
               + (", floors" if first["conflict_floors"] else "")
               + f", residual {first['residual']}.")
        if fallback == "global":
            raise PinConflictError(
                msg, cell=cell, pins=list(first["conflict_pins"]),
                locks=list(first["conflict_locks"]),
                floors=[floors_col] if first["conflict_floors"] else [],
                residual=first["residual"] if first["residual"] ==
                first["residual"] else 0.0)
        warnings.warn(msg + " Those cells were left at their baseline "
                      "(fallback='local'); see the report.", BFRWarning,
                      stacklevel=2)
    return out, report


def suggest_tie_out(
    leaves: pd.DataFrame,
    pins: Sequence[Pin],
    locks: Sequence[Lock] = (),
    floors_col: Optional[str] = None,
    hard_keys: Optional[List[str]] = None,
    adjustable: str = "pins",
    method: str = "pro_rata",
    *,
    unit: float = 0.01,
    value_col: Optional[str] = None,
    node_cols: Optional[List[str]] = None,
    signed: bool = False,
) -> pd.DataFrame:
    """
    The minimal adjustments that make a pin batch feasible (BFR-24).

    adjustable="pins"
        method="min_abs" — the smallest total |delta| over all pins.
        method="pro_rata" — within each infeasible component, the pins
        in the minimal conflicting set are scaled by one common factor
        (the usual "tie out pro rata" a planner sends back for
        approval), rounded to units by largest remainder.
    adjustable="unpinned"
        Pins stay as requested; the suggestion is the set of unpinned
        leaf movements that absorbs them (one row per leaf).

    Locks, floors and hard-cell totals are never changed. Returns
    ``DataFrame[pin_ref, requested, suggested, delta, reason]``;
    re-running ``solve_pins`` with the suggested totals is feasible.
    """
    if adjustable not in ("pins", "unpinned"):
        raise ValueError("adjustable must be 'pins' or 'unpinned'.")
    if method not in ("pro_rata", "min_abs"):
        raise ValueError("method must be 'pro_rata' or 'min_abs'.")
    _require_scipy()
    hard_keys = list(hard_keys or [])
    if value_col is None:
        value_col = ("amount" if "amount" in leaves.columns else "base_quota")
    if adjustable == "unpinned":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, rep = solve_pins(leaves, hard_keys, pins, locks,
                                floors_col=floors_col, unit=unit,
                                value_col=value_col, node_cols=node_cols,
                                signed=signed)
        led = rep.ledger
        if not len(led):
            return pd.DataFrame(columns=["pin_ref", "requested", "suggested",
                                         "delta", "reason"])
        idc = [c for c in led.columns if c not in
               ("row", "before", "after", "delta", "cause")]
        keep = led[~led["cause"].astype(str).str.startswith("pin:")]
        return pd.DataFrame({
            "pin_ref": ["leaf:" + "|".join(str(r[c]) for c in idc)
                        for r in keep.to_dict("records")],
            "requested": keep["before"].to_numpy(),
            "suggested": keep["after"].to_numpy(),
            "delta": keep["delta"].to_numpy(),
            "reason": keep["cause"].to_numpy()})
    P = _Problem(leaves, hard_keys, list(pins), list(locks), value_col,
                 node_cols, floors_col, None, unit, None, signed)
    sug = {id(p): p["total"] for p in P.pins}
    why = {id(p): "feasible_as_requested" for p in P.pins}
    for cells in P.components("by_component"):
        probe = _solve_component(P, cells, "min_abs_deviation", None, signed,
                                 "exact", 0, False, set(), integer=False)
        if probe["status"] == "solved":
            continue
        in_comp = set(np.concatenate([P.cell_rows[c] for c in cells]).tolist())
        cpins = [p for p in P.active_pins() if int(p["rows"][0]) in in_comp]
        done = False
        if method == "pro_rata":
            cp, _, _, _ = _conflict_set(P, cells, signed)
            grp = [p for p in cpins if p["ref"] in set(cp)]
            others = {("p", id(p)) for p in cpins if p["ref"] not in set(cp)}
            keepers = [p for p in cpins if p["ref"] not in set(cp)]
            saved = P.pins
            # scale only the conflicting pins; the rest stay hard
            hard_tot = {id(p): p["total"] for p in keepers}
            P.pins = grp
            lk_extra = [{"ref": f"__pin__{p['ref']}", "rows": p["rows"],
                         "total": hard_tot[id(p)]} for p in keepers]
            P.locks = P.locks + lk_extra
            r = _solve_component(P, cells, "min_abs_deviation", None, signed,
                                 "exact", 0, False, set(), integer=False,
                                 pin_scale=True)
            P.locks = P.locks[:len(P.locks) - len(lk_extra)]
            P.pins = saved
            if r["status"] == "solved" and grp:
                k = 1.0 + r["k"]
                tot = sum(p["total"] for p in grp)
                goal = int(np.floor(k * tot + 1e-6)) if k < 1 else \
                    int(np.ceil(k * tot - 1e-6))
                al = _cents.allocate_units([p["total"] for p in grp], goal,
                                           keys=[p["ref"] for p in grp])
                trial = {id(p): int(a) for p, a in zip(grp, al)}
                old = {id(p): p["total"] for p in grp}
                for p in grp:
                    p["total"] = trial[id(p)]
                chk = _solve_component(P, cells, "min_abs_deviation", None,
                                       signed, "exact", 0, False, set())
                for p in grp:
                    p["total"] = old[id(p)]
                if chk["status"] == "solved":
                    for p in grp:
                        sug[id(p)] = trial[id(p)]
                        why[id(p)] = f"pro_rata x{k:.6f}"
                    done = True
        if not done:
            r = _solve_component(P, cells, "min_abs_deviation", None, signed,
                                 "exact", 0, False, set(), elastic="pins")
            if r["status"] == "solved":
                for p in cpins:
                    e = int(r["e"].get(id(p), 0))
                    if e:
                        sug[id(p)] = p["total"] + e
                        why[id(p)] = ("min_abs" if method == "min_abs"
                                      else "min_abs_fallback")
            else:
                for p in cpins:
                    why[id(p)] = "no_feasible_tie_out (locks / floors / " \
                                 "hard cell conflict)"
    rows = []
    for p in P.pins:
        rows.append({"pin_ref": p["ref"],
                     "requested": _cents.from_units(p["total"], unit),
                     "suggested": _cents.from_units(sug[id(p)], unit),
                     "delta": _cents.from_units(sug[id(p)] - p["total"], unit),
                     "reason": ("ignored_locked" if p["status"] ==
                                "ignored_locked" else why[id(p)])})
    return pd.DataFrame(rows)
