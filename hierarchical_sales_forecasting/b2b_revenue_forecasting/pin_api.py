"""
The v0.47.0 pin surface: safe defaults, absorption modes, locks, a ledger,
structured conflicts and signed plans.

``apply_pins`` here wraps the sibling-absorption engine in ``pins.py``
(kept intact as ``pins._apply_pins_legacy``) and adds:

* BFR-04 — ``on_overshoot="error"`` by default; ``"report"`` returns the
  UNMODIFIED input plus a report; no setting returns a frame whose
  identities are broken.
* BFR-06 — ``absorb="nearest" | "pool" | <level name>``: a joint,
  order-independent engine that nets offsetting pins and escalates
  overflow to the nearest ancestor with free capacity (generated parent /
  hold pins are recorded in the ledger).
* BFR-07 — ``locks=[Lock(...)]``: freeze a node's envelope per grain
  tuple while its children stay editable.
* BFR-13 — ``PinConflictError`` carries the cell, pins, locks, residual
  and candidate absorbers as data; ``on_error="collect"`` returns a
  per-pin status table; ``feasible`` is computed from final identity gaps.
* BFR-18 — pin ``ref`` / ``meta`` / versions, duplicate-ref detection and
  a leaf-grain adjustment ledger that nets to zero per cascade.
* BFR-22 — typed / null-aware scope matching with empty-match errors.
* BFR-01 / BFR-02 — negative cascades are edited through an exact mirror;
  results are settled in whole units.
"""
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting import pins as _pins
from b2b_revenue_forecasting.errors import (
    EmptyScopeError, IdentityBreakWarning, PinConflictError,
    ZeroBaselineWarning, truncate_message,
)
from b2b_revenue_forecasting.pins import Pin, _row_ratios, _scope_eq

_ON_OVERSHOOT = ("error", "report", "scale_approved_pins", "rebalance",
                 "allow", "scale_pins")
_LEDGER_COLS = ["ref", "origin", "node", "is_leaf", "scope", "before",
                "after", "delta", "caused_by"]


# ----------------------------------------------------------------------
# Lock (BFR-07)
# ----------------------------------------------------------------------
class Lock:
    """
    Freeze a node's ENVELOPE — its amount at every ``grain`` tuple — while
    its children stay editable inside it.

    Parameters
    ----------
    node : str
        Node whose envelope is frozen.
    vector : DataFrame, optional
        ``grain`` columns plus one amount column (``value_col``, default:
        the only non-grain column). ``None`` captures the node's CURRENT
        values. A grain tuple present in the data but absent from the
        vector is locked at 0 (zero tuples are constraints too).
    grain : list[str]
        Columns identifying one tuple of the envelope (product, sales
        motion, period ...). Must be cascade-identifying columns.
    basis : "base" | "uplifted"
        Which layer the amounts refer to. Locks are enforced on the base
        layer, so a base lock holds through any uplift (BFR-10).
    version, ref : str, optional
        Audit identity. Conflicts are reported against ``ref``.
    """

    def __init__(self, node: str, vector: Optional[pd.DataFrame] = None,
                 grain: Optional[List[str]] = None, basis: str = "base",
                 version: Optional[str] = None, ref: Optional[str] = None,
                 value_col: Optional[str] = None):
        if not node or not isinstance(node, str):
            raise ValueError(f"Lock.node must be a node id string, "
                             f"got {node!r}.")
        if basis not in ("base", "uplifted"):
            raise ValueError("Lock.basis must be 'base' or 'uplifted', "
                             f"got '{basis}'.")
        self.node = node
        self.grain = list(grain or [])
        self.basis = basis
        self.version = version
        self.ref = ref or f"lock:{node}"
        self.vector = None if vector is None else vector.copy()
        self.value_col = value_col
        if self.vector is not None:
            miss = [c for c in self.grain if c not in self.vector.columns]
            if miss:
                raise ValueError(f"Lock.vector is missing grain columns "
                                 f"{miss}.")
            if self.value_col is None:
                rest = [c for c in self.vector.columns
                        if c not in self.grain]
                if len(rest) != 1:
                    raise ValueError(
                        "Lock.vector needs exactly one amount column "
                        f"besides the grain (found {rest}); pass "
                        f"value_col=.")
                self.value_col = rest[0]

    def replace(self, **changes) -> "Lock":
        kw = dict(node=self.node, vector=self.vector, grain=self.grain,
                  basis=self.basis, version=self.version, ref=self.ref,
                  value_col=self.value_col)
        kw.update(changes)
        return Lock(**kw)

    def __repr__(self):  # pragma: no cover
        return f"Lock(node={self.node!r}, grain={self.grain}, ref={self.ref!r})"


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _resolve_keys(df: pd.DataFrame, row_keys: Optional[List[str]]) -> List[str]:
    if row_keys is not None:
        return list(row_keys)
    stamped = df.attrs.get("cascade_row_keys")
    if (isinstance(stamped, (list, tuple))
            and all(isinstance(c, str) and c in df.columns for c in stamped)):
        return list(stamped)
    return [c for c in df.columns if c not in _pins._STRUCTURAL_COLS]


def _key_series(df: pd.DataFrame, keys: List[str]) -> pd.Series:
    if not keys:
        return pd.Series([()] * len(df), index=df.index)
    return pd.Series(
        [tuple(None if pd.isna(v) else v for v in row)
         for row in zip(*(df[c].tolist() for c in keys))], index=df.index)


def _pin_mask(df: pd.DataFrame, pin: Pin) -> pd.Series:
    m = df["node_id"] == pin.node
    for col, val in pin.scope.items():
        if col not in df.columns:
            raise ValueError(f"Pin scope column '{col}' not in quotas_long.")
        m &= _scope_eq(df[col], val)
    return m


def pin_ref(pin: Pin, i: int) -> str:
    """The audit ref of a pin: its own ``ref`` or a positional fallback."""
    return pin.ref if pin.ref else f"pin[{i}]:{pin.node}"


def _normalise_pins(df: pd.DataFrame, pins: List[Pin], on_missing: str,
                    allow_duplicate_refs: bool
                    ) -> Tuple[List[Pin], List[str], List[Dict[str, Any]]]:
    """Refs, lifecycle, null/coerce handling and empty-match checks
    (BFR-18 / BFR-22). Returns (active pins, their refs, bookkeeping rows
    for pins that were dropped before the engine ran)."""
    seen: Dict[str, int] = {}
    for i, p in enumerate(pins):
        if not isinstance(p, Pin):
            raise ValueError(f"pins[{i}] is not a Pin: {p!r}")
        if p.ref:
            if p.ref in seen and not allow_duplicate_refs:
                raise PinConflictError(
                    f"Duplicate pin ref '{p.ref}' (pins[{seen[p.ref]}] and "
                    f"pins[{i}]). A ref must identify ONE pin — rejecting "
                    f"one would otherwise remove the others. Pass "
                    f"allow_duplicate_refs=True to accept.",
                    pins=[p.ref])
            seen.setdefault(p.ref, i)
    active, refs, dropped = [], [], []
    for i, p in enumerate(pins):
        ref = pin_ref(p, i)
        if p.status == "withdrawn":
            dropped.append({"i": i, "ref": ref, "status": "withdrawn",
                            "reason": "withdrawn"})
            continue
        scope = {}
        for col, val in p.scope.items():
            isnull = val is None or (isinstance(val, float) and val != val) \
                or (isinstance(val, str) and val.strip() == ""
                    and p.null == "wildcard")
            if isnull and p.null == "wildcard":
                continue                       # blank cell means "all"
            if col in p.coerce and not isnull:
                try:
                    val = p.coerce[col](val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Pin {ref}: cannot coerce scope {col}={val!r} "
                        f"with {p.coerce[col]!r}: {exc}")
            scope[col] = val
        q = p if scope == p.scope else p.replace(scope=scope)
        if p.basis == "uplifted":
            raise ValueError(
                f"Pin {ref} is on the uplifted basis. Convert it first "
                f"with bfr.pins_to_base(pins, leaves, rate=...) — pins "
                f"are applied to the base layer (BFR-10).")
        m = _pin_mask(df, q)
        if not bool(m.any()):
            if on_missing == "error" and p.on_empty == "error":
                raise EmptyScopeError(
                    f"Pin {ref}: node '{p.node}' matches no rows (after "
                    f"scope {scope}). Pass on_missing='skip' (or 'warn') "
                    f"or Pin(on_empty='skip') to drop such pins into the "
                    f"report instead of aborting the batch.",
                    pins=[ref], cell=dict(scope))
            if on_missing == "error":          # Pin(on_empty="skip")
                dropped.append({"i": i, "ref": ref, "status": "skipped",
                                "reason": "empty_scope"})
                continue
        active.append(q)
        refs.append(ref)
    return active, refs, dropped


def settle_frame(df: pd.DataFrame, keys: List[str], unit: float = 0.01,
                 fixed_idx: Optional[set] = None, max_units: int = 50
                 ) -> pd.DataFrame:
    """
    Close sub-unit drift between parents and their children (BFR-02).

    Top-down per cascade: wherever sum(children) differs from the parent
    by a few units, the difference goes to the largest non-fixed children,
    one unit each, and is then pushed down their own subtrees. Larger
    gaps are left alone — they are real identity breaks, not rounding.
    Mutates and returns ``df``.
    """
    fixed_idx = fixed_idx or set()
    nd = _cents.decimals(unit)
    key_of = _key_series(df, keys)
    kids: Dict[Tuple[Any, Any], List[Any]] = {}
    for idx, k, par in zip(df.index, key_of, df["parent"]):
        kids.setdefault((k, par), []).append(idx)
    order = df.sort_values("depth", kind="stable").index
    base = {i: _cents.to_units(v, unit) for i, v in df["base_quota"].items()}
    old = dict(base)
    casc_old = df["cascaded_quota"].to_dict()
    node_of = df["node_id"].to_dict()
    for idx in order:
        ch = kids.get((key_of.at[idx], node_of[idx]))
        if not ch:
            continue
        gap = base[idx] - sum(base[c] for c in ch)
        if gap == 0 or abs(gap) > max_units:
            continue
        cand = [c for c in ch if c not in fixed_idx and
                (base[c] != 0 or gap > 0)]
        cand = [c for c in cand if base[c] != 0] or cand
        if not cand:
            continue
        cand.sort(key=lambda c: -abs(base[c]))
        step = 1 if gap > 0 else -1
        j = 0
        while gap != 0:
            base[cand[j % len(cand)]] += step
            gap -= step
            j += 1
    changed = [i for i in base if base[i] != old[i]]
    for i in changed:
        b_old = old[i] * unit
        b_new = base[i] * unit
        c_old = float(casc_old[i])
        df.at[i, "base_quota"] = round(b_new, nd)
        if abs(c_old - b_old) < unit / 2 or b_old == 0:
            df.at[i, "cascaded_quota"] = round(
                b_new if abs(c_old - b_old) < unit / 2 else c_old, nd)
        else:
            df.at[i, "cascaded_quota"] = round(b_new * (c_old / b_old), nd)
    return df


def identity_gaps(df: pd.DataFrame, keys: List[str], unit: float = 0.01,
                  col: str = "base_quota") -> List[Dict[str, Any]]:
    """Every (cascade, parent) whose children do not sum to it, in whole
    units."""
    key_of = _key_series(df, keys)
    u = {i: _cents.to_units(v, unit) for i, v in df[col].items()}
    sums: Dict[Tuple[Any, Any], int] = {}
    for idx, k, par in zip(df.index, key_of, df["parent"]):
        if par is None or (isinstance(par, float) and par != par):
            continue
        sums[(k, par)] = sums.get((k, par), 0) + u[idx]
    out = []
    for idx, k, node in zip(df.index, key_of, df["node_id"]):
        s = sums.get((k, node))
        if s is not None and s != u[idx]:
            out.append({**(dict(zip(keys, k)) if keys else {}),
                        "node_id": node,
                        "gap": _cents.from_units(s - u[idx], unit)})
    return out


def build_ledger(before: pd.DataFrame, after: pd.DataFrame, pins: List[Pin],
                 refs: List[str], keys: List[str], unit: float = 0.01,
                 generated: Optional[List[Dict[str, Any]]] = None,
                 causes: Optional[Dict[Any, Tuple[str, str]]] = None
                 ) -> List[Dict[str, Any]]:
    """
    Leaf-grain adjustment ledger (BFR-18): one row per leaf whose base
    changed, attributed to the pin that moved it — directly (``origin
    'user'``: the leaf sits inside the pinned subtree) or as an absorber
    (``origin 'absorb'``, ``caused_by`` naming the triggering pins).
    Because it is leaf-grain it nets to zero per cascade whenever the
    root is conserved. ``generated`` rows (auto_parent / auto_hold /
    lock / scale) are appended at node grain with ``is_leaf=False``.
    """
    key_of = _key_series(after, keys)
    par = {}
    for idx, k, n, p in zip(after.index, key_of, after["node_id"],
                            after["parent"]):
        par[(k, n)] = None if (p is None or (isinstance(p, float)
                                             and p != p)) else p
    pinned: Dict[Tuple[Any, Any], List[str]] = {}
    for p, r in zip(pins, refs):
        m = _pin_mask(after, p)
        for idx in after.index[m]:
            pinned.setdefault((key_of.at[idx], p.node), []).append(r)
    is_leaf = after["is_leaf"] if "is_leaf" in after.columns else \
        ~after["node_id"].isin(set(after["parent"].dropna()))
    rows: List[Dict[str, Any]] = []
    bq, aq = before["base_quota"], after["base_quota"]
    for idx in after.index[is_leaf.astype(bool)]:
        b = _cents.to_units(bq.at[idx], unit) if idx in bq.index else 0
        a = _cents.to_units(aq.at[idx], unit)
        if a == b:
            continue
        k, n = key_of.at[idx], after.at[idx, "node_id"]
        if causes and idx in causes:
            origin, ref = causes[idx]
            caused = ref
        else:
            origin, ref, caused = None, None, None
            chain, cur = [], n
            while cur is not None:
                chain.append(cur)
                cur = par.get((k, cur))
            for c in chain:                    # inside a pinned subtree?
                if (k, c) in pinned:
                    origin, ref = "user", "+".join(pinned[(k, c)])
                    caused = ref
                    break
            if origin is None:                 # absorber for which pins?
                trig = []
                anc = set(chain[1:])
                for (kk, pn), rr in pinned.items():
                    if kk == k and par.get((kk, pn)) in anc:
                        trig += rr
                origin = "absorb" if trig else "rounding"
                caused = "+".join(dict.fromkeys(trig)) or None
                ref = caused
        rows.append({**(dict(zip(keys, k)) if keys else {}),
                     "ref": ref, "origin": origin, "node": n,
                     "is_leaf": True,
                     "scope": dict(zip(keys, k)) if keys else {},
                     "before": _cents.from_units(b, unit),
                     "after": _cents.from_units(a, unit),
                     "delta": _cents.from_units(a - b, unit),
                     "caused_by": caused})
    for g in generated or []:
        rows.append(g)
    return rows


def ledger(frame: pd.DataFrame) -> pd.DataFrame:
    """The adjustment ledger attached to an edited frame, as a DataFrame."""
    recs = frame.attrs.get("ledger") or []
    return pd.DataFrame(recs) if recs else pd.DataFrame(columns=_LEDGER_COLS)


def carry_forward(pins: List[Pin], current_version: str,
                  policy: str = "until_withdrawn",
                  reject_newer_than_base: bool = True,
                  version_order: Optional[List[str]] = None
                  ) -> Tuple[List[Pin], pd.DataFrame]:
    """
    Pin lifecycle across plan versions (BFR-18).

    ``policy="until_withdrawn"`` keeps every approved pin whose
    ``base_version`` is not newer than ``current_version``;
    ``"same_version_only"`` keeps only pins authored on this version.
    Withdrawn pins are dropped; pins authored on a NEWER version than the
    one being built are rejected (``reject_newer_than_base``). Versions
    compare by ``version_order`` when given, else naturally ("v9" < "v10").
    Returns ``(kept_pins, report)``.
    """
    if policy not in ("until_withdrawn", "same_version_only"):
        raise ValueError("policy must be 'until_withdrawn' or "
                         f"'same_version_only', got '{policy}'.")

    def _vkey(v):
        if version_order is not None:
            if v not in version_order:
                raise ValueError(f"version {v!r} is not in version_order.")
            return (version_order.index(v),)
        return tuple(int(t) if t.isdigit() else t
                     for t in re.findall(r"\d+|\D+", str(v)))
    cur = _vkey(current_version)
    kept, rows = [], []
    for i, p in enumerate(pins):
        ref = pin_ref(p, i)
        status, why = "carried", None
        if p.status == "withdrawn":
            status, why = "dropped", "withdrawn"
        elif p.base_version is not None:
            try:
                newer = _vkey(p.base_version) > cur
            except TypeError:
                newer = str(p.base_version) > str(current_version)
            if newer and reject_newer_than_base:
                status, why = "rejected", "newer_than_base_version"
            elif policy == "same_version_only" and \
                    str(p.base_version) != str(current_version):
                status, why = "dropped", "other_version"
        if status == "carried":
            kept.append(p)
        rows.append({"ref": ref, "node": p.node, "total": p.total,
                     "base_version": p.base_version, "status": status,
                     "reason": why})
    return kept, pd.DataFrame(rows)


# ----------------------------------------------------------------------
# the joint hierarchical engine (BFR-06 / BFR-07)
# ----------------------------------------------------------------------
def _hier_apply(df: pd.DataFrame, pins: List[Pin], refs: List[str],
                keys: List[str], freeze_nodes: Optional[List[str]],
                locks: List[Lock], absorb: str,
                max_absorb_level: Optional[str], unit: float, hedge: Any
                ) -> Tuple[pd.DataFrame, List[Dict[str, Any]],
                           List[Dict[str, Any]], Dict[Any, Tuple[str, str]],
                           Dict[int, str]]:
    """Order-independent pin application on leaf units. Returns
    (edited, report rows, generated ledger rows, leaf causes, pin status
    overrides)."""
    df = df.copy()
    nd = _cents.decimals(unit)
    for col, default in (("is_pinned", False), ("pin_type", None)):
        if col not in df.columns:
            df[col] = default
    key_of = _key_series(df, keys)
    settle_frame(df, keys, unit)
    child_ix: Dict[Tuple[Any, Any], List[Any]] = {}
    for idx in df.index:
        child_ix.setdefault((key_of.at[idx], df.at[idx, "parent"]),
                            []).append(idx)
    ratio, _ = _row_ratios(df, key_of, child_ix, hedge=hedge)
    frozen = set(freeze_nodes or [])
    level_of = df["level"].to_dict() if "level" in df.columns else {}
    levels_known = set(level_of.values())
    mode = absorb
    if mode not in ("siblings", "nearest", "pool") and \
            mode not in levels_known:
        raise ValueError(
            f"absorb must be 'siblings', 'nearest', 'pool' or a level "
            f"name present in the frame ({sorted(map(str, levels_known))}), "
            f"got '{absorb}'.")
    if max_absorb_level is not None and max_absorb_level not in levels_known:
        raise ValueError(f"max_absorb_level '{max_absorb_level}' is not a "
                         f"level in the frame.")

    # ---- per-cascade pin / lock targets --------------------------------
    pin_rows: Dict[int, List[Any]] = {}
    targets: Dict[Any, Dict[str, List[Dict[str, Any]]]] = {}
    casc_exact: Dict[Any, float] = {}
    status: Dict[int, str] = {}
    baseline_tot: Dict[int, float] = {}
    for i, p in enumerate(pins):
        idxs = list(df.index[_pin_mask(df, p)])
        pin_rows[i] = idxs
        if not idxs:
            continue
        col = "base_quota" if p.basis == "base" else "cascaded_quota"
        cur = [_cents.to_units(df.at[x, col], unit) for x in idxs]
        baseline_tot[i] = _cents.from_units(sum(cur), unit)
        tot = _cents.to_units(p.total, unit)
        alloc = _cents.allocate_units(cur, tot, keys=[str(x) for x in idxs])
        for x, a in zip(idxs, alloc):
            if p.basis == "base":
                t = int(a)
            else:
                casc_exact[x] = _cents.from_units(int(a), unit)
                r = ratio.get(x, 1.0) or 1.0
                t = _cents.to_units(int(a) * unit / r, unit)
            targets.setdefault(key_of.at[x], {}).setdefault(
                p.node, []).append({"kind": "pin", "i": i, "ref": refs[i],
                                    "t": t, "exclude": set(p.exclude)})
    for lk in locks:
        if lk.basis != "base":
            raise ValueError(
                f"Lock {lk.ref}: apply_pins enforces locks on the base "
                f"layer; restate the envelope at base (BFR-10).")
        miss = [c for c in lk.grain if c not in df.columns]
        if miss:
            raise ValueError(f"Lock {lk.ref}: grain columns {miss} are not "
                             f"in the frame.")
        rows = df.index[df["node_id"] == lk.node]
        if not len(rows):
            raise EmptyScopeError(
                f"Lock {lk.ref}: node '{lk.node}' matches no rows — a lock "
                f"replayed after a hierarchy change must be re-keyed "
                f"(bfr.remap).", locks=[lk.ref])
        if lk.vector is None:
            for x in rows:
                targets.setdefault(key_of.at[x], {}).setdefault(
                    lk.node, []).append(
                        {"kind": "lock", "ref": lk.ref,
                         "t": _cents.to_units(df.at[x, "base_quota"], unit),
                         "exclude": set()})
            continue
        vec = lk.vector
        gt = {}
        for x in rows:
            gt.setdefault(tuple(_pins._canon(df.at[x, c])
                                for c in lk.grain), []).append(x)
        want = {tuple(_pins._canon(r[c]) for c in lk.grain):
                _cents.to_units(r[lk.value_col], unit)
                for r in vec.to_dict("records")}
        unknown = [k for k in want if k not in gt and want[k] != 0]
        if unknown:
            raise PinConflictError(
                f"Lock {lk.ref}: vector tuples {unknown[:5]} match no rows "
                f"of '{lk.node}'.", locks=[lk.ref],
                cell=dict(zip(lk.grain, unknown[0])))
        for g, xs in gt.items():
            tot = want.get(g, 0)               # zero tuples are locked too
            cur = [_cents.to_units(df.at[x, "base_quota"], unit) for x in xs]
            al = _cents.allocate_units(cur, tot, keys=[str(x) for x in xs])
            for x, a in zip(xs, al):
                targets.setdefault(key_of.at[x], {}).setdefault(
                    lk.node, []).append({"kind": "lock", "ref": lk.ref,
                                         "t": int(a), "exclude": set()})

    generated: List[Dict[str, Any]] = []
    causes: Dict[Any, Tuple[str, str]] = {}
    absorbed_by_pin: Dict[int, int] = {}

    for k, node_targets in targets.items():
        kd = dict(zip(keys, k)) if keys else {}
        rows = df.index[key_of == k] if keys else df.index
        node_ix = {df.at[x, "node_id"]: x for x in rows}
        parent = {}
        children: Dict[Any, List[Any]] = {}
        for n, x in node_ix.items():
            p_ = df.at[x, "parent"]
            p_ = None if (p_ is None or (isinstance(p_, float) and p_ != p_)
                          or p_ not in node_ix) else p_
            parent[n] = p_
            if p_ is not None:
                children.setdefault(p_, []).append(n)
        depth = {n: int(df.at[x, "depth"]) for n, x in node_ix.items()}
        order = sorted(node_ix, key=lambda n: depth[n])
        leaves_of: Dict[Any, List[Any]] = {}
        for n in reversed(order):
            ch = children.get(n)
            leaves_of[n] = [n] if not ch else \
                [lf for c in ch for lf in leaves_of[c]]
        v = {n: _cents.to_units(df.at[node_ix[n], "base_quota"], unit)
             for n in node_ix if n not in children}
        v0 = dict(v)
        for n in order:
            if n in children:
                have = _cents.to_units(df.at[node_ix[n], "base_quota"], unit)
                if have != sum(v[lf] for lf in leaves_of[n]):
                    raise ValueError(
                        f"absorb='{absorb}' / locks need an identity-clean "
                        f"frame, but '{n}' != sum(children) in cascade "
                        f"{kd}. Run enforce_identities() first.")

        def tot(n):
            return sum(v[lf] for lf in leaves_of[n])
        frozen_leaves = set()
        for n in node_ix:
            if n in frozen:
                frozen_leaves.update(leaves_of[n])

        # resolve lock-vs-pin on the same node
        anchors: Dict[Any, Dict[str, Any]] = {}
        for n, items in node_targets.items():
            lk_ = [it for it in items if it["kind"] == "lock"]
            pn_ = [it for it in items if it["kind"] == "pin"]
            if lk_:
                a = dict(lk_[0])
                for it in pn_:
                    if it["t"] != a["t"]:
                        status[it["i"]] = "ignored_locked"
                    a.setdefault("also", []).append(it["ref"])
                anchors[n] = a
            else:
                if len(pn_) > 1 and len({it["t"] for it in pn_}) > 1:
                    raise PinConflictError(
                        f"Pins {[it['ref'] for it in pn_]} set different "
                        f"totals on '{n}' in cascade {kd}.", cell=kd,
                        pins=[it["ref"] for it in pn_])
                anchors[n] = dict(pn_[0])
        anchor_leaves = {n: set(leaves_of[n]) for n in anchors}
        done: set = set()
        applied: set = set()
        pending: Dict[Any, Dict[str, Any]] = {}     # region root -> state

        def _boundary(n):
            cur = parent[n]
            while cur is not None:
                if cur in anchors:
                    return cur
                cur = parent[cur]
            return None

        def _region_root(n):
            b = _boundary(n)
            if mode in ("siblings", "nearest"):
                return parent[n]
            if mode == "pool":
                if b is not None:
                    return b
                cur = n
                while parent[cur] is not None:
                    cur = parent[cur]
                return cur
            cur = parent[n]
            while cur is not None:
                if cur == b:
                    return cur
                if level_of.get(node_ix[cur]) == mode:
                    return cur
                cur = parent[cur]
            return parent[n]

        def _conflict(msg, n, refs_, residual, cand=None):
            lk_refs = [r for r in refs_ if str(r).startswith("lock")
                       or any(l.ref == r for l in locks)]
            raise PinConflictError(
                f"{msg} (cascade {kd})", cell=kd,
                pins=[r for r in refs_ if r not in lk_refs],
                locks=lk_refs, residual=_cents.from_units(residual, unit),
                candidate_absorbers=sorted(map(str, cand or [])))

        def _blocked_names(A, contributors):
            out = []
            for c in children.get(A, []):
                if c in contributors:
                    continue
                if c in anchors or c in frozen:
                    out.append(c)
            return out

        def _add_delta(A, n, delta, ref):
            st = pending.setdefault(A, {"net": 0, "from": [], "refs": []})
            st["net"] += delta
            st["from"].append(n)
            if ref not in st["refs"]:
                st["refs"].append(ref)

        def _apply_anchor(n):
            a = anchors[n]
            S = leaves_of[n]
            excl = set()
            for e in a.get("exclude", ()):
                if e in leaves_of:
                    excl.update(leaves_of[e])
            prot = [lf for lf in S if lf in done or lf in frozen_leaves
                    or lf in excl]
            free = [lf for lf in S if lf not in done
                    and lf not in frozen_leaves and lf not in excl]
            before = tot(n)
            need = a["t"] - sum(v[lf] for lf in prot)
            inner = [anchors[m]["ref"] for m in anchors
                     if m != n and anchor_leaves[m] <= anchor_leaves[n]
                     and m in applied]
            if not free:
                if need != 0:
                    _conflict(
                        f"'{n}' ({a['ref']}) = "
                        f"{_cents.from_units(a['t'], unit):,.2f} but its "
                        f"fixed descendants hold "
                        f"{_cents.from_units(a['t'] - need, unit):,.2f} and "
                        f"nothing else under it is free", n,
                        [a["ref"]] + inner, need,
                        [m for m in anchors if m != n
                         and anchor_leaves[m] <= anchor_leaves[n]])
            elif need < 0:
                _conflict(
                    f"'{n}' ({a['ref']}) = "
                    f"{_cents.from_units(a['t'], unit):,.2f} is below what "
                    f"its fixed descendants already hold "
                    f"({_cents.from_units(a['t'] - need, unit):,.2f})", n,
                    [a["ref"]] + inner, need)
            else:
                new = _cents.allocate_units([v[lf] for lf in free], need,
                                            keys=[str(lf) for lf in free])
                origin = "lock" if a["kind"] == "lock" else "user"
                for lf, x in zip(free, new):
                    if int(x) != v[lf]:
                        v[lf] = int(x)
                        causes[node_ix[lf]] = (origin, a["ref"])
            done.update(S)
            applied.add(n)
            delta = a["t"] - before
            if delta != 0 and parent[n] is not None:
                _add_delta(_region_root(n), n, delta, a["ref"])
            elif delta != 0:
                generated.append({**kd, "ref": a["ref"],
                                  "origin": "user", "node": n,
                                  "is_leaf": False, "scope": kd,
                                  "before": _cents.from_units(before, unit),
                                  "after": _cents.from_units(a["t"], unit),
                                  "delta": _cents.from_units(delta, unit),
                                  "caused_by": "root_retarget"})

        def _flush(A):
            st = pending.pop(A)
            net = st["net"]
            if net == 0:
                return                           # offsetting pins: net 0
            contrib = set()
            for n in st["from"]:
                contrib.update(leaves_of[n])
            blocked = set()
            for m in anchors:
                if m not in applied and m != A and \
                        not (anchor_leaves[m] >= set(leaves_of[A])):
                    blocked.update(leaves_of[m])
            pool = [lf for lf in leaves_of[A] if lf not in contrib
                    and lf not in done and lf not in blocked
                    and lf not in frozen_leaves]
            ref = "+".join(st["refs"])
            cap = sum(v[lf] for lf in pool)
            can_escalate = (mode == "nearest" and parent[A] is not None
                            and A not in anchors)
            if can_escalate and max_absorb_level is not None and \
                    level_of.get(node_ix[A]) == max_absorb_level:
                can_escalate = False
            if net > 0:                          # absorbers shed
                take = min(net, cap)
                if take:
                    new = _cents.allocate_units(
                        [v[lf] for lf in pool], cap - take,
                        keys=[str(lf) for lf in pool])
                    for lf, x in zip(pool, new):
                        if int(x) != v[lf]:
                            v[lf] = int(x)
                            causes[node_ix[lf]] = ("absorb", ref)
                over = net - take
            else:                                # absorbers gain
                gain = -net
                if cap > 0 or (pool and not can_escalate):
                    new = _cents.allocate_units(
                        [v[lf] for lf in pool], cap + gain,
                        keys=[str(lf) for lf in pool])
                    for lf, x in zip(pool, new):
                        if int(x) != v[lf]:
                            v[lf] = int(x)
                            causes[node_ix[lf]] = ("absorb", ref)
                    over = 0
                else:
                    over = net
            if over == 0:
                return
            if A in anchors and A not in applied:
                return        # the enclosing pin / lock settles it itself
            if can_escalate:
                before = tot(A) - over
                generated.append({**kd, "ref": ref, "origin": "auto_parent",
                                  "node": A, "is_leaf": False, "scope": kd,
                                  "before": _cents.from_units(before, unit),
                                  "after": _cents.from_units(tot(A), unit),
                                  "delta": _cents.from_units(over, unit),
                                  "caused_by": ref})
                _add_delta(parent[A], A, over, ref)
                return
            where = ("the root" if parent[A] is None else f"'{A}'")
            lock_refs = [anchors[A]["ref"]] if (
                A in anchors and anchors[A]["kind"] == "lock") else []
            _conflict(
                f"{_cents.from_units(abs(over), unit):,.2f} from "
                f"{st['refs']} cannot be absorbed under {where}"
                + (" — it is locked" if lock_refs else "")
                + (f" (absorb='{mode}')"), A, st["refs"] + lock_refs, over,
                _blocked_names(A, st["from"]))

        def _flush_down_to(d):
            while True:
                ready = [A for A in pending if depth[A] >= d]
                if not ready:
                    return
                _flush(max(ready, key=lambda A: depth[A]))

        for n in sorted(anchors, key=lambda n: (-depth[n], str(n))):
            _flush_down_to(depth[n])
            _apply_anchor(n)
        _flush_down_to(-1)
        for n, a in anchors.items():
            if tot(n) != a["t"]:
                _conflict(
                    f"'{n}' ({a['ref']}) ends at "
                    f"{_cents.from_units(tot(n), unit):,.2f}, not "
                    f"{_cents.from_units(a['t'], unit):,.2f}", n,
                    [a["ref"]], a["t"] - tot(n))
        # auto_hold: nodes strictly between two anchors keep their totals
        for n in anchors:
            b = _boundary(n)
            cur = parent[n]
            while b is not None and cur is not None and cur != b:
                bf = sum(v0[lf] for lf in leaves_of[cur])
                generated.append({**kd, "ref": anchors[n]["ref"],
                                  "origin": "auto_hold", "node": cur,
                                  "is_leaf": False, "scope": kd,
                                  "before": _cents.from_units(bf, unit),
                                  "after": _cents.from_units(tot(cur), unit),
                                  "delta": _cents.from_units(
                                      tot(cur) - bf, unit),
                                  "caused_by": anchors[b]["ref"]})
                cur = parent[cur]
        # write back
        for n, x in node_ix.items():
            nb = tot(n)
            if nb != _cents.to_units(df.at[x, "base_quota"], unit):
                b_new = nb * unit
                df.at[x, "base_quota"] = round(b_new, nd)
                df.at[x, "cascaded_quota"] = round(
                    b_new * (ratio.get(x, 1.0) or 1.0), nd)
        for n, a in anchors.items():
            if a["kind"] == "pin" or a.get("also"):
                x = node_ix[n]
                df.at[x, "is_pinned"] = True
                df.at[x, "pin_type"] = ("subtree" if n in children
                                        else "leaf")
                if x in casc_exact:
                    df.at[x, "cascaded_quota"] = casc_exact[x]
        for lf, x0 in v0.items():
            c = causes.get(node_ix[lf])
            if c and c[0] == "absorb":
                for i, r in enumerate(refs):
                    if r in c[1].split("+"):
                        absorbed_by_pin[i] = absorbed_by_pin.get(i, 0) + \
                            abs(v[lf] - x0)

    report = []
    for i, p in enumerate(pins):
        idxs = pin_rows[i]
        col = "base_quota" if p.basis == "base" else "cascaded_quota"
        ach = float(df.loc[idxs, col].sum()) if idxs else 0.0
        st = status.get(i, "applied" if idxs else "skipped")
        report.append({
            "pin_node": p.node,
            "pin_type": (None if not idxs else
                         "leaf" if bool(df.loc[idxs, "is_leaf"].all())
                         else "subtree") if "is_leaf" in df.columns else None,
            "basis": p.basis, "requested_total": round(p.total, nd),
            "baseline_total": baseline_tot.get(i, 0.0),
            "achieved_total": round(ach, nd), "rows_affected": len(idxs),
            "absorbed": _cents.from_units(absorbed_by_pin.get(i, 0), unit),
            "unabsorbed": 0.0, "subtree_shortfall": 0.0,
            "feasible": bool(idxs) and (st == "ignored_locked" or abs(
                ach - p.total) <= max(unit / 2, p.tolerance) + 1e-9),
            "unabsorbed_reason": None, "intentional": False,
            "skipped": not idxs,
            "reason": None if idxs else "empty_scope",
            "conflict": None, "adjusted_total": None})
    return df, report, generated, causes, status


# ----------------------------------------------------------------------
# signed mirror (BFR-01)
# ----------------------------------------------------------------------
_AMOUNT_HINTS = ("total", "before", "after", "delta", "amount", "absorbed",
                 "unabsorbed", "shortfall", "moved", "base", "quota", "gap",
                 "requested", "achieved", "baseline", "residual", "fitted")


def _cascade_signs(df: pd.DataFrame, keys: List[str]) -> pd.Series:
    """-1 for rows of cascades that carry negative money, else +1."""
    key_of = _key_series(df, keys)
    neg = set(key_of[df["base_quota"] < 0])
    return key_of.map(lambda k: -1 if k in neg else 1)


def _negate(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ("base_quota", "cascaded_quota", "hedge_buffer"):
        if c in out.columns:
            out[c] = -out[c]
    out.attrs = dict(df.attrs)
    return out


def _negate_report(rep: pd.DataFrame) -> pd.DataFrame:
    rep = rep.copy()
    for c in rep.columns:
        if pd.api.types.is_bool_dtype(rep[c]) or not \
                pd.api.types.is_numeric_dtype(rep[c]):
            continue
        if any(h in c for h in _AMOUNT_HINTS) and "rows" not in c:
            rep[c] = -rep[c]
    return rep


def _stitch(original: pd.DataFrame, parts: List[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if p is not None and len(p)]
    out = pd.concat(parts)
    for c in out.columns:
        if c in ("is_pinned",):
            out[c] = out[c].where(out[c].notna(), False).astype(bool)
    out = out.loc[original.index]
    attrs = dict(original.attrs)
    for p in parts:
        attrs.update({k: v for k, v in p.attrs.items() if k not in attrs
                      or k in ("overshoot_report", "ledger")})
    out.attrs = attrs
    return out


def signed_frame_op(func, amount_args: Tuple[str, ...] = ()):
    """Decorator: run a pin-style editor on frames that carry negative
    cascades (sign_policy='signed') through an exact mirror."""
    import functools

    @functools.wraps(func)
    def wrapper(quotas_long, *args, **kwargs):
        if not isinstance(quotas_long, pd.DataFrame) or \
                "base_quota" not in quotas_long.columns or \
                not bool((quotas_long["base_quota"] < 0).any()):
            for a in amount_args:
                if kwargs.get(a) is not None and kwargs[a] < 0 and \
                        a == "to_total":
                    raise ValueError(
                        f"{func.__name__}: negative {a} on a frame with "
                        f"no negative cascades.")
            return func(quotas_long, *args, **kwargs)
        keys = _resolve_keys(quotas_long, kwargs.get("row_keys"))
        sign = _cascade_signs(quotas_long, keys)
        scope = kwargs.get("scope")
        touched = sign
        if scope:
            m = pd.Series(True, index=quotas_long.index)
            for c, val in scope.items():
                if c in quotas_long.columns:
                    m &= _scope_eq(quotas_long[c], val)
            touched = sign[m]
        signs = set(touched.unique())
        if len(signs) > 1:
            raise ValueError(
                f"{func.__name__}: the rows in scope mix positive and "
                f"negative cascades. Narrow scope= to one sign (e.g. one "
                f"component) per call.")
        s = signs.pop() if signs else 1
        part = quotas_long[sign == s]
        part.attrs = dict(quotas_long.attrs)
        rest = quotas_long[sign != s]
        if s > 0:
            res = func(part, *args, **kwargs)
        else:
            kw = dict(kwargs)
            for a in amount_args:
                if kw.get(a) is not None:
                    kw[a] = -kw[a]
            res = func(_negate(part), *args, **kw)
            res = (_negate(res[0]), _negate_report(res[1])) + tuple(res[2:])
        edited = _stitch(quotas_long, [res[0], rest])
        return (edited,) + tuple(res[1:])
    return wrapper


def exact_units(func):
    """Decorator (BFR-02): settle an editor's result in whole units so
    parent == sum(children) to the cent after the edit. Pinned rows are
    never touched; gaps larger than rounding are left for the caller."""
    import functools

    @functools.wraps(func)
    def wrapper(quotas_long, *args, **kwargs):
        res = func(quotas_long, *args, **kwargs)
        edited = res[0]
        unit = quotas_long.attrs.get("unit", 0.01) \
            if isinstance(quotas_long, pd.DataFrame) else 0.01
        if unit is None or not isinstance(edited, pd.DataFrame) or \
                not {"node_id", "parent", "depth"} <= set(edited.columns):
            return res
        keys = _resolve_keys(edited, kwargs.get("row_keys"))
        keys = [k for k in keys if k in edited.columns]
        fixed = set(edited.index[edited["is_pinned"].fillna(False)
                                 .astype(bool)]) \
            if "is_pinned" in edited.columns else set()
        try:
            settle_frame(edited, keys, unit, fixed_idx=fixed)
        except Exception:      # never let tidy-up hide the real result
            pass
        return res
    return wrapper


# ----------------------------------------------------------------------
# apply_pins
# ----------------------------------------------------------------------
def apply_pins(
    quotas_long: pd.DataFrame,
    pins: List[Pin],
    freeze_nodes: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
    on_missing: str = "error",
    on_overshoot: str = "error",
    hedge: Any = None,
    on_conflict: str = "error",
    subset: Optional[List[str]] = None,
    *,
    absorb: str = "siblings",
    max_absorb_level: Optional[str] = None,
    count_pinned_as_net: bool = True,
    locks: Optional[List[Lock]] = None,
    precedence: Tuple[str, ...] = ("lock", "pin", "floor"),
    on_error: str = "raise",
    unit: Optional[float] = 0.01,
    allow_duplicate_refs: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply aggregate pins to a cascade_many output.

    The sibling-absorption mechanics (scopes, protection-aware subtree
    rescale, remainder pins, hedge-ratio preservation, ``on_conflict``,
    ``subset`` fast path) are documented on
    ``pins._apply_pins_legacy`` and unchanged. v0.47.0 changes what
    happens when the pins CANNOT be honoured and adds new ways to
    absorb them.

    on_overshoot  (BFR-04 — default changed from "allow")
        "error" (default) — raise PinConflictError whenever the result
            would leave node != sum(children) or a pin off its total.
        "report" — return the UNMODIFIED input plus the report; never a
            partially applied frame. ("allow" is a deprecated alias.)
        "scale_approved_pins" — fit pins proportionally (the old
            "scale_pins", still accepted with a DeprecationWarning);
            every scaled pin shows requested vs effective in the report
            (status "scaled") and in the ledger.
        "rebalance" — unchanged.
        No setting returns an identity-broken frame.
    absorb  (BFR-06)
        "siblings" (default) — unpinned same-parent siblings absorb.
            Offsetting pinned siblings net out first
            (``count_pinned_as_net``), so S1 +100 / S2 -100 is accepted
            with no change to anyone else.
        "nearest" — siblings absorb up to capacity; the overflow
            re-totals the parent (recorded as an ``auto_parent`` ledger
            row) and escalates to the nearest ancestor with free
            capacity. Reaching the root (or ``max_absorb_level``, or a
            lock) with money left raises.
        "pool" — absorb pro rata across the whole cascade's free leaves.
        <level name> — absorb pro rata across the pinned node's ancestor
            at that level.
        These modes run on a joint engine: pins are applied deepest
        first and netted per absorbing region, so the result does not
        depend on pin order.
    locks, precedence  (BFR-07)
        ``Lock`` envelopes are equality constraints per cascade row:
        children of a locked node can be pinned as long as their sum
        stays inside it; nothing escalates through a lock. A pin on the
        locked node that disagrees with the envelope gets
        ``status="ignored_locked"``. Only the order
        ("lock", "pin", "floor") is supported.
    on_error  (BFR-13)
        "raise" (default) or "collect" — return the unmodified input and
        a per-pin status table (ref, status, cell, residual, conflicts,
        hint) instead of raising.
    unit  (BFR-02)
        Results are settled in whole units so parent == sum(children)
        in cents after the edit. ``None`` skips settlement.

    Returns ``(edited_df, report)``. The report keeps its v0.46 columns
    and gains ``ref`` and ``status``; ``feasible`` now means "the pin is
    at its total and no identity is broken" (no more false alarms on
    consistent nested pins). ``edited_df.attrs['ledger']`` holds the
    adjustment ledger (see :func:`ledger`); frames with negative
    cascades take ``Pin(..., allow_negative=True)``.
    """
    if on_overshoot not in _ON_OVERSHOOT:
        raise ValueError(f"on_overshoot must be one of "
                         f"{_ON_OVERSHOOT[:4]}, got '{on_overshoot}'.")
    if on_error not in ("raise", "collect"):
        raise ValueError("on_error must be 'raise' or 'collect', "
                         f"got '{on_error}'.")
    if tuple(precedence) != ("lock", "pin", "floor"):
        raise ValueError("Only precedence=('lock', 'pin', 'floor') is "
                         "supported.")
    if on_overshoot == "allow":
        warnings.warn(
            "apply_pins(on_overshoot='allow') is deprecated: it returned "
            "identity-broken frames. It now behaves as 'report' (the "
            "input is returned unmodified with the report).",
            DeprecationWarning, stacklevel=2)
        on_overshoot = "report"
    if on_overshoot == "scale_pins":
        warnings.warn(
            "on_overshoot='scale_pins' was renamed "
            "'scale_approved_pins'.", DeprecationWarning, stacklevel=2)
        on_overshoot = "scale_approved_pins"
    kw = dict(freeze_nodes=freeze_nodes, row_keys=row_keys,
              on_missing=on_missing, on_overshoot=on_overshoot, hedge=hedge,
              on_conflict=on_conflict, subset=subset, absorb=absorb,
              max_absorb_level=max_absorb_level,
              count_pinned_as_net=count_pinned_as_net,
              locks=list(locks or []), unit=unit,
              allow_duplicate_refs=allow_duplicate_refs)
    if on_error == "collect":
        try:
            return _apply_pins_signed(quotas_long, list(pins), **kw)
        except PinConflictError as exc:
            return quotas_long.copy(), _status_table(pins, exc)
    return _apply_pins_signed(quotas_long, list(pins), **kw)


def _status_table(pins: List[Pin], exc: PinConflictError) -> pd.DataFrame:
    rows = []
    hit = set(exc.pins)
    for i, p in enumerate(pins):
        ref = pin_ref(p, i)
        bad = ref in hit
        rows.append({
            "pin_ref": ref, "pin_node": p.node,
            "status": ("conflict" if bad else "not_applied"),
            "cell": dict(exc.cell) if bad else None,
            "residual": exc.residual if bad else 0.0,
            "conflicts": sorted((hit - {ref}) | set(exc.locks)
                                | set(exc.floors)) if bad else [],
            "hint": truncate_message(str(exc), 300) if bad else
            "batch rejected atomically — fix the conflicting pins",
            "candidate_absorbers": list(exc.candidate_absorbers)
            if bad else []})
    out = pd.DataFrame(rows)
    out.attrs["error"] = exc
    return out


def _apply_pins_signed(quotas_long, pins, **kw):
    """Split positive / negative cascades and mirror the negative ones."""
    has_neg = bool((quotas_long["base_quota"] < 0).any()) or \
        any(p.total < 0 for p in pins)
    if not has_neg:
        return _apply_pins_core(quotas_long, pins, **kw)
    keys = _resolve_keys(quotas_long, kw.get("row_keys"))
    sign = _cascade_signs(quotas_long, keys)
    pos_p, neg_p, order = [], [], []
    for i, p in enumerate(pins):
        m = _pin_mask(quotas_long, p)
        ss = set(sign[m].unique())
        if len(ss) > 1:
            raise PinConflictError(
                f"Pin {pin_ref(p, i)} spans positive and negative "
                f"cascades; scope it to one sign (e.g. one component).",
                pins=[pin_ref(p, i)])
        s = ss.pop() if ss else (-1 if p.total < 0 else 1)
        if s < 0 and p.total > 0:
            raise PinConflictError(
                f"Pin {pin_ref(p, i)} sets a positive total "
                f"({p.total:,.2f}) on a negative cascade.",
                pins=[pin_ref(p, i)], residual=p.total)
        if s > 0 and p.total < 0:
            raise PinConflictError(
                f"Pin {pin_ref(p, i)} sets a negative total "
                f"({p.total:,.2f}) on a positive cascade.",
                pins=[pin_ref(p, i)], residual=p.total)
        q = p if p.ref else p.replace(ref=pin_ref(p, i))
        if s < 0:
            neg_p.append(q.replace(total=-q.total))
        else:
            pos_p.append(q)
        order.append((s, len(neg_p) - 1 if s < 0 else len(pos_p) - 1))
    parts, reps = [], {}
    for s, plist in ((1, pos_p), (-1, neg_p)):
        part = quotas_long[sign == s]
        part.attrs = dict(quotas_long.attrs)
        if not len(part):
            continue
        if not plist:
            parts.append(part)
            continue
        if s < 0:
            e, r = _apply_pins_core(_negate(part), plist, **kw)
            e, r = _negate(e), _negate_report(r)
            led = []
            for row in e.attrs.get("ledger") or []:
                row = dict(row)
                for c in ("before", "after", "delta"):
                    row[c] = -row[c]
                led.append(row)
            e.attrs["ledger"] = _cents.Records(led)
        else:
            e, r = _apply_pins_core(part, plist, **kw)
        parts.append(e)
        reps[s] = r
    ledg = []
    for p_ in parts:
        ledg += list(p_.attrs.get("ledger") or [])
    edited = _stitch(quotas_long, parts)
    edited.attrs["ledger"] = _cents.Records(ledg)
    rows = []
    for s, j in order:
        if s in reps and j < len(reps[s]):
            rows.append(reps[s].iloc[j])
    report = pd.DataFrame(rows).reset_index(drop=True)
    return edited, report


def _apply_pins_core(quotas_long, pins, freeze_nodes, row_keys, on_missing,
                     on_overshoot, hedge, on_conflict, subset, absorb,
                     max_absorb_level, count_pinned_as_net, locks, unit,
                     allow_duplicate_refs):
    required = {"node_id", "parent", "depth", "base_quota", "cascaded_quota"}
    missing = required - set(quotas_long.columns)
    if missing:
        raise ValueError(f"quotas_long is missing required columns "
                         f"{sorted(missing)}.")
    u = unit if unit is not None else 0.01
    keys = _resolve_keys(quotas_long, row_keys)
    active, refs, dropped = _normalise_pins(
        quotas_long, pins, on_missing, allow_duplicate_refs)
    use_new = absorb != "siblings" or bool(locks)
    generated: List[Dict[str, Any]] = []
    causes = None
    status_over: Dict[int, str] = {}
    edited = report_df = None
    problem: Optional[PinConflictError] = None

    def _legacy(policy):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            e, r = _pins._apply_pins_legacy(
                quotas_long, active, freeze_nodes=freeze_nodes,
                row_keys=row_keys, on_missing=on_missing,
                on_overshoot=policy, hedge=hedge, on_conflict=on_conflict,
                subset=subset)
        return e, r, caught

    def _check(e, r):
        """Identity gaps / missed pins on a candidate result."""
        if unit is not None:
            fixed = set(e.index[e["is_pinned"].astype(bool)]) \
                if "is_pinned" in e.columns else set()
            settle_frame(e, keys, u, fixed_idx=fixed)
        gaps = identity_gaps(e, keys, u)
        missed = []
        for i, p in enumerate(active):
            if i < len(r) and bool(r.iloc[i].get("skipped", False)):
                continue
            if i < len(r) and on_conflict != "error" and \
                    r.iloc[i].get("conflict") is not None:
                continue      # overlap policy chosen by the caller (#63)
            col = "base_quota" if p.basis == "base" else "cascaded_quota"
            ach = float(e.loc[_pin_mask(e, p), col].sum())
            if abs(ach - p.total) > max(u / 2, p.tolerance) + 1e-9:
                missed.append((i, ach))
        return gaps, missed

    if not use_new:
        policy = {"error": "allow", "report": "allow",
                  "scale_approved_pins": "scale_pins",
                  "rebalance": "rebalance"}[on_overshoot]
        edited, report_df, caught = _legacy(policy)
        gaps, missed = _check(edited, report_df)
        scaled_ok = on_overshoot in ("scale_approved_pins", "rebalance")
        if (gaps or (missed and not scaled_ok)) and count_pinned_as_net \
                and subset is None and on_conflict == "error" \
                and all(not p.exclude for p in active):
            # joint retry: nets offsetting pins / consistent nested pins
            try:
                e2, rows2, gen2, causes2, st2 = _hier_apply(
                    quotas_long, active, refs, keys, freeze_nodes, [],
                    "siblings", None, u, hedge)
                g2 = identity_gaps(e2, keys, u)
                if not g2:
                    edited, report_df = e2, pd.DataFrame(rows2)
                    generated, causes, status_over = gen2, causes2, st2
                    gaps, missed, caught = [], [], []
            except (PinConflictError, ValueError):
                pass
        if gaps or (missed and not scaled_ok):
            bad_refs = [refs[i] for i, _ in missed]
            if gaps and not bad_refs:
                # pins whose parent is a broken node
                broken = {g["node_id"] for g in gaps}
                par_of = dict(zip(quotas_long["node_id"],
                                  quotas_long["parent"]))
                bad_refs = [r for p, r in zip(active, refs)
                            if par_of.get(p.node) in broken
                            or p.node in broken] or list(refs)
            first = gaps[0] if gaps else {}
            resid = (first.get("gap") if gaps else
                     active[missed[0][0]].total - missed[0][1])
            cell = {k: first.get(k) for k in keys} if gaps else \
                dict(active[missed[0][0]].scope)
            cand = []
            if gaps:
                par_of = dict(zip(quotas_long["node_id"],
                                  quotas_long["parent"]))
                pinned_nodes = {p.node for p in active}
                cand = sorted({n for n, pr in par_of.items()
                               if pr == first["node_id"]
                               and (n in pinned_nodes
                                    or n in set(freeze_nodes or []))})
            problem = PinConflictError(
                f"apply_pins: the pins cannot be honoured without breaking "
                f"an identity — {len(gaps)} parent/child gap(s)"
                + (f" (first: '{first.get('node_id')}' off by "
                   f"{first.get('gap'):,.2f} in {cell})" if gaps else "")
                + (f"; {len(missed)} pin(s) off their total" if missed
                   else "")
                + f". Pins involved: {bad_refs[:10]}. Options: "
                f"absorb='nearest' (escalate to an ancestor with "
                f"capacity), on_overshoot='scale_approved_pins', or "
                f"on_overshoot='report' to inspect without applying.",
                cell=cell, pins=bad_refs, residual=resid or 0.0,
                candidate_absorbers=cand)
        else:
            no_hedge = bool((quotas_long["cascaded_quota"]
                             == quotas_long["base_quota"]).all())
            for w in caught:
                msg = str(w.message)
                if "could not be absorbed" in msg or \
                        "collectively break" in msg or \
                        "will not sum to the pin" in msg:
                    continue          # resolved or re-raised structurally
                if "zero-baseline row(s) received money" in msg:
                    if no_hedge:
                        continue      # no hedge anywhere: ratio is 1
                    warnings.warn(str(w.message), ZeroBaselineWarning,
                                  stacklevel=4)
                    continue
                warnings.warn(w.message, w.category, stacklevel=4)
    else:
        try:
            edited, rows, generated, causes, status_over = _hier_apply(
                quotas_long, active, refs, keys, freeze_nodes, locks,
                absorb, max_absorb_level, u, hedge)
            report_df = pd.DataFrame(rows)
            gaps = identity_gaps(edited, keys, u)
            if gaps:
                problem = PinConflictError(
                    f"apply_pins: {len(gaps)} identity gap(s) remain "
                    f"(first {gaps[0]}).", cell=gaps[0], pins=list(refs),
                    residual=gaps[0]["gap"])
        except PinConflictError as exc:
            problem = exc
            _, report_df, _ = (None, None, None)

    if problem is not None:
        if on_overshoot == "report":
            out = quotas_long.copy()
            if report_df is None:
                report_df = pd.DataFrame(
                    [{"pin_node": p.node, "requested_total": p.total,
                      "feasible": False} for p in active])
            report_df = report_df.copy()
            report_df["ref"] = refs[:len(report_df)]
            report_df["feasible"] = [
                bool(f) and r not in problem.pins for f, r in
                zip(report_df.get("feasible", [False] * len(report_df)),
                    report_df["ref"])]
            report_df["status"] = [
                "conflict" if r in problem.pins else "not_applied"
                for r in report_df["ref"]]
            report_df["applied"] = False
            out.attrs["pin_error"] = str(problem)
            out.attrs["ledger"] = _cents.Records()
            warnings.warn(
                f"apply_pins(on_overshoot='report'): nothing was applied "
                f"— {truncate_message(str(problem), 400)}",
                IdentityBreakWarning, stacklevel=4)
            return out, report_df
        raise problem

    # ---- success: report + ledger --------------------------------------
    report_df = report_df.copy()
    report_df["ref"] = refs[:len(report_df)]
    st = []
    feas = []
    for i, p in enumerate(active):
        row = report_df.iloc[i]
        col = "base_quota" if p.basis == "base" else "cascaded_quota"
        ach = float(edited.loc[_pin_mask(edited, p), col].sum())
        if bool(row.get("skipped", False)):
            st.append("skipped")
            feas.append(bool(row.get("feasible", False)))
            continue
        report_df.iat[i, report_df.columns.get_loc("achieved_total")] = \
            round(ach, 2)
        hit = abs(ach - p.total) <= max(u / 2, p.tolerance) + 1e-9
        if i in status_over:
            st.append(status_over[i])
            feas.append(True)
        elif not hit and on_conflict != "error" and \
                row.get("conflict") is not None:
            st.append("overridden")
            feas.append(False)
        elif not hit:
            st.append("scaled")
            feas.append(False)
            generated.append({"ref": refs[i], "origin": "scale",
                              "node": p.node, "is_leaf": False,
                              "scope": dict(p.scope),
                              "before": round(p.total, 2),
                              "after": round(ach, 2),
                              "delta": round(ach - p.total, 2),
                              "caused_by": "scale_approved_pins"})
        else:
            st.append("applied")
            feas.append(True)
    report_df["status"] = st
    report_df["feasible"] = feas
    if "effective_total" not in report_df.columns and \
            "achieved_total" in report_df.columns:
        report_df["effective_total"] = report_df["achieved_total"]
    for d in dropped:
        report_df = pd.concat([report_df, pd.DataFrame([{
            "pin_node": pins[d["i"]].node,
            "requested_total": pins[d["i"]].total, "feasible": False,
            "skipped": True, "reason": d["reason"], "ref": d["ref"],
            "status": d["status"]}])], ignore_index=True)
    edited.attrs["ledger"] = _cents.Records(build_ledger(
        quotas_long, edited, active, refs, keys, u, generated=generated,
        causes=causes))
    if "overshoot_report" not in edited.attrs:
        edited.attrs["overshoot_report"] = []
    return edited, report_df


def validate_pins(
    quotas_long: pd.DataFrame,
    pins: List[Pin],
    targets: Optional[pd.DataFrame] = None,
    target_col: Optional[str] = None,
    hedge: Any = None,
    row_keys: Optional[List[str]] = None,
    freeze_nodes: Optional[List[str]] = None,
    tolerance: float = 0.05,
    *,
    by: str = "parent",
    locks: Optional[List[Lock]] = None,
    absorb: str = "siblings",
) -> pd.DataFrame:
    """
    Dry-run a pin batch without touching the frame.

    by="parent" (default) — the v0.44 feasibility table: one row per
        (cascade, parent) with capacity, slack and ``feasible`` (see
        ``pins._validate_pins_parent``).
    by="pin" (BFR-13) — one row per pin: ``pin_ref``, ``status`` ("ok",
        "conflict", "not_applied", "skipped", "ignored_locked" ...),
        ``cell``, ``residual``, ``conflicts`` (the other pins / locks in
        the conflicting set), ``hint`` and ``candidate_absorbers``.
        Every failure maps to input pin refs — nothing to parse out of
        an error string. ``locks`` / ``absorb`` are honoured exactly as
        ``apply_pins`` would.
    """
    if by not in ("parent", "pin"):
        raise ValueError("by must be 'parent' or 'pin'.")
    if by == "parent":
        return _pins._validate_pins_parent(
            quotas_long, pins, targets=targets, target_col=target_col,
            hedge=hedge, row_keys=row_keys, freeze_nodes=freeze_nodes,
            tolerance=tolerance)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, rep = apply_pins(quotas_long, pins, freeze_nodes=freeze_nodes,
                            row_keys=row_keys, hedge=hedge,
                            locks=locks, absorb=absorb, on_error="collect")
    if "pin_ref" in rep.columns:
        return rep
    rows = []
    for r in rep.to_dict("records"):
        st = r.get("status")
        rows.append({"pin_ref": r.get("ref"), "pin_node": r.get("pin_node"),
                     "status": "ok" if st == "applied" else st,
                     "cell": None, "residual": 0.0, "conflicts": [],
                     "hint": (None if st == "applied" else
                              "the node is locked; the pin was ignored"
                              if st == "ignored_locked" else r.get("reason")),
                     "candidate_absorbers": []})
    return pd.DataFrame(rows)
