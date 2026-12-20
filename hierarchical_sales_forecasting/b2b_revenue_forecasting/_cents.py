"""
Integer-unit money arithmetic (BFR-02).

Everything that has to tie "to the cent" goes through this module:
amounts are converted to whole units (``unit=0.01`` -> cents), split with
the largest-remainder method, and converted back. No float is ever
rounded independently of its siblings.
"""
import math
from typing import Dict, Hashable, Iterable, List, Optional, Sequence

import numpy as np

class Records(list):
    """A list of record dicts that is safe to keep in ``DataFrame.attrs``.

    pandas deep-copies ``attrs`` on EVERY operation; a ledger with
    thousands of rows would make each ``==`` on the frame take
    milliseconds. Records are immutable by convention, so a deep copy
    returns the same object — attrs stay O(1) to carry around.
    """

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self


TIE_BREAKS = ("stable", "by_key", "largest_value")
ROUNDINGS = ("largest_remainder", "none", "independent")


def csv_text(df) -> str:
    """CSV with "\\n" line endings on every pandas version (the keyword
    was renamed from line_terminator to lineterminator in pandas 1.5)."""
    try:
        return df.to_csv(index=False, lineterminator="\n")
    except TypeError:                                 # pandas < 1.5
        return df.to_csv(index=False, line_terminator="\n")


def group_positions(df, cols) -> list:
    """Positional row indices of every group of ``df`` by ``cols`` (first
    appearance order) — a version-proof stand-in for ``.groupby().indices``
    whose key shape changes across pandas releases."""
    if len(df) == 0:
        return []
    code = df.groupby(list(cols), sort=False, dropna=False).ngroup() \
        .to_numpy()
    order = np.argsort(code, kind="stable")
    cuts = np.flatnonzero(np.diff(code[order])) + 1
    return [g for g in np.split(order, cuts)]


def to_units(value: float, unit: float = 0.01) -> int:
    """Round one amount to whole units, half away from zero (so +x and
    -x always round to mirror images)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0
    q = float(value) / unit
    # nudge: 1.005/0.01 is 100.49999999999999 in binary floating point
    r = math.floor(abs(q) + 0.5 + 1e-9)
    return int(-r if q < 0 else r)


def units_array(values: Iterable[float], unit: float = 0.01) -> np.ndarray:
    return np.array([to_units(v, unit) for v in values], dtype=np.int64)


def from_units(units, unit: float = 0.01):
    """Whole units back to a float amount with no binary dust."""
    nd = max(0, int(round(-math.log10(unit)))) if unit < 1 else 0
    if isinstance(units, (int, np.integer)):
        return round(int(units) * unit, nd)
    return np.round(np.asarray(units, dtype=np.int64) * unit, nd)


def decimals(unit: float) -> int:
    return max(0, int(round(-math.log10(unit)))) if unit < 1 else 0


def _order(n: int, keys: Optional[Sequence[Hashable]], raw: np.ndarray,
           tie_break: str) -> np.ndarray:
    """Deterministic priority rank used to break exact remainder ties."""
    if tie_break == "by_key" and keys is not None:
        idx = sorted(range(n), key=lambda i: (str(keys[i]), i))
    elif tie_break == "largest_value":
        idx = sorted(range(n), key=lambda i: (-abs(float(raw[i])), i))
    else:                                   # "stable": input order
        idx = list(range(n))
    rank = np.empty(n, dtype=np.int64)
    rank[idx] = np.arange(n)
    return rank


def allocate_units(raw: Sequence[float], total: int,
                   keys: Optional[Sequence[Hashable]] = None,
                   tie_break: str = "stable",
                   reference: Optional[Sequence[Optional[int]]] = None,
                   fixed: Optional[Sequence[bool]] = None) -> np.ndarray:
    """
    Largest-remainder split of ``total`` whole units across ``raw``.

    ``raw`` are the ideal (fractional) amounts ALREADY EXPRESSED IN UNITS;
    they need not sum exactly to ``total`` (float noise, a re-based
    parent) — they are rescaled first when they do not. The result is an
    int64 array summing exactly to ``total``.

    * Same-sign inputs are split on magnitudes, so the split of ``-T`` is
      the exact mirror of the split of ``+T`` (signed rounding, BFR-01).
    * Entries with ``raw == 0`` never receive a residual unit unless
      every entry is zero (no cent dust on zero-weight leaves).
    * ``fixed[i]`` pins entry i at ``round(raw[i])``; the others absorb.
    * ``reference`` (BFR-15): previously published units. Where a
      reference value is still a valid rounding of the new ideal amount
      (within one unit) it is kept, so unrelated cents do not churn.
    * Ties are broken deterministically by ``tie_break``.
    """
    if tie_break not in TIE_BREAKS:
        raise ValueError(f"tie_break must be one of {TIE_BREAKS}, "
                         f"got {tie_break!r}.")
    x = np.asarray(list(raw), dtype=float)
    n = len(x)
    total = int(total)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    x = np.where(np.isfinite(x), x, 0.0)
    out = np.zeros(n, dtype=np.int64)
    free = np.ones(n, dtype=bool)
    if fixed is not None:
        fx = np.asarray(list(fixed), dtype=bool)
        for i in np.where(fx)[0]:
            out[i] = to_units(x[i], 1.0)
        free = ~fx
    rest = total - int(out[~free].sum())
    fi = np.where(free)[0]
    if len(fi) == 0:
        return out
    xf = x[fi]
    s = float(xf.sum())
    if rest == 0 and not np.any(xf != 0):
        return out
    # mixed signs: generic floor + residual
    same_sign = (np.all(xf >= 0) and rest >= 0) or (np.all(xf <= 0) and rest <= 0)
    if same_sign:
        sign = -1 if (rest < 0 or (rest == 0 and s < 0)) else 1
        mag = np.abs(xf)
        tgt = abs(rest)
        ms = float(mag.sum())
        if ms <= 0:
            ideal = np.full(len(fi), tgt / len(fi))
        else:
            ideal = mag * (tgt / ms) if abs(ms - tgt) > 1e-9 * max(1.0, tgt) \
                else mag
        base = np.floor(ideal + 1e-9).astype(np.int64)
        frac = ideal - base
        eligible = (mag > 0) if ms > 0 else np.ones(len(fi), dtype=bool)
        k = fi if keys is None else [keys[i] for i in fi]
        rank = _order(len(fi), None if keys is None else k, ideal, tie_break)
        if reference is not None:
            ref = [reference[i] for i in fi]
            for j, rv in enumerate(ref):
                if rv is None or (isinstance(rv, float) and math.isnan(rv)):
                    continue
                rm = abs(int(rv))
                if (int(rv) == 0 or (int(rv) > 0) == (sign > 0)) and \
                        abs(rm - ideal[j]) < 1.0 - 1e-9 and rm >= 0:
                    # keep the published cent: make it the floor and
                    # remove (or saturate) its claim on the residual
                    base[j] = rm
                    frac[j] = -1.0
        resid = int(tgt - int(base.sum()))
        if resid > 0:
            cand = [j for j in range(len(fi)) if eligible[j] and frac[j] >= 0]
            cand.sort(key=lambda j: (-round(frac[j], 9), rank[j]))
            if not cand:
                cand = sorted(range(len(fi)), key=lambda j: rank[j])
            j = 0
            while resid > 0:
                base[cand[j % len(cand)]] += 1
                resid -= 1
                j += 1
        elif resid < 0:
            cand = [j for j in range(len(fi)) if base[j] > 0]
            # give back from entries that were kept at a reference above
            # their ideal first, then the smallest remainders
            cand.sort(key=lambda j: (-(base[j] - ideal[j]), -rank[j]))
            j = 0
            while resid < 0 and cand:
                jj = cand[j % len(cand)]
                if base[jj] > 0:
                    base[jj] -= 1
                    resid += 1
                j += 1
                if j > 10 * len(cand) + abs(resid) + 10:
                    break
        out[fi] = sign * base
        return out
    # ---- mixed-sign siblings: floor everything, hand out the residual
    if abs(s) > 0 and abs(s - rest) > 1e-9 * max(1.0, abs(rest)) and rest != 0:
        ideal = xf * (rest / s) if s != 0 else xf
    else:
        ideal = xf
    base = np.floor(ideal + 1e-9).astype(np.int64)
    frac = ideal - base
    rank = _order(len(fi), None if keys is None else [keys[i] for i in fi],
                  ideal, tie_break)
    resid = int(rest - int(base.sum()))
    cand = sorted(range(len(fi)),
                  key=lambda j: (-round(frac[j], 9), rank[j]))
    j = 0
    step = 1 if resid > 0 else -1
    while resid != 0 and cand:
        base[cand[j % len(cand)]] += step
        resid -= step
        j += 1
    out[fi] = base
    return out


def split_amount(total: float, weights: Sequence[float], unit: float = 0.01,
                 keys: Optional[Sequence[Hashable]] = None,
                 tie_break: str = "stable",
                 reference: Optional[Sequence[Optional[float]]] = None
                 ) -> np.ndarray:
    """Split a currency ``total`` by ``weights`` into exact unit multiples
    (returned as floats). All-zero weights split equally."""
    t = to_units(total, unit)
    w = np.asarray(list(weights), dtype=float)
    w = np.where(np.isfinite(w), w, 0.0)
    ws = float(np.abs(w).sum())
    raw = (np.full(len(w), t / max(len(w), 1)) if ws == 0
           else np.abs(w) / ws * t)
    ref = None
    if reference is not None:
        ref = [None if (r is None or (isinstance(r, float) and math.isnan(r)))
               else to_units(r, unit) for r in reference]
    return from_units(allocate_units(raw, t, keys=keys, tie_break=tie_break,
                                     reference=ref), unit)


def round_tree(nodes: List[Hashable], parent: Dict[Hashable, Optional[Hashable]],
               raw: Dict[Hashable, float], unit: float = 0.01,
               tie_break: str = "stable", hedge_at: Optional[Dict] = None,
               fixed: Optional[set] = None,
               reference: Optional[Dict[Hashable, float]] = None,
               root_units: Optional[Dict[Hashable, int]] = None
               ) -> Dict[Hashable, int]:
    """
    Top-down exact rounding of one cascade (BFR-02).

    ``nodes`` are in top-down order. For every parent whose raw children
    conserve it (children sum to parent x hedge), the children are
    re-split by largest remainder against the parent's ALREADY ROUNDED
    units — so parent == sum(children) holds in integer units at every
    depth. Sibling sets that are deliberately non-conserving (stranded
    gates, over-pinned pools) are rounded against their own raw sum, so
    documented gaps stay exactly as reported.
    """
    kids: Dict[Hashable, List[Hashable]] = {}
    for n in nodes:
        p = parent.get(n)
        if p is not None and p in raw:
            kids.setdefault(p, []).append(n)
    out: Dict[Hashable, int] = {}
    fixed = fixed or set()
    for n in nodes:
        if n not in out:                       # a root
            out[n] = (root_units[n] if root_units and n in root_units
                      else to_units(raw[n], unit))
        ch = kids.get(n)
        if not ch:
            continue
        h = 1.0 if hedge_at is None else float(hedge_at.get(n, 1.0))
        rv = np.array([raw[c] for c in ch], dtype=float) / unit
        rsum = float(rv.sum())
        expect = raw[n] * h / unit
        if abs(rsum - expect) <= max(0.51, 1e-9 * abs(expect)):
            tgt = out[n] if h == 1.0 else to_units(out[n] * unit * h, unit)
        else:                                  # intentional gap: keep it
            tgt = to_units(rsum * unit, unit)
        ref = None
        if reference is not None:
            ref = [None if c not in reference or reference[c] is None
                   else to_units(reference[c], unit) for c in ch]
        fx = [c in fixed for c in ch] if fixed else None
        alloc = allocate_units(rv, tgt, keys=ch, tie_break=tie_break,
                               reference=ref, fixed=fx)
        for c, a in zip(ch, alloc):
            out[c] = int(a)
    return out


def row_keys(frame) -> np.ndarray:
    """One stable string key per row: every value passed through ``str``
    and joined with "|". Unlike ``frame.astype(str).agg("|".join, axis=1)``
    this survives missing values (None / NaN) on every supported pandas —
    newer versions keep them missing under ``astype(str)`` and the join
    then fails on a float."""
    if not len(frame):
        return np.array([], dtype=object)
    cols = [frame[c].map(str).to_numpy(dtype=object) for c in frame.columns]
    if not cols:
        return np.array([""] * len(frame), dtype=object)
    out = cols[0]
    for c in cols[1:]:
        out = out + "|" + c
    return out
