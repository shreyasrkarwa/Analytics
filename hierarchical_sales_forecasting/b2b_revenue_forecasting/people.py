"""
The person-target layer (BFR-29 .. BFR-35).

Territory (leaf) targets become person targets through an effective-dated
assignment model:

    territory  <-  position (seat)  <-  person, for a date range

Everything is done in whole units and fail-closed: money that cannot be
assigned with certainty (a vacant seat, an invalid interval, overlapping
holders, splits that do not sum to 100%) is WITHHELD with a reason, so

    sum(person full-seat) + sum(withheld) == territory target

per territory x cell x sub-period, to the unit. Only opaque ids are
needed — never names.
"""
import dataclasses
import hashlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting.errors import BFRError

WITHHOLD_REASONS = ("vacant", "invalid_interval", "overlap", "unmapped",
                    "split_not_100")
_CANON = ["territory_id", "position_id", "person_id", "start", "end",
          "split_pct", "role_type"]


def frame_checksum(df: pd.DataFrame, cols: Optional[List[str]] = None) -> str:
    """Deterministic sha256 of a frame's content (row order-insensitive)."""
    d = df if cols is None else df[cols]
    d = d.reindex(sorted(d.columns), axis=1)
    txt = d.astype(str)
    txt = txt.sort_values(list(txt.columns), kind="stable")
    return hashlib.sha256(_cents.csv_text(txt).encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------
# Roles (BFR-32)
# ----------------------------------------------------------------------
@dataclasses.dataclass
class RoleAdapter:
    """
    How one role type maps to territory cells.

    name : the value found in the assignments' role column.
    credit : "exclusive" — the role OWNS the cells; all exclusive roles
        on a territory share it by split % and conserve to it.
        "multi" — intentional multi-crediting (overlays / specialists):
        the person is credited with the cells they cover and is NEVER
        part of the territory conservation check.
    coverage : which of a territory's cells the role covers — a callable
        ``(cells, assignment_row) -> cells subset or boolean mask`` or a
        ``{column: [values]}`` filter. None = every cell.
    split : optional assignments column holding this role's split %.
    """
    name: str
    coverage: Optional[Union[Callable[[pd.DataFrame, pd.Series], Any],
                             Dict[str, list]]] = None
    credit: str = "multi"
    split: Optional[str] = None

    def __post_init__(self):
        if self.credit not in ("exclusive", "multi"):
            raise ValueError("RoleAdapter.credit must be 'exclusive' or "
                             f"'multi', got '{self.credit}'.")

    def cover(self, cells: pd.DataFrame, row: pd.Series) -> pd.DataFrame:
        if self.coverage is None:
            return cells
        if isinstance(self.coverage, dict):
            m = pd.Series(True, index=cells.index)
            for c, vals in self.coverage.items():
                vals = vals if isinstance(vals, (list, tuple, set)) else [vals]
                m &= cells[c].isin(list(vals))
            return cells[m]
        got = self.coverage(cells, row)
        if isinstance(got, pd.DataFrame):
            return got
        return cells[np.asarray(got, dtype=bool)]


ROLE_ADAPTERS: Dict[str, RoleAdapter] = {
    "IC": RoleAdapter("IC", credit="exclusive"),
    "pod": RoleAdapter("pod", credit="exclusive"),
    "overlay": RoleAdapter("overlay", credit="multi"),
    "manager": RoleAdapter("manager", credit="multi"),
}


def register_role(adapter: RoleAdapter) -> RoleAdapter:
    """Register a role type for every later ``assign_targets`` call. A new
    role needs nothing but its adapter — no change to core code."""
    ROLE_ADAPTERS[adapter.name] = adapter
    return adapter


# ----------------------------------------------------------------------
# Assignments (BFR-30)
# ----------------------------------------------------------------------
class Assignments:
    """
    A validated, frozen roster: which person fills which position on
    which territory, from when to when, at what split.

    Build with :meth:`from_frame`. ``frame`` holds the canonical columns
    (territory_id, position_id, person_id, start, end, split_pct,
    role_type) plus ``valid`` / ``invalid_reason`` / ``is_vacant`` /
    ``is_placeholder`` and any extra source columns (adapters may use
    them). Positions and people are separate ids throughout.
    """

    def __init__(self, frame: pd.DataFrame, period: Tuple[Any, Any],
                 as_of: Optional[Any], notes: Optional[List[str]] = None):
        self.frame = frame
        self.period = (pd.Timestamp(period[0]).normalize(),
                       pd.Timestamp(period[1]).normalize())
        self.as_of = None if as_of is None else pd.Timestamp(as_of)
        self.notes = list(notes or [])

    @property
    def invalid(self) -> pd.DataFrame:
        return self.frame[~self.frame["valid"]].reset_index(drop=True)

    def snapshot_id(self) -> str:
        cols = [c for c in _CANON + ["valid", "invalid_reason"]
                if c in self.frame.columns]
        return frame_checksum(self.frame, cols)

    @classmethod
    def from_frame(cls, df: pd.DataFrame,
                   territory_col: str = "territory_id",
                   position_col: str = "position_id",
                   person_col: str = "person_id",
                   start_col: str = "start", end_col: str = "end",
                   split_col: Optional[str] = "split_pct",
                   period: Optional[Tuple[Any, Any]] = None,
                   as_of: Optional[Any] = None,
                   on_invalid: str = "withhold",
                   *, role_col: Optional[str] = "role_type",
                   recorded_col: Optional[str] = None,
                   allow_open_end: bool = False) -> "Assignments":
        """
        Parameters
        ----------
        period : (start, end)
            The planning period; intervals are clipped to it.
        as_of : date, optional
            Snapshot date. With ``recorded_col`` (when each row was
            entered), rows recorded AFTER ``as_of`` are ignored, so a
            re-run on a later, edited roster reproduces the same output.
        on_invalid : "withhold" | "error"
            Invalid rows — reversed or missing dates, open-ended
            intervals (unless ``allow_open_end``), a position held by two
            people at once, a split outside (0, 100] — are never guessed:
            "withhold" keeps them flagged (their territory's money is
            withheld with the reason); "error" raises listing them.
        A null ``person_id`` is a VACANT seat, not an error.
        """
        if on_invalid not in ("withhold", "error"):
            raise ValueError("on_invalid must be 'withhold' or 'error'.")
        if period is None:
            raise ValueError("period=(start, end) is required.")
        need = [territory_col, position_col, person_col, start_col, end_col]
        miss = [c for c in need if c not in df.columns]
        if miss:
            raise ValueError(f"assignments frame is missing columns {miss}.")
        notes: List[str] = []
        src = df.copy()
        if recorded_col is not None and as_of is not None:
            if recorded_col not in src.columns:
                raise ValueError(f"recorded_col '{recorded_col}' not found.")
            late = pd.to_datetime(src[recorded_col]) > pd.Timestamp(as_of)
            if bool(late.any()):
                notes.append(f"{int(late.sum())} row(s) recorded after "
                             f"as_of={pd.Timestamp(as_of).date()} ignored")
            src = src[~late]
        f = pd.DataFrame({
            "territory_id": src[territory_col].astype(object),
            "position_id": src[position_col].astype(object),
            "person_id": src[person_col].astype(object),
            "start": pd.to_datetime(src[start_col], errors="coerce"),
            "end": pd.to_datetime(src[end_col], errors="coerce"),
        })
        f["split_pct"] = (pd.to_numeric(src[split_col], errors="coerce")
                          if split_col and split_col in src.columns else 100.0)
        f["split_pct"] = f["split_pct"].fillna(100.0)
        f["role_type"] = (src[role_col].fillna("IC").astype(str)
                          if role_col and role_col in src.columns else "IC")
        extra = [c for c in src.columns if c not in
                 {territory_col, position_col, person_col, start_col,
                  end_col, split_col, role_col} and c not in f.columns]
        for c in extra:
            f[c] = src[c].to_numpy()
        f = f.reset_index(drop=True)
        p0, p1 = pd.Timestamp(period[0]).normalize(), \
            pd.Timestamp(period[1]).normalize()
        if p1 < p0:
            raise ValueError("period end is before period start.")
        f["person_id"] = f["person_id"].where(f["person_id"].notna(), None)
        f["is_vacant"] = f["person_id"].isna()
        if "is_placeholder" not in f.columns:
            f["is_placeholder"] = False
        f["is_placeholder"] = f["is_placeholder"].fillna(False).astype(bool)
        reason = pd.Series([None] * len(f), dtype=object)
        open_end = f["end"].isna() & f["start"].notna()
        if allow_open_end:
            f.loc[open_end, "end"] = p1
            open_end = pd.Series(False, index=f.index)
        bad_dates = f["start"].isna() | f["end"].isna() | open_end | \
            (f["start"] > f["end"])
        reason[bad_dates] = "invalid_interval"
        bad_split = (f["split_pct"] <= 0) | (f["split_pct"] > 100)
        reason[bad_split & reason.isna()] = "split_not_100"
        ok_dates = ~bad_dates
        out_of = ok_dates & ((f["end"] < p0) | (f["start"] > p1))
        if bool(out_of.any()):
            notes.append(f"{int(out_of.sum())} row(s) outside the period "
                         f"dropped")
        f["start"] = f["start"].dt.normalize()
        f["end"] = f["end"].dt.normalize()
        f.loc[ok_dates, "start"] = f.loc[ok_dates, "start"].clip(lower=p0)
        f.loc[ok_dates, "end"] = f.loc[ok_dates, "end"].clip(upper=p1)
        keep = ~out_of
        f, reason = f[keep].reset_index(drop=True), \
            reason[keep].reset_index(drop=True)
        # one seat, one holder at a time
        live = reason.isna()
        for (_, _), idx in f[live].groupby(
                ["territory_id", "position_id"], sort=False,
                dropna=False).groups.items():
            idx = list(idx)
            if len(idx) < 2:
                continue
            g = f.loc[idx].sort_values("start", kind="stable")
            ii = list(g.index)
            for a in range(len(ii)):
                for b in range(a + 1, len(ii)):
                    if f.at[ii[b], "start"] <= f.at[ii[a], "end"]:
                        reason[ii[a]] = reason[ii[a]] or "overlap"
                        reason[ii[b]] = reason[ii[b]] or "overlap"
        f["valid"] = reason.isna().to_numpy()
        f["invalid_reason"] = reason.to_numpy()
        f = f.sort_values(["territory_id", "position_id", "start"],
                          kind="stable", na_position="last") \
            .reset_index(drop=True)
        bad = f[~f["valid"]]
        if len(bad) and on_invalid == "error":
            raise BFRError(
                f"{len(bad)} invalid assignment row(s): "
                f"{bad['invalid_reason'].value_counts().to_dict()}. First: "
                f"{bad.head(5)[_CANON + ['invalid_reason']].to_dict('records')}")
        return cls(f, (p0, p1), as_of, notes)


# ----------------------------------------------------------------------
# sub-period calendar
# ----------------------------------------------------------------------
def sub_period_bounds(labels: Sequence[Any], period: Tuple[Any, Any],
                      calendar: Optional[pd.DataFrame] = None,
                      sub_period_col: Optional[str] = None
                      ) -> Dict[Any, Tuple[pd.Timestamp, pd.Timestamp]]:
    """Start / end date of every sub-period label. Monthly labels
    ("2030-01", Period, Timestamp) are parsed; anything else needs a
    ``calendar`` frame with the label column plus ``start`` and ``end``."""
    out: Dict[Any, Tuple[pd.Timestamp, pd.Timestamp]] = {}
    if calendar is not None:
        col = sub_period_col if sub_period_col in calendar.columns else \
            calendar.columns[0]
        if not {"start", "end"} <= set(calendar.columns):
            raise ValueError("calendar needs 'start' and 'end' columns.")
        for lab, s, e in zip(calendar[col], calendar["start"],
                             calendar["end"]):
            out[lab] = (pd.Timestamp(s).normalize(),
                        pd.Timestamp(e).normalize())
    for lab in labels:
        if lab in out:
            continue
        if lab is None or (isinstance(lab, float) and lab != lab):
            out[lab] = (pd.Timestamp(period[0]).normalize(),
                        pd.Timestamp(period[1]).normalize())
            continue
        try:
            per = lab if isinstance(lab, pd.Period) else \
                pd.Period(str(lab), freq="M")
        except Exception as exc:
            raise BFRError(
                f"Cannot derive dates for sub-period label {lab!r}; pass "
                f"calendar=<frame with the label, start, end>.") from exc
        out[lab] = (per.start_time.normalize(), per.end_time.normalize())
    return out


def _days(a0, a1, b0, b1) -> int:
    lo, hi = max(a0, b0), min(a1, b1)
    return int((hi - lo).days) + 1 if hi >= lo else 0


# ----------------------------------------------------------------------
# PersonTargets
# ----------------------------------------------------------------------
class PersonTargets:
    """
    Result of :func:`assign_targets`.

    assigned : one row per person x position x territory x cell x
        sub-period: ``full_seat`` (and, after ``apply_policies``,
        ``prorated`` / ``personal`` with their factors), ``role_type``
        and ``credit_mode``.
    withheld : territory money not assigned, with a ``reason`` in
        {vacant, invalid_interval, overlap, unmapped, split_not_100}.
    Conservation (exclusive roles):
        sum(assigned.full_seat) + sum(withheld.amount) == territory
        amount, per territory x cell x sub-period, to the unit.
    """

    def __init__(self, assigned, withheld, assignments, leaf_targets, meta):
        self.assigned = assigned
        self.withheld = withheld
        self.assignments = assignments
        self.leaf_targets = leaf_targets
        self.meta = dict(meta)
        self.managers: Optional[pd.DataFrame] = None

    @property
    def dims(self) -> List[str]:
        return list(self.meta["dims"])

    @property
    def cell_cols(self) -> List[str]:
        return [self.meta["territory_col"]] + self.dims

    def copy(self) -> "PersonTargets":
        out = PersonTargets(self.assigned.copy(), self.withheld.copy(),
                            self.assignments, self.leaf_targets,
                            dict(self.meta))
        out.managers = None if self.managers is None else self.managers.copy()
        return out

    def exclusive(self) -> pd.DataFrame:
        return self.assigned[self.assigned["credit_mode"] == "exclusive"]

    def totals(self) -> Dict[str, float]:
        u = self.meta["unit"]
        ex = self.exclusive()
        a = int(_cents.units_array(ex["full_seat"].to_numpy(), u).sum())
        w = int(_cents.units_array(self.withheld["amount"].to_numpy(),
                                   u).sum()) if len(self.withheld) else 0
        t = int(self.meta["territory_units"])
        return {"assigned_full_seat": _cents.from_units(a, u),
                "withheld": _cents.from_units(w, u),
                "territory": _cents.from_units(t, u),
                "ties": a + w == t,
                "n_people": int(self.assigned["person_id"].nunique()),
                "n_positions": int(self.assigned["position_id"].nunique())}

    def __repr__(self):  # pragma: no cover
        t = self.totals()
        return (f"PersonTargets({t['n_people']} people, "
                f"{t['n_positions']} positions, full-seat "
                f"{t['assigned_full_seat']:,.2f} + withheld "
                f"{t['withheld']:,.2f} == territory {t['territory']:,.2f}: "
                f"{t['ties']})")


# Columns earlier layers attach to describe HOW an amount was produced
# (bfr.phase, bfr.apply_uplift). They are provenance, not dimensions of a
# territory cell, so the person layer sets them aside — a phased frame can
# be passed to assign_targets / manager_targets as it is.
_PROVENANCE_COLS = ("curve_id", "curve_version", "curve_scope",
                    "curve_norm_deviation", "uplift_rate", "uplift_source")


def _drop_provenance(leaf_targets: pd.DataFrame,
                     value_col: str) -> pd.DataFrame:
    drop = [c for c in _PROVENANCE_COLS
            if c in leaf_targets.columns and c != value_col]
    return leaf_targets.drop(columns=drop) if drop else leaf_targets


def assign_targets(
    leaf_targets: pd.DataFrame,
    assignments: Assignments,
    sub_period_col: Optional[str] = "month",
    roles: Optional[Sequence[RoleAdapter]] = None,
    *,
    territory_col: str = "territory_id",
    value_col: str = "amount",
    unit: float = 0.01,
    calendar: Optional[pd.DataFrame] = None,
    reference: Optional[Union["PersonTargets", pd.DataFrame]] = None,
    tie_break: str = "by_key",
) -> PersonTargets:
    """
    Turn territory targets into person FULL-SEAT targets.

    Parameters
    ----------
    leaf_targets : DataFrame
        Territory grain: ``territory_col``, any cell dimensions (product,
        motion, period ...), the sub-period label (``sub_period_col``,
        monthly "YYYY-MM" labels or see ``calendar``) and ``value_col``.
        ``bfr.phase(...)`` output of leaves is the usual input.
    assignments : Assignments
    roles : list[RoleAdapter], optional
        Adapters used for this call, on top of the registered ones (IC
        and pod are exclusive; overlay is multi-credit). Rows whose role
        is "manager" are ignored here — see :func:`manager_targets`.
    reference : PersonTargets | DataFrame, optional
        Previously PUBLISHED person targets. Wherever a published cent
        is still a valid split it is kept, so a roster change moves only
        the people it touches (BFR-15 / BFR-34).

    Full-seat semantics: a person's full-seat amount for a sub-period is
    the territory amount x their split x the share of the sub-period's
    days they hold the seat — no tenure adjustment. Days nobody holds
    are withheld as "vacant".
    """
    lt = leaf_targets
    for c in (territory_col, value_col):
        if c not in lt.columns:
            raise ValueError(f"leaf_targets is missing column '{c}'.")
    if sub_period_col is not None and sub_period_col not in lt.columns:
        raise ValueError(f"leaf_targets is missing '{sub_period_col}' "
                         f"(pass sub_period_col=None for one period).")
    reg = dict(ROLE_ADAPTERS)
    for r in roles or []:
        reg[r.name] = r
    lt = _drop_provenance(lt, value_col)
    dims = [c for c in lt.columns if c not in (territory_col, value_col)]
    if lt.duplicated([territory_col] + dims).any():
        raise ValueError("leaf_targets has duplicate (territory, cell, "
                         "sub-period) rows.")
    af = assignments.frame
    unknown = sorted(set(af["role_type"]) - set(reg))
    if unknown:
        raise BFRError(f"Unknown role type(s) {unknown}: register a "
                       f"RoleAdapter (bfr.register_role) or pass roles=.")
    labels = list(pd.unique(lt[sub_period_col])) if sub_period_col else [None]
    bounds = sub_period_bounds(labels, assignments.period, calendar,
                               sub_period_col)
    credit = {n: a.credit for n, a in reg.items()}
    ex_rows = af[af["role_type"].map(credit) == "exclusive"]
    multi_rows = af[(af["role_type"].map(credit) == "multi")
                    & (af["role_type"] != "manager")]
    by_terr = {t: g for t, g in ex_rows.groupby("territory_id", sort=False)}
    lt_units = _cents.units_array(lt[value_col].to_numpy(), unit)
    # ---- reference cents -------------------------------------------------
    ref_lut: Dict[tuple, int] = {}
    ref_w: Dict[tuple, int] = {}
    if reference is not None:
        ra = reference.assigned if isinstance(reference, PersonTargets) \
            else reference
        kc = ["person_id", "position_id", territory_col] + dims
        if all(c in ra.columns for c in kc + ["full_seat"]):
            for rec in ra[kc + ["full_seat"]].itertuples(index=False):
                ref_lut[tuple(rec[:-1])] = _cents.to_units(rec[-1], unit)
        if isinstance(reference, PersonTargets) and len(reference.withheld):
            wc = [territory_col] + dims + ["reason"]
            for rec in reference.withheld[wc + ["amount"]].itertuples(
                    index=False):
                ref_w[tuple(rec[:-1])] = _cents.to_units(rec[-1], unit)

    share_cache: Dict[tuple, Tuple[list, list]] = {}

    def shares(terr, lab):
        """([(row_index, fraction, seat_days, first, last)],
            [(reason, position, fraction)]) for one territory/sub-period."""
        ck = (terr, lab)
        if ck in share_cache:
            return share_cache[ck]
        s0, s1 = bounds[lab]
        D = int((s1 - s0).days) + 1
        g = by_terr.get(terr)
        if g is None or not len(g):
            share_cache[ck] = ([], [("unmapped", None, 1.0)])
            return share_cache[ck]
        cuts = {s0, s1 + pd.Timedelta(days=1)}
        val = g[g["valid"]]
        inv = g[~g["valid"]]
        for a, b in zip(val["start"], val["end"]):
            if a > s0 and a <= s1:
                cuts.add(a)
            nb = b + pd.Timedelta(days=1)
            if nb > s0 and nb <= s1:
                cuts.add(nb)
        for a, b in zip(inv["start"], inv["end"]):
            if a == a and a > s0 and a <= s1:
                cuts.add(a)
            if b == b:
                nb = b + pd.Timedelta(days=1)
                if nb > s0 and nb <= s1:
                    cuts.add(nb)
        cuts = sorted(cuts)
        got: Dict[Any, List[Any]] = {}
        held: Dict[Tuple[str, Any], float] = {}
        for lo, nxt in zip(cuts[:-1], cuts[1:]):
            hi = nxt - pd.Timedelta(days=1)
            d = int((hi - lo).days) + 1
            fr = d / D
            bad = None
            for ix in inv.index:
                a, b = inv.at[ix, "start"], inv.at[ix, "end"]
                if a != a or b != b or a > b or (a <= hi and b >= lo):
                    bad = inv.at[ix, "invalid_reason"]
                    break
            if bad is not None:
                held[(bad, None)] = held.get((bad, None), 0.0) + fr
                continue
            act = [ix for ix in val.index
                   if val.at[ix, "start"] <= hi and val.at[ix, "end"] >= lo]
            if not act:
                held[("vacant", None)] = held.get(("vacant", None), 0.0) + fr
                continue
            tot = float(sum(val.at[ix, "split_pct"] for ix in act))
            if abs(tot - 100.0) > 1e-6:
                held[("split_not_100", None)] = held.get(
                    ("split_not_100", None), 0.0) + fr
                continue
            for ix in act:
                w = fr * float(val.at[ix, "split_pct"]) / 100.0
                if val.at[ix, "is_vacant"] and \
                        not val.at[ix, "is_placeholder"]:
                    k = ("vacant", val.at[ix, "position_id"])
                    held[k] = held.get(k, 0.0) + w
                else:
                    e = got.setdefault(ix, [0.0, 0, lo, hi])
                    e[0] += w
                    e[1] += d
                    e[3] = hi
        share_cache[ck] = (
            [(ix, e[0], e[1], e[2], e[3]) for ix, e in got.items()],
            [(r, p, w) for (r, p), w in held.items()])
        return share_cache[ck]

    a_rows: List[Dict[str, Any]] = []
    w_rows: List[Dict[str, Any]] = []
    recs = lt.to_dict("records")
    for rec, tu in zip(recs, lt_units):
        terr = rec[territory_col]
        lab = rec[sub_period_col] if sub_period_col else None
        got, held = shares(terr, lab)
        s0, s1 = bounds[lab]
        D = int((s1 - s0).days) + 1
        cell = {c: rec[c] for c in dims}
        keys, raw, refs = [], [], []
        for ix, w, _, _, _ in got:
            pid, pos = af.at[ix, "person_id"], af.at[ix, "position_id"]
            keys.append(("a", ix))
            raw.append(w * tu)
            refs.append(ref_lut.get(
                (pid, pos, terr) + tuple(cell[c] for c in dims)))
        hagg: Dict[str, float] = {}
        for r, _, w in held:
            hagg[r] = hagg.get(r, 0.0) + w
        for r, w in hagg.items():
            keys.append(("w", r))
            raw.append(w * tu)
            refs.append(ref_w.get(
                (terr,) + tuple(cell[c] for c in dims) + (r,)))
        if not keys:
            continue
        al = _cents.allocate_units(
            raw, int(tu), keys=[str(k) for k in keys], tie_break=tie_break,
            reference=refs if (ref_lut or ref_w) else None)
        gmap = {ix: (w, sd, lo, hi) for ix, w, sd, lo, hi in got}
        for (kind, k), amt in zip(keys, al):
            if kind == "a":
                w, sd, lo, hi = gmap[k]
                a_rows.append({
                    "person_id": af.at[k, "person_id"],
                    "position_id": af.at[k, "position_id"],
                    territory_col: terr,
                    "role_type": af.at[k, "role_type"],
                    "credit_mode": "exclusive", **cell,
                    "split_pct": float(af.at[k, "split_pct"]),
                    "seat_start": lo, "seat_end": hi, "seat_days": int(sd),
                    "sub_period_days": D, "time_fraction": sd / D,
                    "is_placeholder": bool(af.at[k, "is_placeholder"]),
                    "territory_amount": _cents.from_units(int(tu), unit),
                    "full_seat": _cents.from_units(int(amt), unit)})
            elif amt != 0 or hagg[k] > 0:
                w_rows.append({territory_col: terr, **cell, "reason": k,
                               "fraction": hagg[k],
                               "amount": _cents.from_units(int(amt), unit)})
    # ---- multi-credit roles: tie to covered cells, never to territories --
    if len(multi_rows):
        cells_by_t = {t: g for t, g in lt.groupby(territory_col, sort=False)}
        for ix in multi_rows.index:
            row = multi_rows.loc[ix]
            if not row["valid"] or row["is_vacant"]:
                continue
            cells = cells_by_t.get(row["territory_id"])
            if cells is None:
                continue
            ad = reg[row["role_type"]]
            cov = ad.cover(cells, row)
            sp = float(row[ad.split]) if ad.split and ad.split in row.index \
                else float(row["split_pct"])
            for rec in cov.to_dict("records"):
                lab = rec[sub_period_col] if sub_period_col else None
                s0, s1 = bounds[lab]
                D = int((s1 - s0).days) + 1
                sd = _days(row["start"], row["end"], s0, s1)
                if sd <= 0:
                    continue
                tu = _cents.to_units(rec[value_col], unit)
                amt = _cents.to_units(tu * (sp / 100.0) * (sd / D), 1.0)
                a_rows.append({
                    "person_id": row["person_id"],
                    "position_id": row["position_id"],
                    territory_col: row["territory_id"],
                    "role_type": row["role_type"], "credit_mode": "multi",
                    **{c: rec[c] for c in dims}, "split_pct": sp,
                    "seat_start": max(row["start"], s0),
                    "seat_end": min(row["end"], s1), "seat_days": sd,
                    "sub_period_days": D, "time_fraction": sd / D,
                    "is_placeholder": False,
                    "territory_amount": _cents.from_units(tu, unit),
                    "full_seat": _cents.from_units(amt, unit)})
    acols = ["person_id", "position_id", territory_col, "role_type",
             "credit_mode"] + dims + [
        "split_pct", "seat_start", "seat_end", "seat_days",
        "sub_period_days", "time_fraction", "is_placeholder",
        "territory_amount", "full_seat"]
    assigned = pd.DataFrame(a_rows, columns=acols)
    withheld = pd.DataFrame(w_rows, columns=[territory_col] + dims
                            + ["reason", "fraction", "amount"])
    sk = [c for c in ["person_id", "position_id", territory_col] + dims
          if c in assigned.columns]
    assigned = assigned.sort_values(
        sk, kind="stable", key=lambda s: s.astype(str)).reset_index(drop=True)
    withheld = withheld.sort_values(
        [territory_col] + dims + ["reason"], kind="stable",
        key=lambda s: s.astype(str)).reset_index(drop=True)
    unmatched = sorted(set(map(str, af["territory_id"]))
                       - set(map(str, lt[territory_col])))
    meta = {
        "unit": unit, "value_col": value_col, "territory_col": territory_col,
        "sub_period_col": sub_period_col, "dims": dims,
        "period": assignments.period, "as_of": assignments.as_of,
        "territory_units": int(lt_units.sum()),
        "source_checksum": frame_checksum(lt),
        "assignments_snapshot": assignments.snapshot_id(),
        "bounds": bounds, "tie_break": tie_break,
        "unmatched_assignment_territories": unmatched,
        "roles": {n: a.credit for n, a in reg.items()},
        "notes": list(assignments.notes), "calendar": calendar,
        "policy_id": None}
    return PersonTargets(assigned, withheld, assignments, lt.copy(), meta)


# ----------------------------------------------------------------------
# Managers (BFR-33)
# ----------------------------------------------------------------------
def manager_targets(
    leaf_targets: pd.DataFrame,
    leads: pd.DataFrame,
    basis: str = "full_seat",
    dedupe_nested: bool = True,
    *,
    node_cols: Optional[List[str]] = None,
    sub_period_col: Optional[str] = "month",
    value_col: str = "amount",
    period: Optional[Tuple[Any, Any]] = None,
    calendar: Optional[pd.DataFrame] = None,
    people: Optional[PersonTargets] = None,
    territory_col: str = "territory_id",
    unit: float = 0.01,
) -> pd.DataFrame:
    """
    Manager targets: the rollup of the hierarchy nodes each manager
    leads, time-sliced by their lead dates.

    Parameters
    ----------
    leaf_targets : DataFrame
        Territory grain with the ANCESTOR columns in ``node_cols``
        (``bfr.to_leaves(q)`` adds them) — a node is any value found in
        those columns (or in ``territory_col``).
    leads : DataFrame[person_id, node_id, start, end]
    basis : "full_seat" | "personal"
        "full_seat" — rollup of territory targets (what leaders of
        manager nodes roll up, too). "personal" — rollup of the people's
        PERSONAL targets under the node; needs ``people`` with policies
        applied. The output is labelled in ``basis``.
    dedupe_nested : bool
        A manager leading a node AND a node nested inside it is credited
        with the outer node's money once.

    Returns one row per manager x cell x sub-period with ``target``,
    ``basis``, ``nodes_led``, ``role_type="manager"`` and a ``full_seat``
    alias so ``apply_policies`` can add a manager's own proration / ramp.
    ``attrs['by_node']`` holds the per-node detail and
    ``attrs['withheld']`` the days nobody led a node — together they
    prove sum(managers of a node) + withheld == the node's rollup, per
    sub-period, to the unit.
    """
    if basis not in ("full_seat", "personal"):
        raise ValueError("basis must be 'full_seat' or 'personal'.")
    need = {"person_id", "node_id", "start", "end"}
    if not need <= set(leads.columns):
        raise ValueError(f"leads needs columns {sorted(need)}.")
    lt = leaf_targets
    if basis == "personal":
        if people is None or "personal" not in people.assigned.columns:
            raise ValueError("basis='personal' needs people= with policies "
                             "applied (bfr.apply_policies).")
        ex = people.exclusive()
        tcol = people.meta["territory_col"]
        gcols = [tcol] + people.dims
        per = ex.groupby(gcols, sort=False, dropna=False)["personal"] \
            .sum().reset_index()
        anc = [c for c in (node_cols or []) if c in lt.columns]
        lt = lt[[c for c in lt.columns if c != value_col]].merge(
            per, on=gcols, how="left")
        lt[value_col] = lt["personal"].fillna(0.0).round(
            _cents.decimals(unit))
        lt = lt.drop(columns=["personal"])
        territory_col = tcol
    if node_cols is None:
        node_cols = [c for c in lt.columns
                     if c not in (value_col, sub_period_col)
                     and not pd.api.types.is_numeric_dtype(lt[c])]
    node_cols = [c for c in node_cols if c in lt.columns]
    if territory_col in lt.columns and territory_col not in node_cols:
        node_cols = node_cols + [territory_col]
    lt = _drop_provenance(lt, value_col)
    node_cols = [c for c in node_cols if c in lt.columns]
    dims = [c for c in lt.columns if c != value_col]
    ld = leads.copy()
    ld["start"] = pd.to_datetime(ld["start"]).dt.normalize()
    ld["end"] = pd.to_datetime(ld["end"]).dt.normalize()
    if period is None:
        period = (ld["start"].min(), ld["end"].max())
    labels = list(pd.unique(lt[sub_period_col])) if sub_period_col else [None]
    bounds = sub_period_bounds(labels, period, calendar, sub_period_col)
    lt = lt.reset_index(drop=True)
    units = _cents.units_array(lt[value_col].to_numpy(), unit)
    members: Dict[Any, np.ndarray] = {}
    level_of: Dict[Any, str] = {}
    for c in node_cols:
        for v, idx in lt.groupby(c, sort=False).indices.items():
            if v not in members:
                members[v] = np.asarray(idx)
                level_of[v] = c
    missing = sorted(set(map(str, ld["node_id"])) - set(map(str, members)))
    if missing:
        raise BFRError(f"leads reference node(s) not found in leaf_targets "
                       f"({node_cols}): {missing[:10]}")
    labs = lt[sub_period_col].to_numpy() if sub_period_col else \
        np.array([None] * len(lt), dtype=object)
    by_node: List[Dict[str, Any]] = []
    held: List[Dict[str, Any]] = []
    credit: Dict[Tuple[Any, int], List[Tuple[Any, int, int, set]]] = {}
    for node, g in ld.groupby("node_id", sort=False):
        rows = members[node]
        for r in rows:
            s0, s1 = bounds[labs[r]]
            D = int((s1 - s0).days) + 1
            raw, keys, dayset = [], [], []
            covered = 0
            for _, lr in g.iterrows():
                d = _days(lr["start"], lr["end"], s0, s1)
                if d <= 0:
                    continue
                raw.append(units[r] * d / D)
                keys.append(lr["person_id"])
                lo = max(lr["start"], s0)
                dayset.append(set(range((lo - s0).days,
                                        (lo - s0).days + d)))
                covered += d
            if covered > D:
                raise BFRError(
                    f"Node '{node}' has overlapping leaders in "
                    f"{labs[r]!r}: {keys}.")
            raw.append(units[r] * (D - covered) / D)
            keys.append(None)
            al = _cents.allocate_units(raw, int(units[r]),
                                       keys=[str(k) for k in keys])
            for k, a, ds in zip(keys[:-1], al[:-1], dayset):
                credit.setdefault((k, int(r)), []).append(
                    (node, int(a), len(ds), ds))
                by_node.append({"node_id": node, "level": level_of[node],
                                "person_id": k, "row": int(r),
                                "amount_units": int(a)})
            if al[-1] != 0 or covered < D:
                held.append({"node_id": node, "level": level_of[node],
                             "row": int(r), "reason": "vacant_lead",
                             "amount_units": int(al[-1])})
    out_rows = []
    for (person, r), items in credit.items():
        if dedupe_nested and len(items) > 1:
            items = sorted(items, key=lambda t: (-t[2], -len(members[t[0]])))
            kept, used = [], set()
            for it in items:
                if it[3] & used:
                    continue                      # the same money, nested
                kept.append(it)
                used |= it[3]
            items = kept
        amt = sum(it[1] for it in items)
        days = sum(it[2] for it in items)
        s0, s1 = bounds[labs[r]]
        D = int((s1 - s0).days) + 1
        rec = {c: lt.at[r, c] for c in dims}
        out_rows.append({"person_id": person, "role_type": "manager",
                         "credit_mode": "multi", "basis": basis, **rec,
                         "nodes_led": "+".join(sorted(str(it[0])
                                                      for it in items)),
                         "seat_days": min(days, D), "sub_period_days": D,
                         "time_fraction": min(days, D) / D,
                         "target": _cents.from_units(amt, unit)})
    cols = ["person_id", "role_type", "credit_mode", "basis"] + dims + [
        "nodes_led", "seat_days", "sub_period_days", "time_fraction",
        "target"]
    out = pd.DataFrame(out_rows, columns=cols)
    out["full_seat"] = out["target"]
    out = out.sort_values(["person_id"] + dims, kind="stable",
                          key=lambda s: s.astype(str)).reset_index(drop=True)
    bn = pd.DataFrame(by_node, columns=["node_id", "level", "person_id",
                                        "row", "amount_units"])
    hd = pd.DataFrame(held, columns=["node_id", "level", "row", "reason",
                                     "amount_units"])
    for fr in (bn, hd):
        if len(fr):
            fr[sub_period_col or "sub_period"] = labs[fr["row"].to_numpy()]
            fr["amount"] = _cents.from_units(fr["amount_units"].to_numpy(),
                                             unit)
    roll = {n: int(units[members[n]].sum()) for n in ld["node_id"].unique()}
    out.attrs["by_node"] = _cents.Records(bn.to_dict("records"))
    out.attrs["withheld"] = _cents.Records(hd.to_dict("records"))
    out.attrs["node_rollup"] = {str(n): _cents.from_units(v, unit)
                                for n, v in roll.items()}
    out.attrs["basis"] = basis
    out.attrs["unit"] = unit
    return out


# ----------------------------------------------------------------------
# Roster changes (BFR-34)
# ----------------------------------------------------------------------
_EVENT_TYPES = ("vacate", "terminate", "fill", "hire", "move", "cover")


def apply_roster_changes(
    people: PersonTargets,
    events: pd.DataFrame,
    coverage_policy: str = "withhold",
    reference: Optional[PersonTargets] = None,
) -> Tuple[PersonTargets, pd.DataFrame]:
    """
    Apply mid-period roster events and re-derive person targets, changing
    only the people the events touch.

    events : DataFrame[event_type, person_id, position_id,
             effective_date, ...]
        "vacate" / "terminate" — the person leaves the position on
            ``effective_date``; the seat is vacant from then on.
        "fill" / "hire" — the person fills the position from
            ``effective_date`` (a NEW seat also needs ``territory_id``
            and optionally ``split_pct`` / ``role_type``).
        "move" — ``from_position_id`` -> ``position_id``.
        "cover" — temporary coverage of a vacant seat until
            ``end_date``.
        Optional ``event_id`` labels the diff.
    coverage_policy
        "withhold" — a vacant seat's target is withheld (reason
            "vacant"); a "cover" event carries no target.
        "placeholder" — it is carried by a placeholder position row
            (``person_id = "TBH:<position>"``, ``is_placeholder=True``)
            until the seat is filled.
        "cover_with_target" — as "withhold", but a covering person
            receives the seat's target for the coverage window.
    reference : PersonTargets
        The PUBLISHED targets (default: ``people``). Published cents are
        reused wherever still valid, so unaffected people keep their
        numbers exactly.

    Returns ``(people2, diff)`` — ``diff`` lists every changed person x
    cell x sub-period (and every changed withheld amount) with the
    triggering event(s).
    """
    if coverage_policy not in ("withhold", "placeholder",
                               "cover_with_target"):
        raise ValueError("coverage_policy must be 'withhold', "
                         "'placeholder' or 'cover_with_target'.")
    need = {"event_type", "person_id", "position_id", "effective_date"}
    if not need <= set(events.columns):
        raise ValueError(f"events needs columns {sorted(need)}.")
    bad = sorted(set(events["event_type"]) - set(_EVENT_TYPES))
    if bad:
        raise BFRError(f"Unknown roster event type(s) {bad}; expected one "
                       f"of {_EVENT_TYPES}.")
    A = people.assignments
    p0, p1 = A.period
    f = A.frame.copy()
    day = pd.Timedelta(days=1)
    ev = events.copy()
    ev["effective_date"] = pd.to_datetime(ev["effective_date"]).dt.normalize()
    if "event_id" not in ev.columns:
        ev["event_id"] = [f"event[{i}]" for i in range(len(ev))]
    ev = ev.sort_values("effective_date", kind="stable")
    touched_pos: Dict[Any, List[str]] = {}
    touched_person: Dict[Any, List[str]] = {}
    notes: List[Dict[str, Any]] = []

    def vacant_row(tmpl, start, end):
        r = dict(tmpl)
        if coverage_policy == "placeholder":
            r.update(person_id=f"TBH:{tmpl['position_id']}",
                     is_vacant=False, is_placeholder=True)
        else:
            r.update(person_id=None, is_vacant=True, is_placeholder=False)
        r.update(start=start, end=end, valid=True, invalid_reason=None)
        return r

    def vacate(person, pos, d, eid):
        nonlocal f
        m = (f["person_id"] == person) & f["valid"] & (f["end"] >= d)
        if pos is not None and pos == pos:
            m &= f["position_id"] == pos
        if not bool(m.any()):
            raise BFRError(f"{eid}: person {person!r} holds no seat"
                           f"{'' if pos is None else f' {pos!r}'} on or "
                           f"after {d.date()}.")
        add = []
        for ix in f.index[m]:
            row = f.loc[ix].to_dict()
            touched_pos.setdefault(row["position_id"], []).append(eid)
            if row["start"] >= d:
                add.append(vacant_row(row, row["start"], row["end"]))
                f = f.drop(index=ix)
            else:
                add.append(vacant_row(row, d, row["end"]))
                f.at[ix, "end"] = d - day
        f = pd.concat([f, pd.DataFrame(add)], ignore_index=True)

    def fill(person, pos, d, eid, erow, until=None):
        nonlocal f
        m = (f["position_id"] == pos) & f["valid"] & (f["end"] >= d) & \
            (f["is_vacant"] | f["is_placeholder"])
        if until is not None:
            m &= f["start"] <= until
        touched_pos.setdefault(pos, []).append(eid)
        if not bool(m.any()):
            if until is not None:
                raise BFRError(f"{eid}: position {pos!r} is not vacant in "
                               f"the coverage window.")
            terr = erow.get("territory_id")
            if terr is None or terr != terr:
                raise BFRError(
                    f"{eid}: position {pos!r} has no vacant seat from "
                    f"{d.date()} — a new seat needs territory_id.")
            sp = erow.get("split_pct")
            rt = erow.get("role_type")
            new = {c: None for c in f.columns}
            new.update(territory_id=terr, position_id=pos, person_id=person,
                       start=max(d, p0), end=p1,
                       split_pct=100.0 if (sp is None or sp != sp)
                       else float(sp),
                       role_type="IC" if (rt is None or rt != rt) else rt,
                       is_vacant=False, is_placeholder=False, valid=True,
                       invalid_reason=None)
            f = pd.concat([f, pd.DataFrame([new])], ignore_index=True)
            return
        add = []
        for ix in f.index[m]:
            row = f.loc[ix].to_dict()
            lo = max(row["start"], d)
            hi = row["end"] if until is None else min(row["end"], until)
            if row["start"] < lo:
                add.append({**row, "end": lo - day})
            if hi < row["end"]:
                add.append({**row, "start": hi + day})
            add.append({**row, "person_id": person, "is_vacant": False,
                        "is_placeholder": False, "start": lo, "end": hi})
            f = f.drop(index=ix)
        f = pd.concat([f, pd.DataFrame(add)], ignore_index=True)

    for erow in ev.to_dict("records"):
        et, eid = erow["event_type"], erow["event_id"]
        person, pos, d = erow["person_id"], erow["position_id"], \
            erow["effective_date"]
        touched_person.setdefault(person, []).append(eid)
        if d > p1:
            notes.append({"event_id": eid, "note": "after the period"})
            continue
        d = max(d, p0)
        if et in ("vacate", "terminate"):
            vacate(person, pos, d, eid)
        elif et in ("fill", "hire"):
            fill(person, pos, d, eid, erow)
        elif et == "move":
            src = erow.get("from_position_id")
            vacate(person, None if (src is None or src != src) else src,
                   d, eid)
            fill(person, pos, d, eid, erow)
        elif et == "cover":
            end = erow.get("end_date")
            end = p1 if (end is None or end != end) else \
                pd.Timestamp(end).normalize()
            if coverage_policy == "cover_with_target":
                fill(person, pos, d, eid, erow, until=min(end, p1))
            else:
                touched_pos.setdefault(pos, []).append(eid)
                notes.append({"event_id": eid, "person_id": person,
                              "position_id": pos,
                              "note": "coverage without a target"})
    f = f[_CANON + [c for c in f.columns if c not in _CANON]]
    src_cols = [c for c in f.columns if c not in ("valid", "invalid_reason",
                                                  "is_vacant")]
    A2 = Assignments.from_frame(f[src_cols], period=(p0, p1),
                                as_of=A.as_of, on_invalid="withhold")
    m = people.meta
    new = assign_targets(
        people.leaf_targets, A2, sub_period_col=m["sub_period_col"],
        territory_col=m["territory_col"], value_col=m["value_col"],
        unit=m["unit"], calendar=m.get("calendar"),
        reference=reference if reference is not None else people,
        tie_break=m.get("tie_break", "by_key"))
    tcol = m["territory_col"]
    kc = ["person_id", "position_id", tcol] + people.dims
    old_a = (reference if reference is not None else people).assigned
    mg = old_a[kc + ["full_seat"]].merge(
        new.assigned[kc + ["full_seat"]], on=kc, how="outer",
        suffixes=("_before", "_after"))
    mg = mg.fillna({"full_seat_before": 0.0, "full_seat_after": 0.0})
    mg = mg[(mg["full_seat_before"] - mg["full_seat_after"]).abs() > 1e-9]
    mg["kind"] = "person"
    wc = [tcol] + people.dims + ["reason"]
    old_w = (reference if reference is not None else people).withheld
    wg = old_w[wc + ["amount"]].merge(new.withheld[wc + ["amount"]], on=wc,
                                      how="outer",
                                      suffixes=("_before", "_after"))
    wg = wg.fillna({"amount_before": 0.0, "amount_after": 0.0})
    wg = wg[(wg["amount_before"] - wg["amount_after"]).abs() > 1e-9]
    wg = wg.rename(columns={"amount_before": "full_seat_before",
                            "amount_after": "full_seat_after"})
    wg["kind"] = "withheld"
    diff = pd.concat([mg, wg], ignore_index=True)
    nd = _cents.decimals(m["unit"])
    diff["delta"] = (diff["full_seat_after"]
                     - diff["full_seat_before"]).round(nd)
    pos_by_terr: Dict[Any, set] = {}
    for t, p in zip(A2.frame["territory_id"], A2.frame["position_id"]):
        pos_by_terr.setdefault(t, set()).add(p)
    for t, p in zip(A.frame["territory_id"], A.frame["position_id"]):
        pos_by_terr.setdefault(t, set()).add(p)
    trig = []
    for r in diff.to_dict("records"):
        ids: List[str] = []
        if r.get("position_id") in touched_pos:
            ids += touched_pos[r["position_id"]]
        if r.get("person_id") in touched_person:
            ids += touched_person[r["person_id"]]
        if not ids:
            for p in pos_by_terr.get(r.get(tcol), ()):
                ids += touched_pos.get(p, [])
        trig.append("+".join(dict.fromkeys(ids)) or None)
    diff["event_id"] = trig
    diff.attrs["notes"] = _cents.Records(notes)
    new.meta["notes"] = list(new.meta.get("notes", [])) + [
        f"roster events applied: {list(ev['event_id'])}"]
    return new, diff


# ----------------------------------------------------------------------
# Bridge (BFR-35)
# ----------------------------------------------------------------------
def person_bridge(people: PersonTargets, policies: Any = None,
                  by: Optional[List[str]] = None,
                  events: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    The explainable bridge behind every person target::

        territory cells assigned  -> full-seat  -> - proration
            -> - ramp  -> +/- uplift  -> personal target

    One row per ``by`` group (default person, plus "period" when the
    frame has it), every step in whole units: ``territory_amount``
    (the full amount of the cells the person touches), ``share_adj``
    (split and time-in-seat), ``full_seat``, ``proration_adj``,
    ``ramp_adj``, ``uplift_adj`` and ``personal``; ``ties`` proves
    full_seat + proration_adj + ramp_adj + uplift_adj == personal.
    ``n_cells`` / ``n_territories`` give the granular footprint.
    """
    a = people.assigned
    if "personal" not in a.columns:
        if policies is None:
            a = a.assign(prorated=a["full_seat"], personal=a["full_seat"],
                         proration_factor=1.0, ramp_factor=1.0)
        else:
            from b2b_revenue_forecasting.policies import apply_policies
            a = apply_policies(people, policies, events=events).assigned
    if by is None:
        by = ["person_id"] + (["period"] if "period" in a.columns else [])
    miss = [c for c in by if c not in a.columns]
    if miss:
        raise ValueError(f"person_bridge: by columns {miss} are not in the "
                         f"person frame ({list(a.columns)}).")
    u = people.meta["unit"]
    tcol = people.meta["territory_col"]
    w = a.copy()
    for c in ("territory_amount", "full_seat", "prorated", "personal"):
        w["_" + c] = _cents.units_array(w[c].to_numpy(), u)
    up = ("personal_uplifted" in w.columns)
    if up:
        w["_up"] = _cents.units_array(w["personal_uplifted"].to_numpy(), u)
    g = w.groupby(by, sort=False, dropna=False)
    out = g.agg(n_cells=("full_seat", "size"),
                n_territories=(tcol, "nunique"),
                _t=("_territory_amount", "sum"), _f=("_full_seat", "sum"),
                _p=("_prorated", "sum"), _r=("_personal", "sum")) \
        .reset_index()
    if up:
        out["_u"] = g["_up"].sum().to_numpy()
    else:
        out["_u"] = out["_r"]
    out["territory_amount"] = _cents.from_units(out["_t"].to_numpy(), u)
    out["share_adj"] = _cents.from_units((out["_f"] - out["_t"]).to_numpy(), u)
    out["full_seat"] = _cents.from_units(out["_f"].to_numpy(), u)
    out["proration_adj"] = _cents.from_units(
        (out["_p"] - out["_f"]).to_numpy(), u)
    out["ramp_adj"] = _cents.from_units((out["_r"] - out["_p"]).to_numpy(), u)
    out["uplift_adj"] = _cents.from_units((out["_u"] - out["_r"]).to_numpy(), u)
    out["personal"] = _cents.from_units(out["_u"].to_numpy(), u)
    out["ties"] = (out["_f"] + (out["_p"] - out["_f"]) + (out["_r"] - out["_p"])
                   + (out["_u"] - out["_r"]) == out["_u"]) & \
        (out["_t"] + (out["_f"] - out["_t"]) == out["_f"])
    return out.drop(columns=["_t", "_f", "_p", "_r", "_u"])
