"""
Full-seat vs personal targets (BFR-31): proration and ramp as DATA.

    personal = full_seat x proration_factor x ramp_factor

settled in whole units per person x period, with the factors, the policy
id and the triggering event recorded on every row. A missing policy
blocks — it never defaults to 100%.
"""
import dataclasses
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting.errors import PolicyError


@dataclasses.dataclass
class StartCutoff:
    """Start-date cutoff rule: a start on or before ``day`` counts from
    ``before`` ("same_month" | "next_month"), a later one from ``after``."""
    day: int = 15
    before: str = "same_month"
    after: str = "next_month"

    def __post_init__(self):
        for v in (self.before, self.after):
            if v not in ("same_month", "next_month"):
                raise ValueError("StartCutoff.before / .after must be "
                                 "'same_month' or 'next_month'.")
        if not 1 <= int(self.day) <= 31:
            raise ValueError("StartCutoff.day must be 1..31.")

    def first_counted_month(self, start: pd.Timestamp) -> pd.Period:
        rule = self.before if start.day <= self.day else self.after
        m = pd.Period(start, freq="M")
        return m if rule == "same_month" else m + 1


@dataclasses.dataclass
class Proration:
    """How partial time in seat reduces the personal target.

    "none"   — no adjustment (the full-seat amount is already time-sliced).
    "days"   — active days / seat days (start events and leave windows).
    "months" — whole sub-periods per the cutoff rule: the start month
               counts in full or not at all; later months count in full.
    """
    basis: str = "none"

    def __post_init__(self):
        if self.basis not in ("months", "days", "none"):
            raise ValueError("Proration.basis must be 'months', 'days' or "
                             "'none'.")


@dataclasses.dataclass
class TargetPolicy:
    """
    cutoff : StartCutoff, optional
    proration : Proration
    ramp : {(role_type, event_type): [factor for month 0, 1, 2, ...]}
        Month 0 is the first COUNTED month (per ``cutoff``). After the
        schedule ends the factor is 1. A ramp that started before the
        planning period continues at the right month index.
    order : the order of operations, recorded on the output. Proration
        and ramp are both multiplicative; ("phase", "prorate", "ramp")
        and ("phase", "ramp", "prorate") are accepted.
    on_missing : "error" (default) — a start event whose (role, event
        type) has no ramp schedule raises PolicyError, as does an
        unknown event type. "no_ramp" treats it as factor 1 and records
        ``policy_missing=True``.
    leave_event_types : event types that remove time (with ``end_date``).
    """
    cutoff: Optional[StartCutoff] = None
    proration: Proration = dataclasses.field(default_factory=Proration)
    ramp: Dict[Tuple[str, str], List[float]] = dataclasses.field(
        default_factory=dict)
    order: Tuple[str, ...] = ("phase", "prorate", "ramp")
    on_missing: str = "error"
    policy_id: Optional[str] = None
    leave_event_types: Tuple[str, ...] = ("leave",)

    def __post_init__(self):
        if tuple(self.order) not in (("phase", "prorate", "ramp"),
                                     ("phase", "ramp", "prorate")):
            raise ValueError("TargetPolicy.order must be ('phase', "
                             "'prorate', 'ramp') or ('phase', 'ramp', "
                             "'prorate').")
        if self.on_missing not in ("error", "no_ramp"):
            raise ValueError("TargetPolicy.on_missing must be 'error' or "
                             "'no_ramp'.")
        for k, sched in self.ramp.items():
            if not (isinstance(k, tuple) and len(k) == 2):
                raise ValueError("ramp keys must be (role_type, "
                                 f"event_type) tuples, got {k!r}.")
            if any((f < 0) for f in sched) or not len(sched):
                raise ValueError(f"ramp schedule for {k} must be non-empty "
                                 f"and non-negative.")
        if self.policy_id is None:
            blob = json.dumps({
                "cutoff": dataclasses.asdict(self.cutoff)
                if self.cutoff else None,
                "proration": self.proration.basis,
                "ramp": {f"{a}|{b}": list(v)
                         for (a, b), v in sorted(self.ramp.items())},
                "order": list(self.order),
                "leave": list(self.leave_event_types)}, sort_keys=True)
            self.policy_id = "policy-" + hashlib.sha256(
                blob.encode()).hexdigest()[:12]

    @property
    def start_event_types(self) -> set:
        return {e for (_, e) in self.ramp}


def _month_index(first: pd.Period, s0: pd.Timestamp) -> int:
    cur = pd.Period(s0, freq="M")
    return (cur.year - first.year) * 12 + (cur.month - first.month)


def apply_policies(
    people: Any,
    policy: TargetPolicy,
    events: Optional[pd.DataFrame] = None,
    *,
    sub_period_col: Optional[str] = None,
    period_col: Optional[str] = "period",
    calendar: Optional[pd.DataFrame] = None,
    unit: Optional[float] = None,
    known_event_types: Sequence[str] = (),
) -> Any:
    """
    Add personal targets to full-seat targets.

    Parameters
    ----------
    people : PersonTargets | DataFrame
        ``assign_targets`` output, or a ``manager_targets`` frame (so a
        manager's own target can be prorated / ramped too; pass
        ``sub_period_col``).
    policy : TargetPolicy
    events : DataFrame[person_id, event_type, effective_date, ...]
        Optional ``end_date`` (leave windows), ``event_id``,
        ``role_type`` (restrict the event to one role).

    Adds, per row: ``proration_factor``, ``ramp_factor``, ``ramp_month``,
    ``policy_id``, ``event_id``, ``prorated`` and ``personal``.
    ``prorated`` and ``personal`` are settled by largest remainder so
    that, per person x period, they sum to round(sum(full_seat x
    factors)) — each row within one unit of its own exact product.
    """
    from b2b_revenue_forecasting.people import PersonTargets, \
        sub_period_bounds
    is_pt = isinstance(people, PersonTargets)
    a = (people.assigned if is_pt else people).copy()
    if is_pt:
        sub_period_col = people.meta["sub_period_col"]
        unit = unit or people.meta["unit"]
        bounds = people.meta["bounds"]
    else:
        unit = unit or 0.01
        labels = list(pd.unique(a[sub_period_col])) if sub_period_col \
            else [None]
        bounds = sub_period_bounds(labels, (pd.Timestamp.min,
                                            pd.Timestamp.max), calendar,
                                   sub_period_col)
    for c in ("person_id", "role_type", "full_seat"):
        if c not in a.columns:
            raise ValueError(f"apply_policies: column '{c}' is missing.")
    ev = None
    if events is not None and len(events):
        need = {"person_id", "event_type", "effective_date"}
        if not need <= set(events.columns):
            raise ValueError(f"events needs columns {sorted(need)}.")
        ev = events.copy()
        ev["effective_date"] = pd.to_datetime(
            ev["effective_date"]).dt.normalize()
        if "end_date" in ev.columns:
            ev["end_date"] = pd.to_datetime(ev["end_date"]).dt.normalize()
        else:
            ev["end_date"] = pd.NaT
        if "event_id" not in ev.columns:
            ev["event_id"] = [f"event[{i}]" for i in range(len(ev))]
        known = policy.start_event_types | set(policy.leave_event_types) \
            | set(known_event_types)
        unknown = sorted(set(ev["event_type"]) - known)
        if unknown and policy.on_missing == "error":
            raise PolicyError(
                f"Unknown event type(s) {unknown}: no ramp schedule and "
                f"not a leave type. Add them to TargetPolicy.ramp / "
                f"leave_event_types (a missing policy blocks; it never "
                f"defaults to 100%).")
    by_person: Dict[Any, pd.DataFrame] = {}
    if ev is not None:
        by_person = {p: g.sort_values("effective_date", kind="stable")
                     for p, g in ev.groupby("person_id", sort=False)}
    labs = a[sub_period_col].to_numpy() if sub_period_col else \
        np.array([None] * len(a), dtype=object)
    has_seat = {"seat_start", "seat_end"} <= set(a.columns)
    pf = np.ones(len(a))
    rf = np.ones(len(a))
    rmonth = np.full(len(a), np.nan)
    eid: List[Any] = [None] * len(a)
    miss = np.zeros(len(a), dtype=bool)
    basis = policy.proration.basis
    fu0 = _cents.units_array(a["full_seat"].to_numpy(), unit).astype(float)
    whole = None                 # the seat's whole-sub-period amount
    if {"territory_amount", "split_pct"} <= set(a.columns):
        whole = np.array([_cents.to_units(
            _cents.to_units(t, unit) * sp / 100.0, 1.0)
            for t, sp in zip(a["territory_amount"], a["split_pct"])],
            dtype=float)
    for i, (person, role) in enumerate(zip(a["person_id"], a["role_type"])):
        s0, s1 = bounds[labs[i]]
        D = int((s1 - s0).days) + 1
        if has_seat and a["seat_start"].iat[i] == a["seat_start"].iat[i]:
            q0 = pd.Timestamp(a["seat_start"].iat[i])
            q1 = pd.Timestamp(a["seat_end"].iat[i])
        else:
            q0, q1 = s0, s1
        seat_days = int(a["seat_days"].iat[i]) if "seat_days" in a.columns \
            else D
        seat_days = max(seat_days, 1)
        pe = by_person.get(person)
        start_ev = None
        leave_days = 0
        if pe is not None:
            for r in pe.to_dict("records"):
                rt = r.get("role_type")
                if rt is not None and rt == rt and rt != role:
                    continue
                et = r["event_type"]
                if et in policy.leave_event_types:
                    le = r["end_date"]
                    le = s1 if (le is None or le != le) else le
                    lo, hi = max(r["effective_date"], q0), min(le, q1)
                    if hi >= lo:
                        leave_days += int((hi - lo).days) + 1
                elif r["effective_date"] <= s1 and \
                        (et in policy.start_event_types
                         or policy.on_missing == "no_ramp"):
                    start_ev = r                    # latest start wins
        start_date = None
        if start_ev is not None:
            start_date = start_ev["effective_date"]
            eid[i] = start_ev["event_id"]
            key = (role, start_ev["event_type"])
            sched = policy.ramp.get(key)
            if sched is None:
                if policy.on_missing == "error":
                    raise PolicyError(
                        f"No ramp schedule for role '{role}' / event "
                        f"'{start_ev['event_type']}' (person {person!r}, "
                        f"event {start_ev['event_id']}). A missing policy "
                        f"blocks; add TargetPolicy.ramp[{key!r}].")
                miss[i] = True
            first = (policy.cutoff.first_counted_month(start_date)
                     if policy.cutoff else pd.Period(start_date, freq="M"))
            idx = _month_index(first, s0)
            rmonth[i] = idx
            if sched is not None:
                if idx < 0:
                    rf[i] = sched[0]
                elif idx < len(sched):
                    rf[i] = sched[idx]
        elif q0 > s0:
            start_date = q0                   # joined the seat mid-period
        # ---- proration ---------------------------------------------------
        f = 1.0
        if basis == "days":
            active = seat_days
            if start_date is not None and start_date > q0:
                active = max(0, int((q1 - max(start_date, q0)).days) + 1) \
                    if start_date <= q1 else 0
            active = max(0, active - leave_days)
            f = active / seat_days
        elif basis == "months":
            if start_date is not None and policy.cutoff is not None:
                first = policy.cutoff.first_counted_month(start_date)
                idx = _month_index(first, s0)
                if idx < 0:
                    f = 0.0                    # not counted yet
                elif s0 <= start_date <= s1:
                    f = D / seat_days          # the whole month counts
                    if whole is not None and fu0[i] != 0:
                        f = whole[i] / fu0[i]  # exact, not a day ratio
            elif start_date is not None and start_date > q0:
                f = max(0, int((q1 - start_date).days) + 1) / seat_days
            if leave_days:
                f *= max(0, seat_days - leave_days) / seat_days
        pf[i] = f
    a["proration_factor"] = pf
    a["ramp_factor"] = rf
    a["ramp_month"] = rmonth
    a["policy_id"] = policy.policy_id
    a["event_id"] = eid
    if miss.any():
        a["policy_missing"] = miss
    fu = _cents.units_array(a["full_seat"].to_numpy(), unit).astype(float)
    raw_p = fu * pf
    raw_r = fu * pf * rf
    gcols = ["person_id"] + ([period_col] if period_col
                             and period_col in a.columns else [])
    pro = np.zeros(len(a), dtype=np.int64)
    per = np.zeros(len(a), dtype=np.int64)
    keyc = [c for c in a.columns if c not in (
        "full_seat", "proration_factor", "ramp_factor", "ramp_month",
        "policy_id", "event_id", "policy_missing", "seat_start",
        "seat_end") and not pd.api.types.is_float_dtype(a[c])]
    keys = _cents.row_keys(a[keyc])
    for idx in _cents.group_positions(a, gcols):
        k = list(keys[idx])
        pro[idx] = _cents.allocate_units(
            raw_p[idx], _cents.to_units(float(raw_p[idx].sum()), 1.0),
            keys=k, tie_break="by_key")
        per[idx] = _cents.allocate_units(
            raw_r[idx], _cents.to_units(float(raw_r[idx].sum()), 1.0),
            keys=k, tie_break="by_key")
    a["prorated"] = _cents.from_units(pro, unit)
    a["personal"] = _cents.from_units(per, unit)
    if not is_pt:
        a.attrs = dict(people.attrs)
        a.attrs["policy_id"] = policy.policy_id
        return a
    out = people.copy()
    out.assigned = a
    out.meta["policy_id"] = policy.policy_id
    out.meta["policy_order"] = tuple(policy.order)
    out.meta["settlement_group"] = gcols
    return out
