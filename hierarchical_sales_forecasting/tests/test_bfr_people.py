"""
v0.47.0 — the BFR batch, person targets and publication.

  BFR-29 (#98)   epic: end-to-end example, territory -> person -> publish
  BFR-30 (#99)   Assignments / assign_targets
  BFR-31 (#100)  full-seat vs personal: proration and ramp policies
  BFR-32 (#101)  role adapters
  BFR-33 (#102)  manager targets
  BFR-34 (#103)  roster changes
  BFR-35 (#104)  person bridge + verify(people=)
  BFR-36 (#105)  publish
"""
import filecmp
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import b2b_revenue_forecasting as bfr

P0, P1 = "2030-01-01", "2030-06-30"
MONTHS = ["2030-01", "2030-02", "2030-03", "2030-04", "2030-05", "2030-06"]


def _cents(s):
    return [int(round(v * 100)) for v in s]


def _targets(per_month=None, cells=("x",)):
    per_month = per_month or {"T1": 150.0, "T2": 100.0, "T3": 50.0}
    return pd.DataFrame([dict(territory_id=t, cell=c, month=m, amount=a)
                         for t, a in per_month.items() for c in cells
                         for m in MONTHS])


def _row(t, pos, person, s=P0, e=P1, split=100.0, role="IC"):
    return dict(territory_id=t, position_id=pos, person_id=person, start=s,
                end=e, split_pct=split, role_type=role)


def _issue_roster():
    """BFR-30's example: T1 A then B; T2 shared 50/50 by B and C; T3 vacant."""
    return pd.DataFrame([
        _row("T1", "S1", "A", P0, "2030-03-31"),
        _row("T1", "S1", "B", "2030-04-01", P1),
        _row("T2", "S2b", "B", split=50.0), _row("T2", "S2c", "C", split=50.0),
        _row("T3", "S3", None)])


def _assign(roster=None, **kw):
    return bfr.Assignments.from_frame(_issue_roster() if roster is None
                                      else roster, period=(P0, P1), **kw)


# ---------------------------------------------------------------- BFR-30
def test_bfr30_issue_example_full_seat_plus_withheld_equals_territory():
    lt = _targets()                                  # T1 900, T2 600, T3 300
    ppl = bfr.assign_targets(lt, _assign())
    fs = ppl.assigned.groupby("person_id").full_seat.sum().round(2)
    assert fs.to_dict() == {"A": 450.0, "B": 750.0, "C": 300.0}
    assert fs.sum() == 1500.0
    w = ppl.withheld
    assert set(w.reason) == {"vacant"} and round(w.amount.sum(), 2) == 300.0
    t = ppl.totals()
    assert t["ties"] and t["territory"] == 1800.0
    assert t["assigned_full_seat"] + t["withheld"] == 1800.0


def test_bfr30_conservation_per_territory_cell_and_sub_period_in_cents():
    lt = _targets({"T1": 100.01, "T2": 33.33, "T3": 0.07},
                  cells=("x", "y"))
    roster = pd.DataFrame([
        _row("T1", "S1", "A", P0, "2030-02-10"),
        _row("T1", "S1", "B", "2030-02-11", P1),     # mid-month handover
        _row("T2", "Sa", "B", split=33.3), _row("T2", "Sb", "C", split=33.3),
        _row("T2", "Sc", "D", split=33.4),
        _row("T3", "S3", "E", "2030-03-20", P1)])    # seat empty before
    ppl = bfr.assign_targets(lt, _assign(roster))
    key = ["territory_id", "cell", "month"]
    a = ppl.assigned.groupby(key).full_seat.apply(lambda s: sum(_cents(s)))
    w = ppl.withheld.groupby(key).amount.apply(lambda s: sum(_cents(s)))
    tot = a.add(w, fill_value=0)
    want = lt.set_index(key).amount.mul(100).round()
    assert (tot.reindex(want.index).fillna(0) == want).all()
    feb = ppl.assigned[(ppl.assigned.territory_id == "T1")
                       & (ppl.assigned.month == "2030-02")
                       & (ppl.assigned.cell == "x")]
    assert feb.set_index("person_id").seat_days.to_dict() == {"A": 10,
                                                              "B": 18}
    assert bfr.verify(lt, people=ppl).attrs["ok"]


def test_bfr30_invalid_data_is_withheld_with_a_reason_never_guessed():
    lt = _targets({"T1": 100.0, "T2": 100.0, "T3": 100.0, "T4": 100.0,
                   "T5": 100.0})
    roster = pd.DataFrame([
        _row("T1", "S1", "A", "2030-05-01", "2030-02-01"),   # reversed
        _row("T2", "S2", "B", P0, "2030-04-30"),
        _row("T2", "S2", "C", "2030-04-15", P1),             # overlap
        _row("T3", "S3a", "D", split=60.0),
        _row("T3", "S3b", "E", split=30.0),                  # 90 != 100
        _row("T4", "S4", "F", P0, None)])                    # open-ended
    A = _assign(roster)
    assert A.invalid.invalid_reason.value_counts().to_dict() == \
        {"overlap": 2, "invalid_interval": 2}
    ppl = bfr.assign_targets(lt, A)
    by = ppl.withheld.groupby(["territory_id", "reason"]).amount.sum()
    assert by.round(2).to_dict() == {
        ("T1", "invalid_interval"): 600.0, ("T2", "overlap"): 600.0,
        ("T3", "split_not_100"): 600.0, ("T4", "invalid_interval"): 600.0,
        ("T5", "unmapped"): 600.0}
    assert len(ppl.assigned) == 0 and ppl.totals()["ties"]
    assert set(ppl.withheld.reason) <= set(bfr.people.WITHHOLD_REASONS)
    with pytest.raises(bfr.BFRError, match="invalid assignment"):
        _assign(roster, on_invalid="error")
    ok = bfr.assign_targets(lt, _assign(roster, allow_open_end=True))
    assert ok.assigned[ok.assigned.person_id == "F"].full_seat.sum() == 600.0


def test_bfr30_positions_and_people_are_separate_ids():
    lt = _targets({"T1": 100.0, "T2": 60.0})
    roster = pd.DataFrame([_row("T1", "SEAT-1", "A"),
                           _row("T2", "SEAT-2", "A")])   # one person, 2 seats
    ppl = bfr.assign_targets(lt, _assign(roster))
    a = ppl.assigned
    assert a.person_id.nunique() == 1 and a.position_id.nunique() == 2
    assert a.groupby("position_id").full_seat.sum().to_dict() == \
        {"SEAT-1": 600.0, "SEAT-2": 360.0}


def test_bfr30_same_inputs_and_as_of_are_byte_identical():
    lt = _targets({"T1": 100.01, "T2": 33.33, "T3": 0.07})
    roster = _issue_roster().assign(recorded="2029-12-01")
    late = pd.DataFrame([dict(_row("T3", "S3x", "LATE"),
                              recorded="2030-01-15")])
    edited = pd.concat([roster, late], ignore_index=True)
    kw = dict(period=(P0, P1), as_of="2029-12-15", recorded_col="recorded")
    a = bfr.assign_targets(lt, bfr.Assignments.from_frame(roster, **kw))
    b = bfr.assign_targets(lt, bfr.Assignments.from_frame(
        edited.sample(frac=1, random_state=3), **kw))    # later, shuffled
    assert a.assigned.to_csv() == b.assigned.to_csv()
    assert a.withheld.to_csv() == b.withheld.to_csv()
    assert a.meta["assignments_snapshot"] == b.meta["assignments_snapshot"]
    c = bfr.assign_targets(lt, bfr.Assignments.from_frame(
        edited, period=(P0, P1), as_of="2030-02-01",
        recorded_col="recorded"))
    assert c.meta["assignments_snapshot"] != a.meta["assignments_snapshot"]


# ---------------------------------------------------------------- BFR-31
POLICY = bfr.TargetPolicy(
    cutoff=bfr.StartCutoff(day=20, before="same_month", after="next_month"),
    proration=bfr.Proration("months"),
    ramp={("IC", "new_hire"): [0.25, 0.5, 0.75, 1.0],
          ("IC", "transfer"): [0.5, 1.0]})


def _one(start, per_month=100.0):
    lt = _targets({"T1": per_month})
    roster = pd.DataFrame([_row("T1", "S1", None, P0,
                                str((pd.Timestamp(start)
                                     - pd.Timedelta(days=1)).date())),
                           _row("T1", "S1", "N", start, P1)])
    if pd.Timestamp(start) == pd.Timestamp(P0):
        roster = roster.iloc[1:]
    return bfr.assign_targets(lt, _assign(roster))


def test_bfr31_cutoff_rule_and_ramp_schedule():
    ev = pd.DataFrame([dict(person_id="N", event_type="new_hire",
                            effective_date="2030-02-12", event_id="H1")])
    out = bfr.apply_policies(_one("2030-02-12"), POLICY, events=ev).assigned
    r = out.set_index("month")
    # started on the 12th (<= day 20): February counts in full
    assert r.loc["2030-02", "full_seat"] == round(100 * 17 / 28, 2)
    assert r.loc["2030-02", "prorated"] == 100.0
    assert r.personal.tolist() == [25.0, 50.0, 75.0, 100.0, 100.0]
    assert r.ramp_factor.tolist() == [0.25, 0.5, 0.75, 1.0, 1.0]
    assert set(out.policy_id) == {POLICY.policy_id}
    assert set(out.event_id) == {"H1"}
    late = pd.DataFrame([dict(person_id="N", event_type="new_hire",
                              effective_date="2030-02-25")])
    out2 = bfr.apply_policies(_one("2030-02-25"), POLICY,
                              events=late).assigned.set_index("month")
    assert out2.loc["2030-02", "personal"] == 0.0     # counts from March
    assert out2.personal.tolist() == [0.0, 25.0, 50.0, 75.0, 100.0]


def test_bfr31_personal_is_round_of_the_product_settled_per_person():
    lt = _targets({"T1": 33.33}, cells=("x", "y", "z"))
    roster = pd.DataFrame([_row("T1", "S1", "N")])
    ppl = bfr.assign_targets(lt, _assign(roster))
    ev = pd.DataFrame([dict(person_id="N", event_type="new_hire",
                            effective_date="2029-12-01")])
    pol = bfr.TargetPolicy(proration=bfr.Proration("none"),
                           ramp={("IC", "new_hire"): [0.3, 0.3, 0.7, 0.7]})
    out = bfr.apply_policies(ppl, pol, events=ev)
    a = out.assigned
    exact = a.full_seat * a.proration_factor * a.ramp_factor
    assert (a.personal - exact).abs().max() < 0.01 + 1e-9   # each row
    assert sum(_cents(a.personal)) == int(round(exact.sum() * 100))
    assert bfr.verify(lt, people=out).attrs["ok"]
    # a ramp that began before the period continues at the right index
    assert a[a.month == "2030-01"].ramp_month.iloc[0] == 1
    assert set(a[a.month == "2030-02"].ramp_factor) == {0.7}
    assert set(a[a.month == "2030-04"].ramp_factor) == {1.0}


def test_bfr31_missing_policy_or_unknown_event_blocks():
    ppl = _one(P0)
    ev = pd.DataFrame([dict(person_id="N", event_type="acquisition",
                            effective_date=P0)])
    with pytest.raises(bfr.PolicyError, match="Unknown event type"):
        bfr.apply_policies(ppl, POLICY, events=ev)
    pol = bfr.TargetPolicy(ramp={("manager", "new_hire"): [0.5]})
    ev2 = pd.DataFrame([dict(person_id="N", event_type="new_hire",
                             effective_date=P0)])
    with pytest.raises(bfr.PolicyError, match="No ramp schedule"):
        bfr.apply_policies(ppl, pol, events=ev2)     # IC has no schedule
    soft = bfr.TargetPolicy(ramp={("manager", "new_hire"): [0.5]},
                            on_missing="no_ramp")
    out = bfr.apply_policies(ppl, soft, events=ev2).assigned
    assert out.policy_missing.all() and (out.ramp_factor == 1.0).all()
    with pytest.raises(ValueError, match="order"):
        bfr.TargetPolicy(order=("ramp", "phase", "prorate"))


def test_bfr31_days_basis_and_leave_of_absence():
    ppl = _one(P0)
    pol = bfr.TargetPolicy(proration=bfr.Proration("days"))
    ev = pd.DataFrame([dict(person_id="N", event_type="leave",
                            effective_date="2030-03-01",
                            end_date="2030-03-15")])
    out = bfr.apply_policies(ppl, pol, events=ev).assigned.set_index("month")
    assert round(out.loc["2030-03", "proration_factor"], 6) == \
        round(16 / 31, 6)
    assert out.loc["2030-03", "personal"] == round(100 * 16 / 31, 2)
    assert out.loc["2030-02", "personal"] == 100.0
    assert (out.full_seat == 100.0).all()            # full-seat untouched


# ---------------------------------------------------------------- BFR-32
def _roles_inputs():
    lt = pd.DataFrame([dict(territory_id=t, product=p, month=m, amount=a)
                       for t in ("T1", "T2") for p, a in (("Cloud", 100.0),
                                                          ("OnPrem", 40.0))
                       for m in MONTHS[:2]])
    roster = pd.DataFrame([
        _row("T1", "S1", "A"),
        _row("T2", "POD", "B", split=60.0, role="pod"),
        _row("T2", "POD2", "C", split=40.0, role="pod"),
        _row("T1", "OV", "SPEC", role="overlay"),
        _row("T2", "OV", "SPEC", P0, "2030-01-16", role="overlay")])
    A = bfr.Assignments.from_frame(roster, period=(P0, "2030-02-28"))
    return lt, A


def test_bfr32_exclusive_roles_conserve_overlays_tie_to_covered_cells():
    lt, A = _roles_inputs()
    overlay = bfr.RoleAdapter("overlay", coverage={"product": ["OnPrem"]},
                              credit="multi")
    ppl = bfr.assign_targets(lt, A, roles=[overlay])
    a = ppl.assigned
    assert set(a.role_type) == {"IC", "pod", "overlay"}
    assert a.credit_mode.notna().all()
    ex = a[a.credit_mode == "exclusive"]
    assert round(ex.full_seat.sum(), 2) == round(lt.amount.sum(), 2)
    pod = ex[ex.role_type == "pod"].groupby("person_id").full_seat.sum()
    assert pod.round(2).to_dict() == {"B": 168.0, "C": 112.0}   # pod book
    ov = a[a.role_type == "overlay"]
    assert set(ov["product"]) == {"OnPrem"}              # only what they cover
    # T1 OnPrem both months (80) + T2 OnPrem for 16 of January's 31 days
    assert round(ov.full_seat.sum(), 2) == round(80 + 40 * 16 / 31, 2)
    # intentional double-crediting: total credit > territory money
    assert a.full_seat.sum() > lt.amount.sum()
    assert ppl.totals()["ties"]                      # overlays never leak in


def test_bfr32_verify_checks_each_role_family_separately():
    lt, A = _roles_inputs()
    ppl = bfr.assign_targets(lt, A, roles=[bfr.RoleAdapter(
        "overlay", coverage=lambda cells, row: cells["product"] == "OnPrem")])
    chk = bfr.verify(lt, people=ppl)
    assert chk.attrs["ok"]
    fam = chk[chk.check.str.startswith("people:")]
    assert {"exclusive", "multi"} <= {s.get("family") for s in fam.scope
                                      if isinstance(s, dict)}
    broken = ppl.copy()
    ix = broken.assigned.index[broken.assigned.role_type == "overlay"][0]
    broken.assigned.loc[ix, "full_seat"] += 1.0
    c2 = bfr.verify(lt, people=broken)
    bad = set(c2[c2.status == "FAIL"].check)
    assert bad == {"people:multi_credit:overlay",
                   "people:multi_credit_rows:overlay"}   # exclusive still ok


def test_bfr32_new_role_type_is_just_an_adapter():
    lt, A = _roles_inputs()
    f = A.frame.copy()
    f.loc[f.role_type == "overlay", "role_type"] = "solutions_engineer"
    A2 = bfr.Assignments.from_frame(
        f[["territory_id", "position_id", "person_id", "start", "end",
           "split_pct", "role_type"]], period=A.period)
    with pytest.raises(bfr.BFRError, match="Unknown role type"):
        bfr.assign_targets(lt, A2)
    se = bfr.RoleAdapter("solutions_engineer",
                         coverage={"product": ["Cloud"]}, credit="multi")
    ppl = bfr.assign_targets(lt, A2, roles=[se])
    got = ppl.assigned[ppl.assigned.role_type == "solutions_engineer"]
    assert set(got["product"]) == {"Cloud"} and set(got.credit_mode) == \
        {"multi"}
    assert "solutions_engineer" not in bfr.people.ROLE_ADAPTERS
    bfr.register_role(se)
    try:
        assert len(bfr.assign_targets(lt, A2).assigned)
    finally:
        bfr.people.ROLE_ADAPTERS.pop("solutions_engineer")


# ---------------------------------------------------------------- BFR-33
def _mgr_inputs():
    lt = pd.DataFrame([dict(region="AMER", team=tm, territory_id=t, month=m,
                            amount=a)
                       for tm, t, a in (("East", "T1", 100.01),
                                        ("East", "T2", 50.0),
                                        ("West", "T3", 70.0),
                                        ("West", "T4", 30.0))
                       for m in MONTHS[:3]])
    return lt


def test_bfr33_nested_nodes_are_counted_once():
    lt = _mgr_inputs()
    leads = pd.DataFrame([
        dict(person_id="VP", node_id="AMER", start=P0, end="2030-03-31"),
        dict(person_id="VP", node_id="East", start=P0, end="2030-03-31"),
        dict(person_id="M2", node_id="West", start=P0, end="2030-03-31")])
    m = bfr.manager_targets(lt, leads, node_cols=["region", "team"])
    tot = m.groupby("person_id").target.sum().round(2)
    assert tot["VP"] == round(lt.amount.sum(), 2)    # AMER once, not +East
    assert tot["M2"] == 300.0
    dbl = bfr.manager_targets(lt, leads, node_cols=["region", "team"],
                              dedupe_nested=False)
    assert round(dbl.groupby("person_id").target.sum()["VP"], 2) == \
        round(lt.amount.sum() + 450.03, 2)
    assert set(m.basis) == {"full_seat"} and set(m.role_type) == {"manager"}


def test_bfr33_managers_of_a_level_sum_to_the_level_rollup():
    lt = _mgr_inputs()
    leads = pd.DataFrame([
        dict(person_id="E1", node_id="East", start=P0, end="2030-02-09"),
        dict(person_id="E2", node_id="East", start="2030-02-10",
             end="2030-03-31"),                      # mid-period change
        dict(person_id="W1", node_id="West", start=P0, end="2030-03-15")])
    m = bfr.manager_targets(lt, leads, node_cols=["region", "team"],
                            period=(P0, "2030-03-31"))
    bn = pd.DataFrame(m.attrs["by_node"])
    wh = pd.DataFrame(m.attrs["withheld"])
    for node in ("East", "West"):
        roll = lt[lt.team == node].groupby("month").amount.apply(
            lambda s: sum(_cents(s)))
        got = bn[bn.node_id == node].groupby("month").amount_units.sum()
        held = (wh[wh.node_id == node].groupby("month").amount_units.sum()
                if len(wh) else pd.Series(dtype=float))
        assert (got.add(held, fill_value=0).reindex(roll.index) == roll).all()
    assert wh.reason.unique().tolist() == ["vacant_lead"]     # West, late Mar
    feb = m[(m.month == "2030-02") & (m.territory_id == "T1")]
    assert sum(_cents(feb.target)) == 10001          # E1 + E2 = territory
    assert feb.set_index("person_id").seat_days.to_dict() == {"E1": 9,
                                                              "E2": 19}


def test_bfr33_personal_and_full_seat_bases_are_both_available():
    lt = _mgr_inputs()
    roster = pd.DataFrame([_row(t, f"S{t}", f"P{t}", P0, "2030-03-31")
                           for t in ("T1", "T2", "T3", "T4")])
    A = bfr.Assignments.from_frame(roster, period=(P0, "2030-03-31"))
    ppl = bfr.assign_targets(lt, A)
    ev = pd.DataFrame([dict(person_id="PT1", event_type="new_hire",
                            effective_date=P0)])
    pol = bfr.TargetPolicy(ramp={("IC", "new_hire"): [0.5, 0.5, 0.5]})
    ppl = bfr.apply_policies(ppl, pol, events=ev)
    leads = pd.DataFrame([dict(person_id="M", node_id="East", start=P0,
                               end="2030-03-31")])
    full = bfr.manager_targets(lt, leads, node_cols=["region", "team"])
    pers = bfr.manager_targets(lt, leads, basis="personal", people=ppl,
                               node_cols=["region", "team"])
    assert set(full.basis) == {"full_seat"} and set(pers.basis) == \
        {"personal"}
    assert round(full.target.sum(), 2) == 450.03
    assert round(pers.target.sum(), 2) == round(
        ppl.assigned[ppl.assigned.territory_id.isin(["T1", "T2"])]
        .personal.sum(), 2)
    assert pers.target.sum() < full.target.sum()     # T1 is ramping
    mine = bfr.apply_policies(
        full, bfr.TargetPolicy(ramp={("manager", "new_hire"): [0.5]}),
        events=pd.DataFrame([dict(person_id="M", event_type="new_hire",
                                  effective_date=P0)]),
        sub_period_col="month", period_col=None)
    assert round(mine.personal.sum(), 2) < round(mine.full_seat.sum(), 2)


# ---------------------------------------------------------------- BFR-34
def _published():
    lt = _targets({"T1": 100.01, "T2": 33.33, "T3": 77.77, "T4": 10.0},
                  cells=("x", "y"))
    roster = pd.DataFrame([
        _row("T1", "S1", "A"),
        _row("T2", "S2a", "B", split=50.0), _row("T2", "S2b", "C",
                                                 split=50.0),
        _row("T3", "S3", "D"), _row("T4", "S4", None)])
    return lt, bfr.assign_targets(lt, _assign(roster))


def test_bfr34_unaffected_people_keep_their_published_cents_exactly():
    lt, pub = _published()
    events = pd.DataFrame([
        dict(event_type="vacate", person_id="D", position_id="S3",
             effective_date="2030-04-16", event_id="EV-1"),
        dict(event_type="fill", person_id="E", position_id="S3",
             effective_date="2030-05-20", event_id="EV-2"),
        dict(event_type="fill", person_id="F", position_id="S4",
             effective_date="2030-03-01", event_id="EV-3")])
    new, diff = bfr.apply_roster_changes(pub, events)
    key = ["person_id", "position_id", "territory_id", "cell", "month"]
    old = pub.assigned.set_index(key).full_seat
    cur = new.assigned.set_index(key).full_seat
    for person in ("A", "B", "C"):                   # untouched people
        assert old.xs(person, level="person_id").equals(
            cur.xs(person, level="person_id"))
    assert new.totals()["ties"] and bfr.verify(lt, people=new).attrs["ok"]
    assert set(diff[diff.kind == "person"].person_id) == {"D", "E", "F"}
    assert diff.event_id.notna().all()
    d = diff[(diff.person_id == "D")].event_id.unique().tolist()
    assert all("EV-1" in x for x in d)
    assert set(diff[diff.person_id == "F"].event_id) == {"EV-3"}
    # the vacated days are visible as withheld and still reconcile
    w = new.withheld[new.withheld.territory_id == "T3"]
    assert set(w.month) == {"2030-04", "2030-05"} and set(w.reason) == \
        {"vacant"}
    apr = new.assigned[(new.assigned.territory_id == "T3")
                       & (new.assigned.month == "2030-04")]
    assert set(apr.seat_days) == {15}


def test_bfr34_move_and_coverage_policies():
    lt, pub = _published()
    move = pd.DataFrame([dict(event_type="move", person_id="D",
                              from_position_id="S3", position_id="S4",
                              effective_date="2030-04-01",
                              event_id="MOVE")])
    new, diff = bfr.apply_roster_changes(pub, move)
    d = new.assigned[new.assigned.person_id == "D"]
    assert set(d[d.month <= "2030-03"].territory_id) == {"T3"}
    assert set(d[d.month >= "2030-04"].territory_id) == {"T4"}
    assert new.totals()["ties"]
    vac = pd.DataFrame([dict(event_type="vacate", person_id="D",
                             position_id="S3", effective_date="2030-04-01",
                             event_id="V")])
    ph, _ = bfr.apply_roster_changes(pub, vac, coverage_policy="placeholder")
    tbh = ph.assigned[ph.assigned.is_placeholder]
    assert set(tbh.person_id) == {"TBH:S3"} and ph.totals()["ties"]
    assert round(tbh.full_seat.sum(), 2) == round(77.77 * 2 * 3, 2)
    cover = pd.concat([vac, pd.DataFrame([dict(
        event_type="cover", person_id="A", position_id="S3",
        effective_date="2030-04-01", end_date="2030-04-30",
        event_id="COVER")])])
    no_t, d1 = bfr.apply_roster_changes(pub, cover)
    assert "T3" not in set(no_t.assigned[no_t.assigned.person_id == "A"]
                           .territory_id)
    assert any(n["note"] == "coverage without a target"
               for n in d1.attrs["notes"])
    with_t, _ = bfr.apply_roster_changes(pub, cover,
                                         coverage_policy="cover_with_target")
    a = with_t.assigned[(with_t.assigned.person_id == "A")
                        & (with_t.assigned.territory_id == "T3")]
    assert set(a.month) == {"2030-04"} and with_t.totals()["ties"]
    with pytest.raises(bfr.BFRError, match="Unknown roster event"):
        bfr.apply_roster_changes(pub, vac.assign(event_type="teleport"))


# ---------------------------------------------------------------- BFR-35
def test_bfr35_bridge_ties_step_by_step():
    ev = pd.DataFrame([dict(person_id="N", event_type="new_hire",
                            effective_date="2030-02-12", event_id="H1")])
    ppl = bfr.apply_policies(_one("2030-02-12", per_month=333.33), POLICY,
                             events=ev)
    br = bfr.person_bridge(ppl)
    assert br.ties.all()
    r = br.iloc[0]
    assert round(r.territory_amount + r.share_adj, 2) == r.full_seat
    assert round(r.full_seat + r.proration_adj + r.ramp_adj + r.uplift_adj,
                 2) == r.personal
    assert r.personal == round(ppl.assigned.personal.sum(), 2)
    detail = bfr.person_bridge(ppl, by=["person_id", "month"])
    assert round(detail.personal.sum(), 2) == r.personal   # granular ties
    assert detail.ties.all() and len(detail) == 5
    with pytest.raises(ValueError, match="by columns"):
        bfr.person_bridge(ppl, by=["nope"])


def test_bfr35_verify_people_covers_the_four_checks():
    lt, pub = _published()
    pol = bfr.TargetPolicy(ramp={("IC", "new_hire"): [0.5, 1.0]})
    ppl = bfr.apply_policies(pub, pol, events=pd.DataFrame([dict(
        person_id="A", event_type="new_hire", effective_date=P0)]))
    feed = ppl.assigned.groupby("person_id", as_index=False).personal.sum()
    chk = bfr.verify(lt, people=ppl, downstream={"comp": feed,
                                                 "crm": feed.copy()})
    assert chk.attrs["ok"]
    names = set(chk.check)
    assert {"people:full_seat_plus_withheld_eq_territory",      # (1)
            "people:downstream:comp", "people:downstream:crm",  # (2)
            "people:payload_checksum",                          # (3)
            "people:person_count",                              # (4)
            "people:downstream_count:comp",
            "people:personal_settlement"} <= names
    # (2) a consumer that received a different number
    off = feed.copy()
    off.loc[0, "personal"] += 0.01
    c2 = bfr.verify(lt, people=ppl, downstream={"comp": off})
    f = c2[c2.status == "FAIL"]
    assert set(f.check) == {"people:downstream:comp"} and \
        0.01 in set(f.gap.dropna())
    # (3) the financial payload changed after people were attached
    lt2 = lt.copy()
    lt2.loc[0, "amount"] += 5.0
    c3 = bfr.verify(lt2, people=ppl)
    assert "people:payload_checksum" in set(c3[c3.status == "FAIL"].check)
    # (1) a cell that no longer ties
    broken = ppl.copy()
    broken.assigned.loc[0, "full_seat"] += 0.01
    c4 = bfr.verify(lt, people=broken)
    assert "people:cell_conservation" in set(c4[c4.status == "FAIL"].check)
    # (4) a consumer missing a person
    c5 = bfr.verify(lt, people=ppl, downstream={"comp": feed.iloc[1:]})
    assert "people:downstream_count:comp" in set(
        c5[c5.status == "FAIL"].check)


# ---------------------------------------------------------------- BFR-36
def _bundle(tmp, **kw):
    lt, pub = _published()
    pol = bfr.TargetPolicy(ramp={("IC", "new_hire"): [0.5, 1.0]})
    ppl = bfr.apply_policies(pub, pol, events=pd.DataFrame([dict(
        person_id="A", event_type="new_hire", effective_date=P0)]))
    return lt, ppl, bfr.publish(str(tmp), people=ppl, territory=lt, **kw)


def test_bfr36_identical_inputs_give_byte_identical_bundles(tmp_path):
    _, _, m1 = _bundle(tmp_path / "a")
    _, _, m2 = _bundle(tmp_path / "b")
    names = sorted(os.listdir(tmp_path / "a"))
    assert names == sorted(os.listdir(tmp_path / "b"))
    assert {"manifest.json", "territory.csv", "person.csv",
            "person_detail.csv", "bridge.csv", "verify.csv",
            "withheld.csv"} <= set(names)
    for n in names:
        assert filecmp.cmp(tmp_path / "a" / n, tmp_path / "b" / n,
                           shallow=False), n
    assert m1["run_id"] == m2["run_id"]
    man = json.load(open(tmp_path / "a" / "manifest.json"))
    import hashlib
    for fn, meta in man["files"].items():
        raw = open(tmp_path / "a" / fn, "rb").read()
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
        assert b"\r" not in raw
        assert meta["rows"] == len(pd.read_csv(tmp_path / "a" / fn))
    assert man["package_version"] == bfr.__version__
    assert man["verify"]["ok"] and man["verify"]["n_failed"] == 0
    assert man["inputs"]["policy_id"].startswith("policy-")
    tot = man["files"]["person_detail.csv"]["totals_in_units"]
    assert tot["full_seat"] + man["files"]["withheld.csv"][
        "totals_in_units"]["amount"] == man["files"]["territory.csv"][
        "totals_in_units"]["amount"]


def test_bfr36_fails_closed_unless_overridden_with_a_recorded_reason(
        tmp_path):
    lt, pub = _published()
    broken = pub.copy()
    broken.assigned.loc[0, "full_seat"] += 1.0
    with pytest.raises(bfr.VerificationError, match="nothing was written"):
        bfr.publish(str(tmp_path / "x"), people=broken, territory=lt)
    assert not os.path.exists(tmp_path / "x")
    m = bfr.publish(str(tmp_path / "y"), people=broken, territory=lt,
                    override_reason="CFO approved 2030-01-05, ticket 4411")
    man = json.load(open(tmp_path / "y" / "manifest.json"))
    assert man["verify_overridden"] is True and not man["verify"]["ok"]
    assert "ticket 4411" in man["override_reason"]
    assert m["run_id"] == man["run_id"]


def test_bfr36_person_outputs_carry_ids_only(tmp_path):
    lt, pub = _published()
    named = pub.copy()
    named.assigned["person_name"] = "Jane Example"
    named.assigned["email"] = "jane@example.invalid"
    m = bfr.publish(str(tmp_path / "ids"), people=named, territory=lt)
    detail = pd.read_csv(tmp_path / "ids" / "person_detail.csv")
    assert "person_name" not in detail.columns and "email" not in \
        detail.columns
    assert m["dropped_columns"]["person_detail"] == ["email", "person_name"]
    blob = b"".join(open(tmp_path / "ids" / f, "rb").read()
                    for f in os.listdir(tmp_path / "ids"))
    assert b"Jane" not in blob and b"example.invalid" not in blob
    assert {"person_id", "position_id", "full_seat"} <= set(detail.columns)
    keep = bfr.publish(str(tmp_path / "all"), people=named, territory=lt,
                       id_only=False)
    assert "person_name" in pd.read_csv(
        tmp_path / "all" / "person_detail.csv").columns
    with pytest.raises(ValueError, match="include"):
        bfr.publish(str(tmp_path / "z"), people=pub, include=("secrets",))
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="parquet"):
            bfr.publish(str(tmp_path / "p"), people=pub, territory=lt,
                        formats=("csv", "parquet"))


# ---------------------------------------------------------------- BFR-29
def _run_example(out):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(here, "examples"))
    try:
        import end_to_end_people as ex
    finally:
        sys.path.pop(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bfr.BFRWarning)
        return ex.run(str(out), verbose=False)


def test_bfr29_end_to_end_with_only_bfr(tmp_path):
    pytest.importorskip("scipy")
    plan, people, checks, manifest = _run_example(tmp_path / "bundle")
    assert plan.steps == ["cascade", "apply", "phase", "to_people"]
    assert checks.attrs["ok"] and (checks.status == "ok").all()
    a = people.assigned
    # ~20 people: ICs, a pod, an overlay and a manager tier
    n = a.person_id.nunique() + people.managers.person_id.nunique()
    assert 18 <= n <= 22
    assert {"IC", "pod", "overlay"} <= set(a.role_type)
    assert set(people.managers.role_type) == {"manager"}
    assert set(people.withheld.reason) == {"vacant"}         # the vacancy
    assert {"new_hire", "transfer"} <= set(
        plan and a.event_id.dropna().map(
            {"HR-1001": "new_hire", "HR-1002": "transfer",
             "HR-0990": "new_hire"}))
    assert sorted(manifest["files"]) == [
        "bridge.csv", "ledger.csv", "managers.csv", "person.csv",
        "person_detail.csv", "territory.csv", "verify.csv", "withheld.csv"]


def test_bfr29_person_full_seat_plus_withheld_equals_territory(tmp_path):
    pytest.importorskip("scipy")
    plan, people, _, _ = _run_example(tmp_path / "bundle")
    ex = people.exclusive()
    key = ["territory_id", "product", "period", "month"]
    a = ex.groupby(key).full_seat.apply(lambda s: sum(_cents(s)))
    w = people.withheld.groupby(key).amount.apply(lambda s: sum(_cents(s)))
    t = plan.leaves.groupby(key).amount.apply(lambda s: sum(_cents(s)))
    assert (a.add(w, fill_value=0).reindex(t.index).fillna(0) == t).all()
    # and the phased territory money is exactly the plan targets
    by = plan.leaves.groupby(["product", "period"]).amount.apply(
        lambda s: sum(_cents(s)))
    want = plan.targets.set_index(["product", "period"]).target
    assert (by == (want * 100).round().astype(int)).all()


def test_bfr29_every_person_target_is_explainable(tmp_path):
    pytest.importorskip("scipy")
    plan, people, _, _ = _run_example(tmp_path / "bundle")
    br = bfr.person_bridge(people, by=["person_id"])
    assert br.ties.all()                             # back to territory cells
    assert set(br.person_id) == set(people.assigned.person_id)
    led = plan.reports["solve"].ledger               # and to constraints
    assert led.cause.notna().all()
    assert led.cause.str.match(r"^(pin|lock|absorb_from|floor):?").all()
    net = led.groupby(["region", "product", "period"]).delta.sum().round(2)
    assert (net == 0).all()                          # nets to zero per cell
    ex = bfr.explain(plan.reports["solve"].ledger.pipe(
        lambda _: plan.base_leaves.assign(amount=plan.base_leaves.amount)),
        plan.base_leaves, plan.reports["solve"].ledger,
        by=["territory_id"])
    assert len(ex) == 0                              # same frame: no delta


# ---------------------------------------------------------------------------
# A phased frame goes straight into the person layer (flat-function path)
# ---------------------------------------------------------------------------
def _phased_territories():
    terr = pd.DataFrame(
        [("AMER", "East", "T1", "Q1", 300_000.00),
         ("AMER", "East", "T2", "Q1", 240_000.00)],
        columns=["region", "team", "territory_id", "period", "amount"])
    # curves WITHOUT curve_id / curve_version -> phase() writes them as null
    curves = pd.DataFrame({"period": "Q1",
                           "month": ["2030-01", "2030-02", "2030-03"],
                           "weight": [0.25, 0.35, 0.40]})
    return bfr.phase(terr, curves)


def test_phase_output_feeds_person_layer_without_the_facade():
    monthly = _phased_territories()
    assert monthly["curve_id"].isna().all()          # the null provenance
    roster = pd.DataFrame([
        dict(territory_id="T1", position_id="S1", person_id="E1",
             start="2030-01-01", end="2030-03-31", split_pct=100,
             role_type="IC"),
        dict(territory_id="T2", position_id="S2", person_id="E2",
             start="2030-02-01", end="2030-03-31", split_pct=100,
             role_type="IC"),
        dict(territory_id="T2", position_id="S2", person_id=None,
             start="2030-01-01", end="2030-01-31", split_pct=100,
             role_type="IC")])
    A = bfr.Assignments.from_frame(roster, period=("2030-01-01", "2030-03-31"))
    ppl = bfr.assign_targets(monthly, A)
    # provenance columns are not cell dimensions
    assert not set(ppl.dims) & {"curve_id", "curve_version", "curve_scope",
                                "curve_norm_deviation"}
    policy = bfr.TargetPolicy(cutoff=bfr.StartCutoff(day=15),
                              proration=bfr.Proration("months"),
                              ramp={("IC", "new_hire"): [0.5, 1.0]})
    ev = pd.DataFrame([dict(person_id="E2", event_type="new_hire",
                            effective_date="2030-02-01", event_id="H1")])
    ppl = bfr.apply_policies(ppl, policy, events=ev)   # used to TypeError
    chk = bfr.verify(monthly, people=ppl, value_col="amount",
                     node_cols=["region", "team", "territory_id"])
    assert chk.attrs["ok"], chk[chk.status == "FAIL"]
    t = ppl.totals()
    assert t["ties"] and t["territory"] == 540_000.00
    assert t["withheld"] == 60_000.00                  # T2, January, vacant


def test_person_checks_keep_rows_whose_dimension_is_null():
    # a genuine (non-provenance) dimension holding a missing value must
    # still be counted by the cell-conservation check
    monthly = _phased_territories().drop(
        columns=["curve_id", "curve_version", "curve_scope",
                 "curve_norm_deviation"]).assign(segment=None)
    roster = pd.DataFrame([dict(
        territory_id=t, position_id="S" + t, person_id="E" + t,
        start="2030-01-01", end="2030-03-31", split_pct=100, role_type="IC")
        for t in ("T1", "T2")])
    A = bfr.Assignments.from_frame(roster, period=("2030-01-01", "2030-03-31"))
    ppl = bfr.assign_targets(monthly, A)
    assert "segment" in ppl.dims
    chk = bfr.verify(monthly, people=ppl, value_col="amount",
                     node_cols=["region", "team", "territory_id"])
    assert chk.attrs["ok"], chk[chk.status == "FAIL"]
