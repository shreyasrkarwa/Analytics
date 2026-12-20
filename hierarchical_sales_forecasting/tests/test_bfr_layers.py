"""
v0.47.0 — the BFR batch, layers around the cascade.

  BFR-10 (#79)  apply_uplift / pins_to_base
  BFR-14 (#83)  verify() and signed reconcile
  BFR-16 (#85)  from_leaves / to_leaves
  BFR-17 (#86)  build_crosswalk / remap
  BFR-20 (#89)  build_leaf_metrics
  BFR-27 (#96)  phase
"""
import warnings

import numpy as np
import pandas as pd
import pytest

import b2b_revenue_forecasting as bfr
from b2b_revenue_forecasting import Lock, MetricSpec, Pin, cascade_many


def _cents(s):
    return [int(round(v * 100)) for v in s]


def _quotas(target=1000.0, hedge=1.0, periods=("Q1",)):
    rows = [dict(region="R", team=f"T{k}", rep=f"r{k}{i}",
                 m=float(2 * k + i + 1)) for k in range(2) for i in range(3)]
    t = pd.DataFrame([dict(region="R", period=p, target=target)
                      for p in periods])
    q, _ = cascade_many(pd.DataFrame(rows), t, ["region"], "target",
                        ["region", "team", "rep"],
                        metrics=[MetricSpec("m", columns=["m"])],
                        hedge_multiplier=hedge)
    return q, t


# ---------------------------------------------------------------- BFR-10
def test_bfr10_leaf_rates_do_not_compound_and_may_exceed_100pct():
    q, _ = _quotas()
    rules = [bfr.UpliftRule(0.10), bfr.UpliftRule(1.50, {"node_id": "r00"},
                                                  priority=5, ref="star"),
             bfr.UpliftRule(0.25, {"node_id": ["r10", "r11"]}, priority=1)]
    up, rep = bfr.apply_uplift(q, rules, group_keys=["region", "period"])
    lv = up[up.is_leaf].set_index("node_id")
    assert lv.loc["r00", "uplift_rate"] == 1.5
    assert lv.loc["r00", "uplift_source"] == "star"
    exp = [int(np.floor(b * 100 * (1 + r) + 0.5 + 1e-9))
           for b, r in zip(lv.base_quota, lv.uplift_rate)]
    assert _cents(lv.uplifted) == exp                # round(base x (1+r))
    own = up.set_index("node_id").uplifted
    for p, g in up.groupby("parent"):                # every node: exact sum
        assert sum(_cents(g.uplifted)) == int(round(own[p] * 100))
    assert up.base_quota.tolist() == q.base_quota.tolist()   # base intact
    assert rep.uplifted_total.iloc[0] == own["R"]
    with pytest.raises(ValueError, match="max_rate"):
        bfr.apply_uplift(q, 6.0)
    assert bfr.apply_uplift(q, 6.0, max_rate=10.0)[0].uplifted.notna().all()
    with pytest.raises(ValueError, match="default rule"):
        bfr.apply_uplift(q, [bfr.UpliftRule(0.1, {"node_id": "r00"})])


def test_bfr10_base_locks_are_unaffected_by_uplift():
    q, _ = _quotas()
    lock = Lock("T0", grain=["region", "period"], ref="L")
    e, _ = bfr.apply_pins(q, [Pin("r00", 99.0)], locks=[lock])
    before = e[e.node_id == "T0"].base_quota.iloc[0]
    up, _ = bfr.apply_uplift(e, [bfr.UpliftRule(0.07),
                                 bfr.UpliftRule(0.9, {"node_id": "r01"},
                                                priority=1)])
    assert up[up.node_id == "T0"].base_quota.iloc[0] == before
    vec = pd.DataFrame({"region": ["R"], "period": ["Q1"],
                        "amount": [before]})
    assert bfr.verify(up, locks=[Lock("T0", vector=vec,
                                      grain=["region", "period"],
                                      ref="L")]).attrs["ok"]


def test_bfr10_uplifted_pin_converts_to_base_and_ties_exactly():
    q, t = _quotas()
    q["rate"] = np.where(q.node_id.isin(["r00", "r01"]), 0.2, 0.05)
    wanted = Pin("T0", 240.00, basis="uplifted", ref="UP-1")
    with pytest.raises(ValueError, match="pins_to_base"):
        bfr.apply_pins(q, [wanted])
    base_pins = bfr.pins_to_base([wanted], q, "rate")
    assert base_pins[0].basis == "base"
    assert base_pins[0].meta["uplifted_total"] == 240.00
    e, _ = bfr.apply_pins(q, base_pins)
    e["rate"] = q["rate"]
    up, rep = bfr.apply_uplift(e, "rate", pins=[wanted])
    own = up.set_index("node_id")
    assert own.loc["T0", "uplifted"] == 240.00       # exact
    kids = up[up.parent == "T0"]
    assert sum(_cents(kids.uplifted)) == 24000       # parent tie intact
    raw = kids.base_quota * (1 + kids.uplift_rate)
    assert (kids.uplifted - raw).abs().max() < 0.011  # cents only
    assert bfr.verify(e, t, grain=["region", "period"]).attrs["ok"]
    assert rep.attrs["settled_pins"][0]["pin_ref"] == "UP-1"
    with pytest.raises(bfr.PinConflictError, match="pins_to_base"):
        bfr.apply_uplift(q, "rate", pins=[wanted])   # base not solved yet


# ---------------------------------------------------------------- BFR-14
def test_bfr14_negative_cell_off_by_one_cent_fails():
    h = pd.DataFrame({"root": ["R"] * 3, "t": ["a", "b", "c"],
                      "m": [1.0, 1.0, 1.0]})
    t = pd.DataFrame({"root": ["R", "R"], "comp": ["base", "churn"],
                      "target": [100.0, -100.0]})
    q, _ = cascade_many(h, t, ["root"], "target", ["root", "t"],
                        metrics=[MetricSpec("m", columns=["m"])],
                        sign_policy="signed")
    grain = ["root", "comp"]
    assert bfr.verify(q, t, grain=grain, marginals=["comp"]).attrs["ok"]
    bad = q.copy()
    ix = bad.index[(bad.comp == "churn") & (bad.node_id == "a")][0]
    bad.loc[ix, "base_quota"] += 0.01
    chk = bfr.verify(bad, t, grain=grain, marginals=["comp"])
    assert not chk.attrs["ok"]
    failed = chk[chk.status == "FAIL"]
    assert {"rollup", "grain_total", "marginal:comp"} <= set(failed.check)
    assert (failed[failed.check == "grain_total"].gap == 0.01).all()
    assert list(chk.columns[:6]) == ["check", "scope", "expected", "actual",
                                     "gap", "status"]
    assert bfr.verify(bad, t, grain=grain, tolerance=0.01).attrs["ok"]
    assert not bfr.verify(q, t, grain=grain, signed=False).attrs["ok"]
    with pytest.raises(bfr.VerificationError):
        bfr.verify(bad, t, grain=grain, raise_on_fail=True)


def test_bfr14_reconcile_no_longer_skips_negative_rows():
    h = pd.DataFrame({"root": ["R"] * 2, "t": ["a", "b"], "m": [1.0, 3.0]})
    t = pd.DataFrame({"root": ["R"], "target": [-1000.0]})
    q, _ = cascade_many(h, t, ["root"], "target", ["root", "t"],
                        metrics=[MetricSpec("m", columns=["m"])],
                        sign_policy="signed", hedge_multiplier=1.1)
    assert bfr.reconcile(q, hedge=1.1)["ok"].all()
    bad = q.copy()
    bad.loc[bad.node_id == "a", "cascaded_quota"] = -999.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert not bfr.reconcile(bad, hedge=1.1)["ok"].all()


def test_bfr14_one_call_gates_pins_locks_floors_excluded():
    q, t = _quotas()
    pins = [Pin("r00", 120.0, ref="P1"), Pin("T1", 700.0, ref="P2"),
            Pin("r10", 250.0, ref="P3")]             # consistent nested
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e, _ = bfr.apply_pins(q, pins, absorb="nearest")
    chk = bfr.verify(e, t, grain=["region", "period"], pins=pins)
    assert chk.attrs["ok"]                           # zero false alarms
    assert (chk[chk.check == "pin"].status == "ok").all()
    assert not bfr.verify(q, t, grain=["region", "period"],
                          pins=pins).attrs["ok"]
    lv = bfr.to_leaves(e)
    lv["floor"] = 0.0
    lv.loc[lv.leaf_id == "r01", "floor"] = 9999.0
    f = bfr.verify(lv, floors="floor")
    assert not f.attrs["ok"] and "floor" in set(f[f.status == "FAIL"].check)
    assert not bfr.verify(lv, excluded={"leaf_id": ["r00"]}).attrs["ok"]
    assert bfr.verify(lv, excluded={"leaf_id": ["nope"]}).attrs["ok"]


# ---------------------------------------------------------------- BFR-16
def _alloc():
    return pd.DataFrame([
        dict(region="R", team=tm, rep=r, product=p, amount=a)
        for p, amts in (("A", [33.33, 33.33, 33.34, 0.0]),
                        ("B", [10.01, 20.02, 30.03, 40.04]))
        for (tm, r), a in zip([("T1", "r1"), ("T1", "r2"), ("T2", "r3"),
                               ("T2", "r4")], amts)])


def test_bfr16_round_trip_is_identical_and_parents_are_rollups():
    df = _alloc()
    q = bfr.from_leaves(df, ["region", "team", "rep"], "amount", ["product"])
    back = bfr.to_leaves(q, leaf_col="rep")
    m = df.merge(back, on=["product", "rep"], suffixes=("", "_rt"))
    assert _cents(m.amount) == _cents(m.amount_rt)
    assert m.team.tolist() == m.team_rt.tolist()     # ancestor path rebuilt
    own = q.set_index(["product", "node_id"]).base_quota
    for (prod, parent), g in q.groupby(["product", "parent"]):
        assert sum(_cents(g.base_quota)) == \
            int(round(own[(prod, parent)] * 100))
    assert own[("A", "R")] == 100.0 and own[("B", "R")] == 100.1
    assert q.attrs["cascade_row_keys"] == ["product"]


def test_bfr16_accepted_by_the_pin_tools_without_warnings():
    pytest.importorskip("scipy")
    q = bfr.from_leaves(_alloc(), ["region", "team", "rep"], "amount",
                        ["product"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")               # ANY warning fails
        e, rep = bfr.apply_pins(q, [Pin("r3", 28.34,
                                        scope={"product": "A"})])
        e2, _ = bfr.transfer(e, "r1", "r2", amount=3.0,
                             scope={"product": "A"})
        assert bfr.reconcile(e2)["ok"].all()
        lv = bfr.to_leaves(e2, leaf_col="rep")
        out, srep = bfr.solve_pins(lv, ["product"],
                                   [Pin("T1", 60.0, scope={"product": "B"})])
    assert rep.feasible.all() and srep.ok
    v = e.set_index(["product", "node_id"]).base_quota
    assert v[("A", "r3")] == 28.34 and v[("A", "T2")] == 33.34
    assert v[("A", "r4")] == 5.0     # the zero-baseline sibling absorbed


def test_bfr16_bad_input_fails_loudly():
    df = _alloc()
    with pytest.raises(ValueError, match="one row per leaf"):
        bfr.from_leaves(pd.concat([df, df.iloc[:1]]),
                        ["region", "team", "rep"], "amount", ["product"])
    clash = df.copy()
    clash.loc[clash.rep == "r3", "team"] = "T1"
    clash.loc[clash.rep == "r4", "rep"] = "T1"       # id used at two levels
    with pytest.raises(ValueError, match="two places"):
        bfr.from_leaves(clash, ["region", "team", "rep"], "amount",
                        ["product"])


# ---------------------------------------------------------------- BFR-17
def _moves():
    old = pd.DataFrame({"entity_id": range(12),
                        "leaf_id": ["A"] * 4 + ["B"] * 4 + ["C"] * 4})
    new = pd.DataFrame({"entity_id": range(12),
                        "leaf_id": ["A2"] * 4 + ["B2"] * 3 + ["C2"]
                        + ["C2"] * 4})
    return old, new


def test_bfr17_strict_crosswalk_and_loud_failures():
    old, new = _moves()
    cw, rep = bfr.build_crosswalk(old, new)
    assert dict(zip(cw.old_id, cw.new_id)) == {"A": "A2", "B": "B2",
                                               "C": "C2"}
    assert cw.set_index("old_id").loc["B", "share"] == 0.75
    merged = new.assign(leaf_id=new.leaf_id.replace({"B2": "A2"}))
    with pytest.raises(bfr.CrosswalkError, match="many_to_one") as ei:
        bfr.build_crosswalk(old, merged)
    assert set(ei.value.problems.old_id) == {"A", "B"}
    split = new.assign(leaf_id=["A2", "A2", "X", "X"] + list(new.leaf_id[4:]))
    with pytest.raises(bfr.CrosswalkError, match="ambiguous"):
        bfr.build_crosswalk(old, split)
    gone = new[new.entity_id >= 4]
    with pytest.raises(bfr.CrosswalkError, match="unmapped"):
        bfr.build_crosswalk(old, gone)
    _, rep = bfr.build_crosswalk(old, gone, require_one_to_one=False)
    assert rep.set_index("old_id").loc["A", "status"] == "unmapped"


def test_bfr17_remapped_constraints_equal_natively_authored_ones():
    old, new = _moves()
    cw, _ = bfr.build_crosswalk(old, new)

    def frame(names):
        df = pd.DataFrame({"region": ["R"] * 3, "leaf": names,
                           "amount": [100.0, 200.0, 300.0]})
        return bfr.from_leaves(df, ["region", "leaf"], "amount", [])
    pins_old = [Pin("A", 150.0, ref="p", exclude=["C"])]
    locks_old = [Lock("B", grain=[], ref="lk")]
    floors_old = pd.DataFrame({"leaf_id": ["C"], "floor": [10.0]})
    ref_old = pd.DataFrame({"node_id": ["A", "B", "C", "R"],
                            "base_quota": [1.0, 2.0, 3.0, 6.0]})
    pins, locks, floors, reference = bfr.remap(
        cw, pins=pins_old, locks=locks_old, floors=floors_old,
        reference=ref_old, valid_ids=["R"])
    assert (pins[0].node, pins[0].exclude, pins[0].ref) == ("A2", ["C2"], "p")
    assert locks[0].node == "B2" and locks[0].ref == "lk"
    assert floors.leaf_id.tolist() == ["C2"]
    assert reference.node_id.tolist() == ["A2", "B2", "C2", "R"]
    native = [Pin("A2", 150.0, ref="p")]
    a, _ = bfr.apply_pins(frame(["A2", "B2", "C2"]),
                          [pins[0].replace(exclude=[])], locks=locks)
    b, _ = bfr.apply_pins(frame(["A2", "B2", "C2"]), native,
                          locks=[Lock("B2", grain=[], ref="lk")])
    assert a.base_quota.tolist() == b.base_quota.tolist()
    assert a.set_index("node_id").base_quota.to_dict() == \
        {"R": 600.0, "A2": 150.0, "B2": 200.0, "C2": 250.0}
    pins2, _, _, _ = bfr.remap(cw, pins=[Pin("A", 150.0, ref="p")])
    x, _ = bfr.apply_pins(frame(["A2", "B2", "C2"]), pins2)
    y, _ = bfr.apply_pins(frame(["A2", "B2", "C2"]),
                          [Pin("A2", 150.0, ref="p")])
    assert x.base_quota.tolist() == y.base_quota.tolist()
    # the silent failure this replaces: the OLD pin matches nothing
    with pytest.raises(bfr.EmptyScopeError):
        bfr.apply_pins(frame(["A2", "B2", "C2"]), [Pin("A", 150.0)])


def test_bfr17_orphans_raise_in_strict_mode_and_are_reported_otherwise():
    old, new = _moves()
    cw, _ = bfr.build_crosswalk(old, new)
    stale = [Pin("ZZ", 5.0, ref="stale"), Pin("A", 1.0, ref="ok")]
    with pytest.raises(bfr.CrosswalkError, match="not in the crosswalk") as ei:
        bfr.remap(cw, pins=stale)
    assert ei.value.problems.old_id.tolist() == ["ZZ"]
    res = bfr.remap(cw, pins=stale, strict=False)
    assert [p.ref for p in res.pins] == ["ok"]
    assert res.report.set_index("old_id").loc["ZZ", "status"] == "orphaned"
    bad = pd.concat([cw, cw.iloc[:1].assign(new_id="other")])
    with pytest.raises(bfr.CrosswalkError, match="one-to-one"):
        bfr.remap(bad, pins=stale)


# ---------------------------------------------------------------- BFR-20
def _entities():
    ent = pd.DataFrame({
        "entity_id": [1, 2, 3, 4, 5, 6],
        "arr": [100.10, 200.20, 300.30, 400.40, 50.05, 9.95],
        "seats": [1, 2, 3, 4, 5, 6],
        "status": ["ok", "ok", "ok", "ok", "churned", "ok"]})
    mp = pd.DataFrame({"entity_id": [1, 2, 3, 3, 4, 4],
                       "leaf_id": ["A", "A", "B", "B", "A", "B"]})
    return ent, mp


def test_bfr20_conflicting_mappings_raise_or_are_flagged():
    ent, mp = _entities()
    with pytest.raises(bfr.BFRError, match="more than one leaf"):
        bfr.build_leaf_metrics(ent, mp, value_cols=["arr"],
                               min_coverage=0.0)
    lm, cov = bfr.build_leaf_metrics(
        ent, mp, value_cols=["arr", "seats"], on_duplicate="flag",
        exclude={"status": ["churned"]}, min_coverage=0.3)
    assert lm.set_index("leaf_id").arr.to_dict() == {"A": 300.3, "B": 300.3}
    c = cov.set_index("metric").loc["arr"]
    assert (c.mapped, c.unmapped, c.excluded, c.conflict) == \
        (600.6, 9.95, 50.05, 400.4)
    assert cov.attrs["conflicts"] == ["4"]


def test_bfr20_coverage_reconciles_to_the_cent_and_gates():
    ent, mp = _entities()
    _, cov = bfr.build_leaf_metrics(
        ent, mp, value_cols=["arr", "seats"], on_duplicate="flag",
        exclude=lambda e: e.status == "churned", min_coverage=0.0)
    for r in cov.to_dict("records"):
        parts = sum(_cents([r["mapped"], r["unmapped"], r["excluded"],
                            r["conflict"]]))
        assert parts == int(round(r["total"] * 100))
    assert cov.set_index("metric").loc["arr", "total"] == 1061.0
    with pytest.raises(bfr.BFRError, match="Coverage below"):
        bfr.build_leaf_metrics(ent, mp, value_cols=["arr"],
                               on_duplicate="flag", min_coverage=0.95)


# ---------------------------------------------------------------- BFR-27
def _curves(weights=(0.25, 0.3333333, 0.4166666)):
    return pd.DataFrame([
        dict(period=p, month=m, weight=w, curve_id="lin", curve_version="v3")
        for p, months in (("Q1", ["2030-01", "2030-02", "2030-03"]),
                          ("Q2", ["2030-04", "2030-05", "2030-06"]))
        for m, w in zip(months, weights)])


def test_bfr27_months_sum_exactly_to_periods_at_every_node():
    q, t = _quotas(target=1_000_000.01, periods=("Q1", "Q2"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ph = bfr.phase(q, _curves())                 # sums to 0.9999999
    assert len(ph) == len(q) * 3
    tot = ph.groupby(["period", "node_id"]).base_quota.apply(
        lambda s: sum(_cents(s)))
    own = q.set_index(["period", "node_id"]).base_quota
    assert (tot == (own * 100).round().astype(int)).all()
    for (per, mon, par), g in ph.groupby(["period", "month", "parent"]):
        me = ph[(ph.period == per) & (ph.month == mon)
                & (ph.node_id == par)].base_quota.iloc[0]
        assert sum(_cents(g.base_quota)) == int(round(me * 100))
    lv = ph[ph.is_leaf]
    assert set(lv.curve_id) == {"lin"} and set(lv.curve_version) == {"v3"}
    assert set(lv.curve_scope) == {"all"}
    assert lv.curve_norm_deviation.abs().max() < 1e-6
    assert ph.attrs["cascade_row_keys"] == ["region", "period", "month"]
    assert bfr.verify(ph, t, grain=["region", "period"]).attrs["ok"]


def test_bfr27_scoped_curves_most_specific_wins_and_deviation_reported():
    q, _ = _quotas(periods=("Q1",))
    lv = bfr.to_leaves(q)
    cv = _curves()
    cv = cv[cv.period == "Q1"].assign(team=None)
    special = cv.assign(team="T1", weight=[0.5, 0.3, 0.3], curve_id="t1")
    with pytest.warns(bfr.BFRWarning, match="normalised by more than"):
        ph = bfr.phase(lv, pd.concat([cv, special]), key_cols=["team"])
    t1 = ph[ph.team == "T1"]
    assert set(t1.curve_id) == {"t1"} and set(t1.curve_scope) == {"team=T1"}
    assert set(ph[ph.team == "T0"].curve_id) == {"lin"}
    assert round(t1.curve_norm_deviation.iloc[0], 6) == 0.1
    per_leaf = ph.groupby("leaf_id").amount.apply(lambda s: sum(_cents(s)))
    assert (per_leaf == (lv.set_index("leaf_id").amount * 100)
            .round().astype(int)).all()


def test_bfr27_validation_is_fail_closed():
    q, _ = _quotas(periods=("Q1", "Q2"))
    cv = _curves()
    with pytest.raises(bfr.BFRError, match="no curve"):
        bfr.phase(q, cv[cv.period == "Q1"])          # missing blocks
    with pytest.warns(bfr.BFRWarning, match="BLOCKED"):
        part = bfr.phase(q, cv[cv.period == "Q1"], on_missing="block")
    assert set(part.period) == {"Q1"} and len(part.attrs["blocked"])
    with pytest.raises(bfr.BFRError, match="negative"):
        bfr.phase(q, cv.assign(weight=[-0.1, 0.5, 0.6] * 2))
    with pytest.raises(bfr.BFRError, match="duplicate"):
        bfr.phase(q, pd.concat([cv, cv.iloc[:1]]))
    cal = pd.DataFrame({"period": ["Q1"] * 3 + ["Q2"] * 3,
                        "month": ["2030-01", "2030-02", "2030-03",
                                  "2030-04", "2030-05", "2030-06"]})
    assert len(bfr.phase(q, cv, calendar=cal)) == len(q) * 3
    with pytest.raises(bfr.BFRError, match="calendar"):
        bfr.phase(q, cv[cv.month != "2030-03"], calendar=cal)
    with pytest.raises(bfr.BFRError, match="not 1"):
        bfr.phase(q, cv, normalize=False)
    with pytest.raises(bfr.BFRError, match="sum to 0"):
        bfr.phase(q, cv.assign(weight=0.0))
