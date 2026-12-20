"""
v0.47.0 — the BFR batch, cascade features.

  BFR-08 (#77)  leaf floors / committed reserves in cascade_many
  BFR-11 (#80)  cross-measure identities + shared weights
  BFR-12 (#81)  tiered weight fallback with per-row provenance
  BFR-15 (#84)  rounding stability vs a published reference
  BFR-19 (#88)  declarative pools
  BFR-21 (#90)  allocate_at="leaf"
  BFR-23 (#92)  per-group metric specs + returned shares
"""
import warnings

import numpy as np
import pandas as pd
import pytest

import b2b_revenue_forecasting as bfr
from b2b_revenue_forecasting import Identity, MetricSpec, cascade_many

BASE = [MetricSpec("base", columns=["base"])]


def _cents(s):
    return [int(round(v * 100)) for v in s]


# ---------------------------------------------------------------- BFR-08
def _floor_inputs():
    h = pd.DataFrame({"root": ["R"] * 3, "t": ["T1", "T2", "T3"],
                      "base": [100.0, 200.0, 100.0],
                      "committed": [0.0, 50.0, 300.0]})
    t = pd.DataFrame({"root": ["R"], "target": [1000.0]})
    return h, t


def test_bfr08_reserve_first_then_strength():
    h, t = _floor_inputs()
    q, _ = cascade_many(h, t, ["root"], "target", ["root", "t"],
                        metrics=BASE, floor_col="committed")
    v = q.set_index("node_id")
    # 650 left after 350 of floors, split 1:2:1
    assert v.base_quota.to_dict() == {"R": 1000.0, "T1": 162.5,
                                      "T2": 375.0, "T3": 462.5}
    assert (v.loc[["T2", "T3"], "base_quota"]
            >= v.loc[["T2", "T3"], "floor_amount"]).all()
    assert v.target.eq(1000.0).all()
    rep = q.attrs["floor_report"][0]
    assert rep["status"] == "applied" and rep["floors"] == 350.0
    assert bfr.verify(q, t, grain=["root"]).attrs["ok"]


def test_bfr08_floor_exceeds_target_policies():
    h, _ = _floor_inputs()
    small = pd.DataFrame({"root": ["R"], "target": [300.0]})
    with pytest.raises(bfr.FloorError, match="exceed"):
        cascade_many(h, small, ["root"], "target", ["root", "t"],
                     metrics=BASE, floor_col="committed")
    q, _ = cascade_many(h, small, ["root"], "target", ["root", "t"],
                        metrics=BASE, floor_col="committed",
                        on_floor_exceeds_target="scale")
    assert sum(_cents(q[q.is_leaf].base_quota)) == 30000
    r = q.attrs["floor_report"][0]
    assert r["status"] == "floors_scaled" and r["floor_shortfall"] == 50.0
    q2, _ = cascade_many(h, small, ["root"], "target", ["root", "t"],
                         metrics=BASE, floor_col="committed",
                         on_floor_exceeds_target="report")
    assert q2.attrs["floor_report"][0]["status"] == \
        "floors_skipped_exceed_target"
    assert q2[q2.is_leaf].base_quota.tolist() == [75.0, 150.0, 75.0]


def test_bfr08_unmatched_floors_are_an_error_never_dropped():
    h, t = _floor_inputs()
    h = h.drop(columns="committed")
    ghost = pd.DataFrame({"t": ["T9"], "committed": [5.0]})
    with pytest.raises(bfr.FloorError, match="do not exist") as ei:
        cascade_many(h, t, ["root"], "target", ["root", "t"], metrics=BASE,
                     floor_col="committed", floors=ghost)
    assert ei.value.rows[0]["t"] == "T9"
    # a floor for a cascade that has no target row
    t2 = pd.DataFrame({"root": ["R"], "q": [1], "target": [1000.0]})
    orphan = pd.DataFrame({"t": ["T1"], "q": [2], "committed": [5.0]})
    with pytest.raises(bfr.FloorError, match="match no cascade"):
        cascade_many(h, t2, ["root"], "target", ["root", "t"], metrics=BASE,
                     floor_col="committed", floors=orphan)


# ---------------------------------------------------------------- BFR-11
RENEWAL = Identity("Renewal", ["Base", "Churn", "Contraction",
                               "EarlyRenewal"], "component")


def _bridge(total=445000.00):
    h = pd.DataFrame({"root": ["R"] * 2, "t": ["A", "B"],
                      "base": [75.0, 25.0]})
    comp = pd.DataFrame({
        "root": ["R"] * 5,
        "component": ["Base", "Churn", "Contraction", "EarlyRenewal",
                      "Renewal"],
        "target": [500000.25, -40000.10, -20000.15, 5000.00, total]})
    return h, comp


def test_bfr11_issue_example_bridge_holds_per_leaf_to_the_cent():
    h, comp = _bridge()
    q, _ = cascade_many(h, comp, ["root"], "target", ["root", "t"],
                        metrics=BASE, sign_policy="signed",
                        identities=[RENEWAL],
                        shared_weights_across=["component"])
    p = q.pivot(index="node_id", columns="component", values="base_quota")
    parts = ["Base", "Churn", "Contraction", "EarlyRenewal"]
    for node in ("R", "A", "B"):
        assert sum(_cents(p.loc[node, parts])) == \
            int(round(p.loc[node, "Renewal"] * 100))
    assert p.loc["R", "Renewal"] == 445000.00
    assert p.loc["A", "Renewal"] + p.loc["B", "Renewal"] == 445000.00
    assert bfr.verify(q, identities=[RENEWAL]).attrs["ok"]
    assert q.attrs["identity_report"][0]["status"] == "ok"
    # shared_weights_across -> one share vector for every component
    sh = q[q.is_leaf & (q.component != "Renewal")].pivot(
        index="node_id", columns="component", values="share_of_pool")
    assert (sh.nunique(axis=1) == 1).all()


def test_bfr11_source_bridge_gap_is_reported_not_hidden():
    h, comp = _bridge(total=445100.00)
    with pytest.warns(bfr.IdentityBreakWarning, match="do not bridge"):
        q, _ = cascade_many(h, comp, ["root"], "target", ["root", "t"],
                            metrics=BASE, sign_policy="signed",
                            identities=[RENEWAL])
    rep = q.attrs["identity_report"][0]
    assert rep["status"] == "bridge_gap" and rep["gap"] == 100.0
    assert "Renewal__bridge_gap" in set(q.component)
    root = q[q.parent.isna()].set_index("component").base_quota
    assert root["Renewal"] == 445100.00             # source total honoured
    assert root["Renewal__bridge_gap"] == 100.0
    assert bfr.verify(q, identities=[RENEWAL]).attrs["ok"]


def test_bfr11_check_and_constrain_modes():
    h, comp = _bridge()
    h = h.assign(base=[1.0, 2.0])                    # thirds: cents drift
    chk = Identity("Renewal", RENEWAL.components, "component", mode="check")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        q, _ = cascade_many(h, comp, ["root"], "target", ["root", "t"],
                            metrics=BASE, sign_policy="signed",
                            identities=[chk])
    gaps = [r for r in q.attrs["identity_report"] if r["kind"] == "node"]
    if gaps:
        assert any(issubclass(x.category, bfr.IdentityBreakWarning)
                   for x in w)
        assert not bfr.verify(q, identities=[chk]).attrs["ok"]
    con = Identity("Renewal", RENEWAL.components, "component",
                   mode="constrain")
    q2, _ = cascade_many(h, comp, ["root"], "target", ["root", "t"],
                         metrics=BASE, sign_policy="signed",
                         identities=[con])
    assert bfr.verify(q2, identities=[con]).attrs["ok"]
    assert bfr.verify(q2, comp, grain=["root", "component"]).attrs["ok"]


# ---------------------------------------------------------------- BFR-12
def _sparse():
    rows = []
    for i, alt in enumerate([5.0, 15.0, 30.0]):
        for p in ("A", "B"):
            for per in ("Q1", "Q2"):
                m = 0.0 if p == "B" or per == "Q2" else (i + 1) * 10.0
                rows.append(dict(root="R", t=f"t{i}", product=p, period=per,
                                 m=m, alt=alt, none=0.0))
    h = pd.DataFrame(rows)
    t = pd.DataFrame([dict(root="R", product=p, period=per, target=600.0)
                      for p in ("A", "B") for per in ("Q1", "Q2")])
    return h, t


def test_bfr12_ladder_coarser_grain_then_alt_metric_then_equal():
    h, t = _sparse()
    q, _ = cascade_many(
        h, t, ["root", "product", "period"], "target", ["root", "t"],
        metrics=[MetricSpec("m", columns=["m"])],
        weight_fallback=[["product"], MetricSpec("alt", columns=["alt"]),
                         "equal"])
    lv = q[q.is_leaf].set_index(["product", "period", "node_id"])
    # A/Q1: primary.  A/Q2: same metric at the coarser (product) grain.
    assert lv.loc[("A", "Q1"), "base_quota"].tolist() == [100., 200., 300.]
    assert set(lv.loc[("A", "Q1"), "weight_source"]) == {"primary"}
    assert lv.loc[("A", "Q2"), "base_quota"].tolist() == [100., 200., 300.]
    assert set(lv.loc[("A", "Q2"), "weight_tier"]) == {1}
    assert set(lv.loc[("A", "Q2"), "weight_source"]) == {"grain:product"}
    # B: no signal at any grain of m -> the alternative metric
    assert lv.loc[("B", "Q1"), "base_quota"].tolist() == [60., 180., 360.]
    assert set(lv.loc[("B", "Q1"), "weight_source"]) == {"alt"}
    assert set(lv.loc[("B", "Q1"), "allocation_reason"]) == \
        {"metric_fallback"}
    # nothing dropped, every row has provenance
    assert q.attrs["routing_summary"]["balanced"]
    assert lv.weight_tier.notna().all() and lv.weight_value.notna().all()
    assert bfr.verify(q, t, grain=["root", "product", "period"]).attrs["ok"]


def test_bfr12_exhausted_ladder_ends_in_recorded_equal_split():
    h, t = _sparse()
    q, _ = cascade_many(
        h, t[t["product"] == "B"], ["root", "product", "period"], "target",
        ["root", "t"], metrics=[MetricSpec("m", columns=["m"])],
        weight_fallback=[MetricSpec("none", columns=["none"]), "equal"],
        fallback_scope="siblings")
    lv = q[q.is_leaf]
    assert set(lv.weight_source) == {"equal"}
    assert set(lv.allocation_reason) == {"equal_fallback"}
    assert lv.base_quota.tolist() == [200.0] * 6


# ---------------------------------------------------------------- BFR-15
def test_bfr15_published_cents_survive_an_unrelated_rerun():
    h = pd.DataFrame({"root": ["R"] * 7, "t": list("abcdefg"),
                      "base": [1.0] * 7})
    t = pd.DataFrame({"root": ["R"], "target": [100.0]})
    q0, _ = cascade_many(h, t, ["root"], "target", ["root", "t"],
                         metrics=BASE)
    pub = q0.copy()        # a published version with a DIFFERENT tie-break
    pub.loc[pub.node_id.isin(["a", "b"]), "base_quota"] = 14.28
    pub.loc[pub.node_id.isin(["f", "g"]), "base_quota"] = 14.29
    pub["cascaded_quota"] = pub["base_quota"]
    assert q0.base_quota.tolist() != pub.base_quota.tolist()
    q1, _ = cascade_many(h, t, ["root"], "target", ["root", "t"],
                         metrics=BASE, reference=pub)
    assert q1.base_quota.tolist() == pub.base_quota.tolist()
    assert q1.attrs["reference_report"] == []
    q2, _ = cascade_many(h, t, ["root"], "target", ["root", "t"],
                         metrics=BASE, reference=pub, keep_unaffected=False)
    assert q2.base_quota.tolist() == q0.base_quota.tolist()


def test_bfr15_only_affected_leaves_change_and_each_has_a_cause():
    rows = [dict(root="R", team=f"T{k}", t=f"t{k}{i}", base=float(i + 1))
            for k in range(3) for i in range(3)]
    h = pd.DataFrame(rows)
    t = pd.DataFrame({"root": ["R"], "target": [1000.0]})
    pub, _ = cascade_many(h, t, ["root"], "target", ["root", "team", "t"],
                          metrics=BASE, tie_break="largest_value")
    h2 = h.copy()                      # one leaf's weight changes in team T0
    h2.loc[h2.t == "t00", "base"] = 1.5
    new, _ = cascade_many(h2, t, ["root"], "target", ["root", "team", "t"],
                          metrics=BASE, reference=pub)
    rep = pd.DataFrame(new.attrs["reference_report"])
    assert len(rep) and rep.cause.isin(
        ["allocation_changed", "rounding_residual"]).all()
    changed = set(rep.node_id)
    old = pub.set_index("node_id").base_quota
    cur = new.set_index("node_id").base_quota
    assert {n for n in old.index if old[n] != cur[n]} == changed
    assert bfr.verify(new, t, grain=["root"]).attrs["ok"]


# ---------------------------------------------------------------- BFR-19
def _pool_inputs():
    h = pd.DataFrame([
        dict(root="R", seg="EMEA", t="e1", base=10.0),
        dict(root="R", seg="EMEA", t="e2", base=30.0),
        dict(root="R", seg="EMEA", t="fr1", base=60.0),
        dict(root="R", seg="FR", t="fr1", base=1.0),
        dict(root="R", seg="APAC", t="a1", base=5.0),
        dict(root="R", seg="APAC", t="a2", base=5.0)])
    t = pd.DataFrame([dict(seg="Europe", target=1000.0),
                      dict(seg="FR", target=200.0),
                      dict(seg="APJ", target=300.0),
                      dict(seg="LATAM", target=50.0),
                      dict(seg="MEA", target=70.0)])
    return h, t


def test_bfr19_remap_exclusive_excluded_pending_empty():
    h, t = _pool_inputs()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        q, _, dropped = cascade_many(
            h, t, ["seg"], "target", ["root", "t"], metrics=BASE,
            pool_map={"seg": {"Europe": "EMEA", "APJ": "APAC", "MEA": None}},
            exclusive_pools=["FR"], excluded={"t": ["a2"]},
            return_dropped=True)
    lv = q[q.is_leaf].set_index(["seg", "node_id"])
    # exclusive pool: fr1 receives ONLY the FR target
    assert ("EMEA", "fr1") not in lv.index
    assert lv.loc[("FR", "fr1"), "base_quota"] == 200.0
    assert lv.loc[("EMEA", "e1"), "base_quota"] == 250.0
    assert lv.loc[("EMEA", "e2"), "base_quota"] == 750.0
    # excluded leaf stays at exactly 0, and says why
    assert lv.loc[("APAC", "a2"), "base_quota"] == 0.0
    assert lv.loc[("APAC", "a2"), "allocation_reason"] == "excluded"
    assert lv.loc[("APAC", "a1"), "base_quota"] == 300.0
    # audit trail for the remap
    assert set(q.loc[q.seg == "EMEA", "seg__source"]) == {"Europe"}
    # pending rule: blocked and reported, not guessed
    blocked = q.attrs["blocked_targets"]
    assert len(blocked) == 1 and blocked[0]["reason"] == "pending_rule"
    assert blocked[0]["target"] == 70.0
    assert any("BLOCKED" in str(x.message) for x in w)
    # empty pool: reported with its amount
    assert dropped["seg"].tolist() == ["LATAM"]
    assert dropped["target"].tolist() == [50.0]
    s = q.attrs["routing_summary"]
    assert s == {"input": 1620.0, "allocated": 1500.0, "blocked": 70.0,
                 "dropped": 50.0, "balanced": True}
    assert bfr.verify(q, excluded={"node_id": ["a2"]}).attrs["ok"]


def test_bfr19_pending_error_mode_and_callable_pool_map():
    h, t = _pool_inputs()
    with pytest.raises(ValueError, match="PENDING"):
        cascade_many(h, t, ["seg"], "target", ["root", "t"], metrics=BASE,
                     pool_map={"seg": {"MEA": None}}, pending="error")
    hp = h.rename(columns={"seg": "pool_id"})
    names = {"Europe": "EMEA", "FR": "FR", "APJ": "APAC"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q, _ = cascade_many(
            hp, t, [], "target", ["root", "t"], metrics=BASE,
            pool_map=lambda row: names.get(row["seg"]))
    assert set(q.pool_id) == {"EMEA", "FR", "APAC"}
    assert len(q.attrs["blocked_targets"]) == 2      # LATAM, MEA: no rule
    assert q.attrs["routing_summary"]["balanced"]


# ---------------------------------------------------------------- BFR-21
def test_bfr21_leaf_allocation_equals_top_down_and_ties_exactly():
    rows = [dict(r="R", team=f"T{k}", leaf=f"l{k}{i}",
                 base=float(3 * k + i + 1))
            for k in range(4) for i in range(5)]
    h = pd.DataFrame(rows)
    t = pd.DataFrame({"r": ["R"], "target": [1_000_000.07]})
    a, _ = cascade_many(h, t, ["r"], "target", ["r", "team", "leaf"],
                        metrics=BASE, allocate_at="leaf")
    b, _ = cascade_many(h, t, ["r"], "target", ["r", "team", "leaf"],
                        metrics=BASE)
    own = a.set_index("node_id").base_quota
    for p, g in a.groupby("parent"):
        assert sum(_cents(g.base_quota)) == int(round(own[p] * 100))
    assert own["R"] == 1_000_000.07
    diff = (a.set_index("node_id").base_quota
            - b.set_index("node_id").base_quota).abs()
    assert diff.max() <= 0.011                       # rounding only
    lv, _ = cascade_many(h, t, ["r"], "target", ["r", "team", "leaf"],
                         metrics=BASE, allocate_at="leaf",
                         rollup_levels=["r"])
    assert set(lv.level) == {"r", "leaf"}
    with pytest.raises(ValueError, match="hedge_multiplier=1.0"):
        cascade_many(h, t, ["r"], "target", ["r", "team", "leaf"],
                     metrics=BASE, allocate_at="leaf", hedge_multiplier=1.1,
                     on_error="raise")


# ---------------------------------------------------------------- BFR-23
def test_bfr23_mixed_drivers_in_one_call_with_exact_shares():
    h = pd.DataFrame([dict(root="R", t=f"t{i}", motion=mo, A=a, B=b, C=c)
                      for i, (a, b, c) in enumerate([(1, 5, 1), (3, 1, 1),
                                                     (6, 4, 8)])
                      for mo in ("new", "renew")])
    t = pd.DataFrame([dict(root="R", motion="new", target=1000.0),
                      dict(root="R", motion="renew", target=1000.0)])
    q, w = cascade_many(
        h, t, ["root", "motion"], "target", ["root", "t"],
        metrics_by_group={
            ("R", "new"): [MetricSpec("A", columns=["A"])],
            (None, "renew"): [MetricSpec("B", columns=["B"], weight=0.75),
                              MetricSpec("C", columns=["C"], weight=0.25)]})
    lv = q[q.is_leaf].set_index(["motion", "node_id"])
    assert lv.loc["new", "base_quota"].tolist() == [100.0, 300.0, 600.0]
    # blend: .75*(5,1,4)/10 + .25*(1,1,8)/10
    assert lv.loc["renew", "base_quota"].tolist() == [400.0, 100.0, 500.0]
    assert np.allclose(lv.share_of_pool * lv.target, lv.base_quota)
    assert np.allclose(q.groupby(["motion", "parent"])
                       .share_of_parent.sum(), 1.0)
    assert set(w[w.motion == "renew"].metric) == {"B", "C"}
    with pytest.raises(ValueError, match="not both"):
        cascade_many(h, t, ["root", "motion"], "target", ["root", "t"],
                     metrics=lambda g: None, metrics_by_group={})


def test_empty_group_keys_explains_the_single_tree_pattern():
    reps = pd.DataFrame(
        [("Global", "AMER", "r1", 9.0), ("Global", "AMER", "r2", 6.0),
         ("Global", "EMEA", "r3", 5.0)],
        columns=["company", "region", "rep", "m"])
    spec = [bfr.MetricSpec("m", columns=["m"])]
    with pytest.raises(ValueError, match=r"group_keys=\['company'\]"):
        bfr.cascade_many(reps, pd.DataFrame({"target": [100.0]}),
                         group_keys=[], target_col="target",
                         taxonomy=["company", "region", "rep"], metrics=spec)
    # the pattern the message recommends, and a bare string for one key
    tg = pd.DataFrame({"company": ["Global"], "target": [100.0]})
    q, _ = bfr.cascade_many(reps, tg, group_keys="company",
                            target_col="target",
                            taxonomy=["company", "region", "rep"],
                            metrics=spec)
    leaves = q[q["is_leaf"]].set_index("node_id")["base_quota"]
    assert leaves.to_dict() == {"r1": 45.0, "r2": 30.0, "r3": 25.0}
