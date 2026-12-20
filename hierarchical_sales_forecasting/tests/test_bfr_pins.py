"""
v0.47.0 — the BFR batch, apply_pins surface.

  BFR-04 (#73)  on_overshoot="error" default; "report"; scale_approved_pins
  BFR-06 (#75)  absorb = siblings (netted) / nearest / pool / <level>
  BFR-07 (#76)  Lock envelopes in apply_pins
  BFR-13 (#82)  structured conflicts, collect mode, honest `feasible`
  BFR-18 (#87)  refs, duplicate detection, ledger, carry_forward
  BFR-22 (#91)  scope matching: types, nulls, empty matches
  BFR-25 (#94)  explain() on node frames
"""
import random
import warnings

import pandas as pd
import pytest

import b2b_revenue_forecasting as bfr
from b2b_revenue_forecasting import (Lock, MetricSpec, Pin, apply_pins,
                                     cascade_many)
from b2b_revenue_forecasting.pin_api import identity_gaps

KEYS = ["region", "q"]


def _quotas(quarters=(1, 2)):
    rows = []
    teams = {"T1": [("a", 100), ("b", 300), ("z1", 0), ("z2", 0)],
             "T2": [("c", 200), ("d", 400)],
             "T3": [("z3", 0), ("z4", 0)]}
    for team, reps in teams.items():
        for r, m in reps:
            rows.append(dict(region="R", team=team, rep=r, m=float(m)))
    t = pd.DataFrame([dict(region="R", q=q, tgt=1000.0) for q in quarters])
    q, _ = cascade_many(pd.DataFrame(rows), t, ["region"], "tgt",
                        ["region", "team", "rep"],
                        metrics=[MetricSpec("m", columns=["m"])])
    return q


def _q1(e):
    return e[e.q == 1].set_index("node_id").base_quota.to_dict()


ZERO_PINS = [Pin("z3", 50.0, scope={"q": 1}, ref="P-z3"),
             Pin("z4", 30.0, scope={"q": 1}, ref="P-z4")]


# ---------------------------------------------------------------- BFR-04
def test_bfr04_identity_break_raises_by_default():
    q = _quotas()
    with pytest.raises(bfr.PinConflictError) as ei:
        apply_pins(q, ZERO_PINS)          # leaves exceed their team (0)
    e = ei.value
    assert set(e.pins) == {"P-z3", "P-z4"}
    assert e.cell == {"region": "R", "q": 1}
    assert e.residual == 80.0


def test_bfr04_report_returns_the_unmodified_input():
    q = _quotas()
    with pytest.warns(bfr.IdentityBreakWarning, match="nothing was applied"):
        e, rep = apply_pins(q, ZERO_PINS, on_overshoot="report")
    assert e.base_quota.equals(q.base_quota)
    assert e.cascaded_quota.equals(q.cascaded_quota)
    assert rep.status.tolist() == ["conflict", "conflict"]
    assert not rep.applied.any() and not rep.feasible.any()
    assert identity_gaps(e, KEYS) == []


def test_bfr04_allow_is_deprecated_and_no_longer_breaks_frames():
    q = _quotas()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        e, _ = apply_pins(q, ZERO_PINS, on_overshoot="allow")
    assert any(issubclass(x.category, DeprecationWarning) for x in w)
    assert identity_gaps(e, KEYS) == []


def test_bfr04_scale_approved_pins_logs_requested_vs_effective():
    q = _quotas()
    over = [Pin("a", 400.0, scope={"q": 1}, ref="A"),
            Pin("b", 400.0, scope={"q": 1}, ref="B")]      # T1 holds 400
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e, rep = apply_pins(q, over, on_overshoot="scale_approved_pins")
    assert identity_gaps(e, KEYS) == []                    # never broken
    r = rep.set_index("ref")
    assert set(r.status) == {"scaled"}
    assert (r.requested_total == 400.0).all()
    assert (r.effective_total == 200.0).all()
    led = bfr.ledger(e)
    scaled = led[led.origin == "scale"].set_index("ref")
    assert scaled.loc["A", "before"] == 400.0
    assert scaled.loc["A", "after"] == 200.0
    with pytest.warns(DeprecationWarning, match="renamed"):
        apply_pins(q, [Pin("a", 120.0, scope={"q": 1})],
                   on_overshoot="scale_pins")


def test_bfr04_no_setting_returns_a_broken_frame():
    q = _quotas()
    tgt = pd.DataFrame({"region": ["R", "R"], "q": [1, 2],
                        "tgt": [1000.0, 1000.0]})
    for policy in ("report", "scale_approved_pins", "rebalance"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e, _ = apply_pins(q, ZERO_PINS, on_overshoot=policy)
        assert identity_gaps(e, KEYS) == [], policy
        assert bfr.verify(e, tgt, grain=KEYS).attrs["ok"], policy


# ---------------------------------------------------------------- BFR-06
def test_bfr06_nearest_equals_also_pinning_the_team_manually():
    q = _quotas()
    e, rep = apply_pins(q, ZERO_PINS, absorb="nearest")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        manual, _ = apply_pins(q, ZERO_PINS + [Pin("T3", 80.0,
                                                   scope={"q": 1})])
    assert e.base_quota.tolist() == manual.base_quota.tolist()
    v = _q1(e)
    assert v["T3"] == 80.0 and v["R"] == 1000.0
    assert (v["T1"], v["T2"]) == (368.0, 552.0)            # pro rata
    assert rep.status.tolist() == ["applied", "applied"]
    led = bfr.ledger(e)
    auto = led[led.origin == "auto_parent"]
    assert auto.node.tolist() == ["T3"] and auto.delta.tolist() == [80.0]
    assert set(led.origin) <= {"user", "absorb", "auto_parent", "auto_hold"}
    assert e[e.q == 2].base_quota.tolist() == q[q.q == 2].base_quota.tolist()


def test_bfr06_offsetting_pair_changes_nobody_else():
    q = _quotas()
    e, rep = apply_pins(q, [Pin("a", 150.0, scope={"q": 1}),
                            Pin("b", 250.0, scope={"q": 1})])
    v, v0 = _q1(e), _q1(q)
    assert (v["a"], v["b"]) == (150.0, 250.0)
    for n in v0:
        if n not in ("a", "b"):
            assert v[n] == v0[n]
    assert rep.feasible.all()
    # a fully specified partition whose deltas cancel (T3 is zero)
    e2, _ = apply_pins(q, [Pin("T1", 500.0, scope={"q": 1}),
                           Pin("T2", 500.0, scope={"q": 1})])
    assert (_q1(e2)["T1"], _q1(e2)["T2"], _q1(e2)["R"]) == \
        (500.0, 500.0, 1000.0)
    assert identity_gaps(e2, KEYS) == []


def test_bfr06_pool_and_level_absorption():
    q = _quotas()
    e, _ = apply_pins(q, [Pin("a", 200.0, scope={"q": 1})], absorb="pool")
    v = _q1(e)
    # +100 shed pro rata by b, c, d (900): everyone moves, root holds
    assert v["a"] == 200.0 and v["R"] == 1000.0
    assert (v["b"], v["c"], v["d"]) == (266.67, 177.78, 355.55)
    e2, _ = apply_pins(q, [Pin("a", 200.0, scope={"q": 1})], absorb="team")
    v2 = _q1(e2)
    assert (v2["a"], v2["b"], v2["T1"], v2["T2"]) == (200.0, 200.0, 400.0,
                                                      600.0)
    with pytest.raises(ValueError, match="level name"):
        apply_pins(q, [Pin("a", 200.0)], absorb="planet")


def test_bfr06_order_independent():
    q = _quotas()
    pins = [Pin("a", 180.0, scope={"q": 1}), Pin("T2", 500.0, scope={"q": 1}),
            Pin("z3", 10.0, scope={"q": 1}), Pin("d", 350.0, scope={"q": 1})]
    outs = set()
    for seed in range(6):
        pp = pins[:]
        random.Random(seed).shuffle(pp)
        e, _ = apply_pins(q, pp, absorb="nearest")
        outs.add(tuple(e.base_quota))
        assert identity_gaps(e, KEYS) == []
    assert len(outs) == 1


def test_bfr06_escalation_reaching_the_root_is_rejected():
    q = _quotas()
    with pytest.raises(bfr.PinConflictError, match="root") as ei:
        apply_pins(q, [Pin("a", 5000.0, scope={"q": 1}, ref="BIG")],
                   absorb="nearest")
    assert ei.value.pins == ["BIG"] and ei.value.residual == 4000.0
    with pytest.raises(bfr.PinConflictError):
        apply_pins(q, [Pin("a", 450.0, scope={"q": 1})], absorb="nearest",
                   max_absorb_level="team")
    e, _ = apply_pins(q, [Pin("a", 450.0, scope={"q": 1})], absorb="nearest")
    assert _q1(e)["T1"] == 450.0 and _q1(e)["T2"] == 550.0


# ---------------------------------------------------------------- BFR-07
def test_bfr07_children_editable_inside_a_locked_envelope():
    q = _quotas()
    lock = Lock("T1", grain=KEYS, ref="L-T1")
    before = q[q.node_id == "T1"].set_index("q").base_quota
    e, rep = apply_pins(q, [Pin("a", 250.0, scope={"q": 1}, ref="P-a")],
                        locks=[lock], absorb="nearest")
    after = e[e.node_id == "T1"].set_index("q").base_quota
    assert (after * 100).round().tolist() == (before * 100).round().tolist()
    assert (_q1(e)["a"], _q1(e)["b"]) == (250.0, 150.0)
    assert _q1(e)["T2"] == 600.0                    # nothing leaked out


def test_bfr07_conflict_names_the_lock_and_the_overlapping_pins():
    q = _quotas()
    lock = Lock("T1", grain=KEYS, ref="L-T1")
    with pytest.raises(bfr.PinConflictError) as ei:
        apply_pins(q, [Pin("a", 450.0, scope={"q": 1}, ref="P-a"),
                       Pin("c", 150.0, scope={"q": 1}, ref="P-unrelated")],
                   locks=[lock], absorb="nearest")
    e = ei.value
    assert e.locks == ["L-T1"] and e.pins == ["P-a"]
    assert "P-unrelated" not in e.pins              # right attribution
    assert e.cell == {"region": "R", "q": 1}


def test_bfr07_pin_on_a_locked_node_is_ignored_locked():
    q = _quotas()
    lock = Lock("T1", grain=KEYS, ref="L-T1")
    e, rep = apply_pins(q, [Pin("T1", 450.0, scope={"q": 1}, ref="P-T1")],
                        locks=[lock])
    assert rep.status.tolist() == ["ignored_locked"]
    assert e.base_quota.tolist() == q.base_quota.tolist()
    # a pin that AGREES with the envelope is simply applied
    e2, rep2 = apply_pins(q, [Pin("T1", 400.0, scope={"q": 1}),
                              Pin("a", 120.0, scope={"q": 1})],
                          locks=[lock])
    assert rep2.status.tolist() == ["applied", "applied"]
    assert (_q1(e2)["a"], _q1(e2)["b"]) == (120.0, 280.0)


def test_bfr07_explicit_vector_including_zero_tuples():
    q = _quotas()
    vec = pd.DataFrame({"region": ["R"], "q": [1], "amount": [430.0]})
    lock = Lock("T1", vector=vec, grain=KEYS, ref="L-vec")
    e, _ = apply_pins(q, [], locks=[lock], absorb="nearest")
    t1 = e[e.node_id == "T1"].set_index("q").base_quota
    assert t1[1] == 430.0
    assert t1[2] == 0.0             # tuple absent from the vector: locked 0
    assert identity_gaps(e, KEYS) == []
    stale = Lock("T9", grain=KEYS, ref="L-stale")
    with pytest.raises(bfr.EmptyScopeError, match="re-keyed") as ei:
        apply_pins(q, [], locks=[stale])
    assert ei.value.locks == ["L-stale"]


# ---------------------------------------------------------------- BFR-13
def test_bfr13_consistent_nested_pins_report_feasible():
    q = _quotas()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e, rep = apply_pins(q, [Pin("T1", 500.0, scope={"q": 1}),
                                Pin("a", 200.0, scope={"q": 1}),
                                Pin("b", 300.0, scope={"q": 1})])
    assert rep.feasible.all() and (rep.status == "applied").all()
    assert identity_gaps(e, KEYS) == []
    v = bfr.validate_pins(q, [Pin("T1", 500.0, scope={"q": 1}),
                              Pin("a", 200.0, scope={"q": 1}),
                              Pin("b", 300.0, scope={"q": 1})], by="pin")
    assert (v.status == "ok").all()


def test_bfr13_collect_gives_a_per_pin_status_table():
    q = _quotas()
    ok = Pin("c", 210.0, scope={"q": 2}, ref="FINE")
    e, table = apply_pins(q, ZERO_PINS + [ok], on_error="collect")
    assert e.base_quota.equals(q.base_quota)        # atomic: nothing applied
    t = table.set_index("pin_ref")
    assert t.loc["P-z3", "status"] == "conflict"
    assert t.loc["P-z3", "conflicts"] == ["P-z4"]
    assert t.loc["P-z3", "cell"] == {"region": "R", "q": 1}
    assert t.loc["P-z3", "residual"] == 80.0
    assert t.loc["FINE", "status"] == "not_applied"
    assert len(t.loc["P-z3", "hint"]) <= 360        # fits a cell
    v = bfr.validate_pins(q, ZERO_PINS + [ok], by="pin")
    assert list(v.columns[:6]) == ["pin_ref", "pin_node", "status", "cell",
                                   "residual", "conflicts"]
    assert v.set_index("pin_ref").loc["P-z4", "status"] == "conflict"


def test_bfr13_error_is_structured_and_message_is_bounded():
    q = _quotas()
    many = [Pin("z3", 50.0 + i, scope={"q": 1}, ref=f"R{i:04d}" * 6)
            for i in range(1)]
    with pytest.raises(ValueError) as ei:            # still a ValueError
        apply_pins(q, many)
    assert isinstance(ei.value, bfr.PinConflictError)
    assert len(str(ei.value)) < 1700
    assert isinstance(ei.value.candidate_absorbers, list)


# ---------------------------------------------------------------- BFR-18
def test_bfr18_duplicate_refs_raise_unless_allowed():
    q = _quotas()
    dup = [Pin("a", 110.0, scope={"q": 1}, ref="REQ-1"),
           Pin("c", 210.0, scope={"q": 1}, ref="REQ-1")]
    with pytest.raises(bfr.PinConflictError, match="Duplicate pin ref"):
        apply_pins(q, dup)
    e, rep = apply_pins(q, dup, allow_duplicate_refs=True)
    assert rep.ref.tolist() == ["REQ-1", "REQ-1"]


def test_bfr18_ledger_traces_every_change_and_nets_to_zero():
    q = _quotas()
    e, _ = apply_pins(q, [Pin("a", 160.0, scope={"q": 1}, ref="REQ-7",
                              meta={"approver": "id-42"}),
                          Pin("T2", 640.0, scope={"q": 2}, ref="REQ-8")],
                      absorb="nearest")
    led = bfr.ledger(e)
    leaf = led[led.is_leaf]
    assert leaf.ref.notna().all()                    # nothing untraceable
    assert set(leaf.origin) == {"user", "absorb"}
    net = leaf.groupby(KEYS).delta.sum().round(2)
    assert (net == 0).all()                          # per hard cell
    changed = e.index[(e.base_quota != q.base_quota) & e.is_leaf]
    assert set(e.loc[changed, "node_id"]) == set(leaf.node)
    assert set(leaf[leaf.origin == "user"].ref) == {"REQ-7", "REQ-8"}


def test_bfr18_lifecycle_withdrawn_and_carry_forward():
    q = _quotas()
    pins = [Pin("a", 110.0, scope={"q": 1}, ref="KEEP", base_version="v2"),
            Pin("c", 210.0, scope={"q": 1}, ref="GONE", base_version="v1",
                status="withdrawn"),
            Pin("d", 410.0, scope={"q": 1}, ref="FUTURE",
                base_version="v10")]
    kept, rep = bfr.carry_forward(pins, "v9")
    assert [p.ref for p in kept] == ["KEEP"]
    r = rep.set_index("ref")
    assert r.loc["GONE", "reason"] == "withdrawn"
    assert r.loc["FUTURE", "reason"] == "newer_than_base_version"
    same, _ = bfr.carry_forward(pins, "v2", policy="same_version_only")
    assert [p.ref for p in same] == ["KEEP"]
    e, rep2 = apply_pins(q, pins[:2])               # withdrawn is skipped
    assert rep2.set_index("ref").loc["GONE", "status"] == "withdrawn"
    assert _q1(e)["c"] == _q1(q)["c"]


# ---------------------------------------------------------------- BFR-22
def test_bfr22_string_and_number_scopes_match_the_same_rows():
    q = _quotas()
    a, _ = apply_pins(q, [Pin("a", 120.0, scope={"q": 1})])
    b, _ = apply_pins(q, [Pin("a", 120.0, scope={"q": "1"})])
    c, _ = apply_pins(q, [Pin("a", 120.0, scope={"q": "1.0"})])
    assert a.base_quota.tolist() == b.base_quota.tolist() \
        == c.base_quota.tolist()
    qs = q.assign(q=q.q.map({1: "Q3", 2: "2030"}))
    qs.attrs = dict(q.attrs)
    d, _ = apply_pins(qs, [Pin("a", 120.0, scope={"q": 2030})])
    assert d[d.q == "2030"].set_index("node_id").base_quota["a"] == 120.0
    e, _ = apply_pins(q, [Pin("a", 120.0, scope={"q": "x1"},
                              coerce={"q": lambda s: int(s[1:])})])
    assert e.base_quota.tolist() == a.base_quota.tolist()


def test_bfr22_empty_match_raises_with_the_pin_ref():
    q = _quotas()
    with pytest.raises(bfr.EmptyScopeError, match="matches no rows") as ei:
        apply_pins(q, [Pin("a", 120.0, scope={"q": 9}, ref="REQ-9")])
    assert ei.value.pins == ["REQ-9"]
    e, rep = apply_pins(q, [Pin("a", 120.0, scope={"q": 9}, ref="REQ-9",
                                on_empty="skip"),
                            Pin("c", 210.0, scope={"q": 1}, ref="OK")])
    r = rep.set_index("ref")
    assert r.loc["REQ-9", "status"] == "skipped"
    assert r.loc["OK", "status"] == "applied"


def test_bfr22_null_semantics_exact_vs_wildcard():
    q = _quotas()
    # exact (default): None matches NULL cells only -> here, nothing
    with pytest.raises(bfr.EmptyScopeError):
        apply_pins(q, [Pin("a", 240.0, scope={"q": None})])
    # wildcard: a blank cell means "all" -> both quarters, 240 total
    e, _ = apply_pins(q, [Pin("a", 240.0, scope={"q": None},
                              null="wildcard")])
    assert e[e.node_id == "a"].base_quota.tolist() == [120.0, 120.0]
    # exact null really matches nulls
    qn = q.copy()
    qn["tag"] = [None if i % 2 else "x" for i in range(len(qn))]
    qn.attrs = dict(q.attrs)
    from b2b_revenue_forecasting.pins import _scope_eq
    assert int(_scope_eq(qn["tag"], None).sum()) == int(qn.tag.isna().sum())
    assert int(_scope_eq(qn["q"], [1, "2"]).sum()) == len(qn)


# ---------------------------------------------------------------- BFR-25
def test_bfr25_explain_attributes_every_cent_on_unpinned_nodes():
    q = _quotas()
    lock = Lock("T1", grain=KEYS, ref="L-T1")
    e, _ = apply_pins(q, [Pin("a", 250.0, scope={"q": 1}, ref="REQ-1"),
                          Pin("c", 260.0, scope={"q": 1}, ref="REQ-2")],
                      locks=[lock], absorb="nearest")
    ex = bfr.explain(q, e)
    assert set(ex.columns) >= {"node", "scope", "baseline", "final",
                               "delta", "cause"}
    moved = e[(e.base_quota != q.base_quota)]
    for _, r in moved.iterrows():
        rows = ex[(ex.node == r.node_id) & (ex.q == r.q)]
        want = round(r.base_quota - q.loc[r.name, "base_quota"], 2)
        assert round(rows.delta.sum(), 2) == want
    b = ex[(ex.node == "b") & (ex.q == 1)]          # nobody pinned b
    assert b.cause.tolist() == ["absorb_from:REQ-1"]
    d = ex[(ex.node == "d") & (ex.q == 1)]
    assert d.cause.tolist() == ["absorb_from:REQ-2"]
    assert ex[ex.node == "a"].cause.tolist() == ["pin:REQ-1"]
    one = bfr.explain(q, e, node="b")
    assert set(one.node) == {"b"}
