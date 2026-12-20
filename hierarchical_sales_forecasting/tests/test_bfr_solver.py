"""
v0.47.0 — the BFR batch, joint solver (needs the [solver] extra: SciPy).

  BFR-05 (#74)  solve_pins over a hard-conservation grain
  BFR-07 (#76)  locks in the solver
  BFR-08 (#77)  floors with a constraint-priority policy
  BFR-09 (#78)  bounded, audited cent-tolerance reconciliation
  BFR-13 (#82)  minimal conflict sets
  BFR-15 (#84)  min_changes_vs_reference
  BFR-24 (#93)  suggest_tie_out
  BFR-26 (#95)  decomposition, time limits, warm start
"""
import random
import time
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy", reason="solve_pins needs the [solver] extra")

import b2b_revenue_forecasting as bfr                      # noqa: E402
from b2b_revenue_forecasting import Lock, Pin              # noqa: E402
from b2b_revenue_forecasting import solve_pins, suggest_tie_out  # noqa: E402

HK = ["region", "product"]


def _leaves():
    rows = []
    for prod in ("A", "B"):
        for seg, sub, team, leaf, amt in [
                ("ENT", "N", "t1", "l1", 100), ("ENT", "N", "t1", "l2", 200),
                ("ENT", "S", "t2", "l3", 300), ("MM", "N", "t3", "l4", 150),
                ("MM", "S", "t4", "l5", 250), ("MM", "S", "t4", "l6", 0)]:
            rows.append(dict(region="EMEA", product=prod, segment=seg,
                             sub=sub, team=team, leaf=leaf,
                             amount=float(amt),
                             committed=50.0 if leaf == "l4" else 0.0))
    return pd.DataFrame(rows)


def _a(df):
    return df[df["product"] == "A"].set_index("leaf").amount


def _cell_cents(df):
    return df.groupby(HK).amount.apply(
        lambda s: int(round(s.sum() * 100))).tolist()


OVERLAP = [Pin("ENT", 650.0, scope={"product": "A"}, ref="seg"),
           Pin("N", 500.0, scope={"product": "A"}, ref="sub"),
           Pin("t4", 200.0, scope={"product": "A"}, ref="team")]


# ---------------------------------------------------------------- BFR-05
def test_bfr05_overlapping_soft_splits_solve_jointly():
    L = _leaves()
    out, rep = solve_pins(L, HK, OVERLAP)
    a = out[out["product"] == "A"]
    assert a[a.segment == "ENT"].amount.sum() == 650.0
    assert a[a["sub"] == "N"].amount.sum() == 500.0
    assert a[a.team == "t4"].amount.sum() == 200.0
    assert _cell_cents(out) == _cell_cents(L)        # hard cells conserved
    assert rep.ok and rep.status.tolist() == ["solved", "unchanged"]
    p = rep.pins.set_index("pin_ref")
    assert (p.requested == p.effective).all()        # approved: never scaled
    assert (out[out["product"] == "B"].amount.values
            == L[L["product"] == "B"].amount.values).all()


def test_bfr05_pin_order_does_not_matter():
    L = _leaves()
    seen = set()
    for seed in range(5):
        pp = OVERLAP[:]
        random.Random(seed).shuffle(pp)
        out, _ = solve_pins(L, HK, pp)
        seen.add(tuple(out.amount))
    assert len(seen) == 1


def test_bfr05_infeasible_cell_fails_atomically_and_names_the_pins():
    L = _leaves()
    bad = [Pin("N", 700.0, scope={"product": "A"}, ref="n"),
           Pin("S", 700.0, scope={"product": "A"}, ref="s"),
           Pin("t1", 310.0, scope={"product": "B"}, ref="fine")]
    with pytest.warns(bfr.BFRWarning, match="could not be solved"):
        out, rep = solve_pins(L, HK, bad)
    r = rep.set_index("product")
    assert r.loc["A", "status"] == "infeasible"
    assert r.loc["A", "conflict_pins"] == ["n", "s"]
    assert r.loc["A", "residual"] == 400.0           # 1400 into a 1000 cell
    assert (_a(out) == _a(L)).all()                  # atomic: untouched
    assert r.loc["B", "status"] == "solved" and not rep.ok
    assert out[(out["product"] == "B") & (out.team == "t1")] \
        .amount.sum() == 310.0
    with pytest.raises(bfr.PinConflictError) as ei:
        solve_pins(L, HK, bad, fallback="global")
    assert ei.value.pins == ["n", "s"]
    assert ei.value.cell == {"region": "EMEA", "product": "A"}


def test_bfr05_moves_are_minimal_and_spread_proportionally():
    L = _leaves()
    out, rep = solve_pins(L, HK, [Pin("l1", 150.0, scope={"product": "A"},
                                      ref="p")])
    a = _a(out)
    assert a["l1"] == 150.0 and a["l6"] == 0.0       # zero stays zero
    moved = (a - _a(L)).abs().sum()
    assert round(moved, 2) == 100.0                  # minimum movement
    shed = (_a(L) - a).drop("l1")
    assert (shed[["l2", "l3", "l4", "l5"]] > 0).all()   # not one victim
    for obj in ("min_relative_deviation", "proportional"):
        o2, r2 = solve_pins(L, HK, [Pin("l1", 150.0, scope={"product": "A"})],
                            objective=obj)
        assert _cell_cents(o2) == _cell_cents(L) and r2.ok


def test_bfr05_solver_is_an_optional_extra():
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    setup = open(os.path.join(here, "setup.py"), encoding="utf-8").read()
    assert "'solver': ['scipy" in setup
    install = setup.split("install_requires")[1].split("]")[0]
    assert "scipy" not in install


# ---------------------------------------------------------------- BFR-07
def test_bfr07_lock_envelope_holds_while_children_move():
    L = _leaves()
    lock = Lock("ENT", grain=["product"], ref="L-ENT")
    out, rep = solve_pins(L, HK, [Pin("l1", 150.0, scope={"product": "A"},
                                      ref="p1")], locks=[lock])
    a = out[out["product"] == "A"]
    assert a[a.segment == "ENT"].amount.sum() == 600.0     # envelope
    assert a[a.segment == "MM"].amount.tolist() == [150.0, 250.0, 0.0]
    causes = rep.ledger.set_index("leaf").cause.to_dict()
    assert causes["l1"] == "pin:p1"
    assert causes["l2"] == causes["l3"] == "absorb_from:p1"


def test_bfr07_lock_conflicts_and_ignored_locked():
    L = _leaves()
    lock = Lock("ENT", grain=["product"], ref="L-ENT")
    _, rep = solve_pins(L, HK, [Pin("ENT", 700.0, scope={"product": "A"},
                                    ref="pe")], locks=[lock])
    assert rep.pins.status.tolist() == ["ignored_locked"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, rep = solve_pins(
            L, HK, [Pin("t1", 250.0, scope={"product": "A"}, ref="pa"),
                    Pin("t2", 400.0, scope={"product": "A"}, ref="pb"),
                    Pin("l5", 240.0, scope={"product": "A"}, ref="other")],
            locks=[lock])
    r = rep.set_index("product").loc["A"]
    assert r.status == "infeasible"
    assert r.conflict_locks == ["L-ENT"]
    assert r.conflict_pins == ["pa", "pb"]           # not the unrelated pin
    vec = pd.DataFrame({"product": ["A"], "amount": [640.0]})
    out, rep = solve_pins(L, HK, [], locks=[Lock("ENT", vector=vec,
                                                 grain=["product"],
                                                 ref="L-vec")])
    assert out[(out["product"] == "A") & (out.segment == "ENT")] \
        .amount.sum() == 640.0
    assert bfr.verify(out, locks=[Lock("ENT", vector=vec, grain=["product"],
                                       ref="L-vec")]).attrs["ok"]


# ---------------------------------------------------------------- BFR-08
def test_bfr08_floors_hold_and_pin_below_floor_raises_with_both_refs():
    L = _leaves()
    out, rep = solve_pins(L, HK, [Pin("MM", 60.0, scope={"product": "A"},
                                      ref="mm")], floors_col="committed")
    a = _a(out)
    assert a["l4"] >= 50.0 and a[["l4", "l5", "l6"]].sum() == 60.0
    assert bfr.verify(out, floors="committed").attrs["ok"]
    with pytest.raises(bfr.PinConflictError) as ei:
        solve_pins(L, HK, [Pin("l4", 20.0, scope={"product": "A"},
                               ref="low")], floors_col="committed")
    assert ei.value.pins == ["low"] and ei.value.floors == ["committed"]
    out, rep = solve_pins(L, HK, [Pin("l4", 20.0, scope={"product": "A"},
                                      ref="low")], floors_col="committed",
                          floor_exceptions=["low"])
    f = rep.floors.iloc[0]
    assert _a(out)["l4"] == 20.0
    assert f.floor_shortfall == 30.0 and "low" in f.yielded_to


def test_bfr08_locks_win_over_floors_and_the_yield_is_reported():
    L = _leaves()
    L.loc[L.leaf == "l4", "committed"] = 0.0
    L.loc[L.leaf.isin(["l1", "l2"]), "committed"] = [90.0, 190.0] * 2
    vec = pd.DataFrame({"product": ["A", "B"], "amount": [200.0, 300.0]})
    lock = Lock("t1", vector=vec, grain=["product"], ref="L-t1")
    out, rep = solve_pins(L, HK, [], locks=[lock], floors_col="committed")
    assert _a(out)[["l1", "l2"]].sum() == 200.0      # the lock holds
    f = rep.floors
    assert len(f) and set(f.yielded_to) == {"lock"}
    assert round(f.floor_shortfall.sum(), 2) == 80.0  # 280 of floors in 200
    assert rep.ok


# ---------------------------------------------------------------- BFR-09
NESTED = [Pin("ENT", 600.01, scope={"product": "A"}, ref="par"),
          Pin("t1", 300.0, scope={"product": "A"}, ref="c1"),
          Pin("t2", 300.0, scope={"product": "A"}, ref="c2")]


def test_bfr09_one_cent_gap_no_longer_rejects_the_batch():
    L = _leaves()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, strict = solve_pins(L, HK, NESTED)        # exact: infeasible
    assert strict.set_index("product").loc["A", "status"] == "infeasible"
    out, rep = solve_pins(L, HK, NESTED, rounding_policy="min_correction")
    assert rep.ok
    rec = rep.reconciliations
    assert len(rec) == 1                             # minimal correction
    assert round(rec.delta.abs().sum(), 2) == 0.01
    assert set(rec.columns) == {"pin_ref", "requested", "effective",
                                "delta", "policy"}
    assert _cell_cents(out) == _cell_cents(L)        # hard cells untouched


def test_bfr09_tolerance_is_per_pin_and_locks_never_relax():
    L = _leaves()
    pins = [Pin("ENT", 600.01, scope={"product": "A"}, ref="par",
                tolerance=0.02),
            Pin("t1", 300.0, scope={"product": "A"}, ref="c1"),
            Pin("t2", 300.0, scope={"product": "A"}, ref="c2")]
    out, rep = solve_pins(L, HK, pins)               # only `par` may move
    assert rep.ok
    assert rep.reconciliations.pin_ref.tolist() == ["par"]
    assert bfr.verify(out, pins=pins).attrs["ok"]
    lock = Lock("ENT", vector=pd.DataFrame({"product": ["A"],
                                            "amount": [600.01]}),
                grain=["product"], ref="L")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, rep = solve_pins(L, HK, pins[1:], locks=[lock],
                            rounding_policy="min_correction",
                            max_correction_per_pin=0.0)
    assert not rep.ok                                # nothing to give


def test_bfr09_local_fallback_and_consistent_sets_are_fixed():
    L = _leaves()
    good = [Pin("ENT", 620.0, scope={"product": "B"}, ref="gp"),
            Pin("t1", 310.0, scope={"product": "B"}, ref="g1"),
            Pin("t2", 310.0, scope={"product": "B"}, ref="g2")]
    bad = [Pin("N", 900.0, scope={"product": "A"}, ref="x"),
           Pin("S", 900.0, scope={"product": "A"}, ref="y")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out, rep = solve_pins(L, HK, good + bad,
                              rounding_policy="min_correction")
    r = rep.set_index("product")
    assert r.loc["A", "status"] == "infeasible"      # fails alone
    assert r.loc["B", "status"] == "solved"          # the other still runs
    b = out[out["product"] == "B"]
    assert b[b.team == "t1"].amount.sum() == 310.0
    assert b[b.segment == "ENT"].amount.sum() == 620.0
    assert not len(rep.reconciliations)              # consistent: untouched


# ---------------------------------------------------------------- BFR-15
def test_bfr15_solver_keeps_published_cents_for_unaffected_cells():
    L = _leaves()
    p1 = [Pin("l1", 133.33, scope={"product": "A"}, ref="x")]
    published, _ = solve_pins(L, HK, p1)
    p2 = p1 + [Pin("l5", 260.0, scope={"product": "B"}, ref="y")]
    out, rep = solve_pins(L, HK, p2, reference=published,
                          objective="min_changes_vs_reference")
    assert (_a(out) == _a(published)).all()          # A: byte-stable
    changed = out[out.amount != published.amount]
    assert set(changed["product"]) == {"B"}
    assert len(rep.ledger) and rep.ledger.cause.notna().all()
    with pytest.raises(ValueError, match="needs reference"):
        solve_pins(L, HK, p2, objective="min_changes_vs_reference")


# ---------------------------------------------------------------- BFR-24
def test_bfr24_tie_out_pro_rata_and_min_abs():
    L = _leaves()
    bad = [Pin("N", 700.0, scope={"product": "A"}, ref="n"),
           Pin("S", 700.0, scope={"product": "A"}, ref="s"),
           Pin("t1", 310.0, scope={"product": "B"}, ref="fine")]
    s = suggest_tie_out(L, bad, hard_keys=HK).set_index("pin_ref")
    assert list(s.columns) == ["requested", "suggested", "delta", "reason"]
    assert (s.loc[["n", "s"], "suggested"] == 500.0).all()   # exact pro rata
    assert s.loc["fine", "delta"] == 0.0
    fixed = [p.replace(total=float(s.loc[p.ref, "suggested"])) for p in bad]
    out, rep = solve_pins(L, HK, fixed)
    assert rep.ok                                    # the suggestion works
    m = suggest_tie_out(L, bad, hard_keys=HK, method="min_abs") \
        .set_index("pin_ref")
    assert round(m.delta.abs().sum(), 2) == 400.0    # minimal |delta|
    fixed = [p.replace(total=float(m.loc[p.ref, "suggested"])) for p in bad]
    assert solve_pins(L, HK, fixed)[1].ok


def test_bfr24_tie_out_never_touches_locks_or_floors():
    L = _leaves()
    lock = Lock("ENT", grain=["product"], ref="L-ENT")      # 600 in A
    pins = [Pin("t1", 350.0, scope={"product": "A"}, ref="a"),
            Pin("t2", 350.0, scope={"product": "A"}, ref="b")]
    s = suggest_tie_out(L, pins, locks=[lock], hard_keys=HK) \
        .set_index("pin_ref")
    assert s.suggested.sum() == 600.0 and (s.suggested == 300.0).all()
    out, rep = solve_pins(L, HK, [p.replace(total=float(
        s.loc[p.ref, "suggested"])) for p in pins], locks=[lock])
    assert rep.ok
    assert out[(out["product"] == "A") & (out.segment == "ENT")] \
        .amount.sum() == 600.0
    u = suggest_tie_out(L, [Pin("l1", 150.0, scope={"product": "A"},
                                ref="p")], hard_keys=HK,
                        adjustable="unpinned")
    assert round(u.delta.sum(), 2) == -50.0          # who absorbs the pin


# ---------------------------------------------------------------- BFR-26
def _bench(n_leaves=500, pins_per_cell=125, seed=0):
    rng = np.random.default_rng(seed)
    rows = [dict(region="R", motion=f"m{m}", period=f"p{p}",
                 team=f"t{i // 10}", leaf=f"l{i}",
                 amount=float(rng.integers(0, 5000)) + 0.37)
            for m in range(4) for p in range(2) for i in range(n_leaves)]
    B = pd.DataFrame(rows)
    amt = B.set_index(["motion", "period", "leaf"]).amount
    pins = []
    for m in range(4):
        for p in range(2):
            for i in rng.choice(n_leaves, pins_per_cell, replace=False):
                cur = amt[(f"m{m}", f"p{p}", f"l{i}")]
                pins.append(Pin(f"l{i}", round(cur * rng.uniform(.8, 1.2), 2),
                                scope={"motion": f"m{m}", "period": f"p{p}"},
                                ref=f"b{m}{p}_{i}"))
    return B, pins


def test_bfr26_benchmark_500x4x2_with_1000_pins_under_60s():
    B, pins = _bench()
    assert len(B) == 4000 and len(pins) == 1000
    t0 = time.time()
    out, rep = solve_pins(B, ["region", "motion", "period"], pins,
                          node_cols=["leaf", "team"])
    took = time.time() - t0
    assert took < 60, took
    assert rep.ok and (rep.status == "solved").all()
    assert rep.component.nunique() == 8              # solved separately
    assert round(out.amount.sum(), 2) == round(B.amount.sum(), 2)
    assert bfr.verify(out, pins=pins, node_cols=["leaf", "team"]).attrs["ok"]


def test_bfr26_components_fail_closed_independently():
    L = _leaves()
    pins = [Pin("N", 900.0, scope={"product": "A"}, ref="x"),
            Pin("S", 900.0, scope={"product": "A"}, ref="y"),
            Pin("l1", 120.0, scope={"product": "B"}, ref="ok")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out, rep = solve_pins(L, HK, pins, time_limit_s=30)
        one, rep1 = solve_pins(L, HK, pins, decompose="none")
    assert rep.set_index("product").status.to_dict() == \
        {"A": "infeasible", "B": "solved"}
    # solved together, the healthy cell is dragged down with the bad one
    assert set(rep1.status) == {"infeasible"}
    span = [Pin("t1", 700.0, ref="both")]            # spans A and B
    _, r2 = solve_pins(L, HK, span)
    assert r2.component.nunique() == 1 and r2.ok
    o3, r3 = solve_pins(L, HK, span, decompose="by_hard_cell")
    assert r3.component.nunique() == 2 and r3.ok
    assert o3[o3.team == "t1"].amount.sum() == 700.0


def test_bfr26_warm_start_is_accepted_without_solving():
    L = _leaves()
    pins = [Pin("l1", 150.0, scope={"product": "A"}, ref="p")]
    first, _ = solve_pins(L, HK, pins)
    again, rep = solve_pins(L, HK, pins, warm_start=first)
    assert (again.amount == first.amount).all()
    assert rep.ok and rep.solve_time_s.max() == 0.0
    par, _ = solve_pins(L, HK, pins + [Pin("l1", 90.0,
                                           scope={"product": "B"})],
                        n_jobs=2)
    assert par[(par["product"] == "B") & (par.leaf == "l1")] \
        .amount.iloc[0] == 90.0
