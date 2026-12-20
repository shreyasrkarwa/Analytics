"""
v0.47.0 — the BFR batch, core defaults (issues #70-#73 cascade side, #97).

  BFR-01 (#70)  signed targets: sign_policy error / signed / nonnegative
  BFR-02 (#71)  exact-unit largest-remainder rounding, deterministic
  BFR-03 (#72)  zero-metric carve-out is opt-in, pool-scoped, never silent
  BFR-28 (#97)  packaging: version check, warning hierarchy
"""
import warnings

import pandas as pd
import pytest

import b2b_revenue_forecasting as bfr
from b2b_revenue_forecasting import MetricSpec, cascade_many

BASE = [MetricSpec("base", columns=["base"])]


def _cents(s):
    return [int(round(v * 100)) for v in s]


# ---------------------------------------------------------------- BFR-01
def _signed_inputs():
    h = pd.DataFrame({"root": ["R"] * 3, "territory_id": ["T1", "T2", "T3"],
                      "base": [100.0, 200.0, 0.0]})
    t = pd.DataFrame({"component": ["Base", "Contraction"],
                      "target": [300.0, -333.33]})
    kw = dict(group_keys=["component"], target_col="target",
              taxonomy=["root", "territory_id"], metrics=BASE)
    return h, t, kw


def test_bfr01_default_raises_structured_error():
    h, t, kw = _signed_inputs()
    with pytest.raises(bfr.NegativeTargetError) as ei:
        cascade_many(h, t, **kw)
    assert ei.value.total == pytest.approx(-333.33)
    assert ei.value.rows[0]["component"] == "Contraction"
    assert "override" not in str(ei.value).lower()


def test_bfr01_signed_preserves_sign_and_ties_to_the_cent():
    h, t, kw = _signed_inputs()
    q, _ = cascade_many(h, t, sign_policy="signed", **kw)
    c = q[(q.component == "Contraction") & q.is_leaf].set_index("node_id")
    # the issue's expected row: -111.11, -222.22, 0.00
    assert _cents(c.cascaded_quota) == [-11111, -22222, 0]
    assert sum(_cents(c.cascaded_quota)) == -33333
    assert c.loc["T3", "cascaded_quota"] == 0.0     # zero weight -> exact 0
    b = q[(q.component == "Base") & q.is_leaf]
    assert _cents(b.cascaded_quota) == [10000, 20000, 0]


def test_bfr01_signed_is_an_exact_mirror():
    h, _, kw = _signed_inputs()
    for amt in (123456.78, 0.01, 7654321.09):
        tp = pd.DataFrame({"component": ["x"], "target": [amt]})
        tn = pd.DataFrame({"component": ["x"], "target": [-amt]})
        qp, _ = cascade_many(h, tp, sign_policy="signed", **kw)
        qn, _ = cascade_many(h, tn, sign_policy="signed", **kw)
        assert _cents(qp.cascaded_quota) == [-c for c in
                                             _cents(qn.cascaded_quota)]


def test_bfr01_nonnegative_drops_with_reason_never_silent():
    h, t, kw = _signed_inputs()
    with pytest.warns(bfr.NegativeTargetWarning):
        q, _, dropped = cascade_many(h, t, sign_policy="nonnegative",
                                     return_dropped=True, **kw)
    assert list(dropped["reason"]) == ["negative_target"]
    assert dropped["target"].iloc[0] == pytest.approx(-333.33)
    assert set(q.component) == {"Base"}             # nothing zeroed quietly
    assert q.attrs["routing_summary"]["balanced"]


def test_bfr01_pins_transfer_redistribute_accept_signed_amounts():
    h, t, kw = _signed_inputs()
    h = h.assign(base=[100.0, 200.0, 300.0])
    t = t.assign(target=[600.0, -600.0])
    q, _ = cascade_many(h, t, sign_policy="signed", **kw)
    with pytest.raises(ValueError):
        bfr.Pin("T1", -50.0)                        # explicit opt-in
    e, rep = bfr.apply_pins(q, [bfr.Pin("T1", -160.0,
                                        scope={"component": "Contraction"},
                                        allow_negative=True, ref="N1")])
    c = e[e.component == "Contraction"].set_index("node_id").base_quota
    assert c["T1"] == -160.0 and c["R"] == -600.0
    assert round(c["T2"] + c["T3"], 2) == -440.0
    assert rep.iloc[0]["status"] == "applied"
    assert (e[e.component == "Base"].base_quota.values
            == q[q.component == "Base"].base_quota.values).all()
    e2, _ = bfr.transfer(q, "T1", "T2", amount=-25.0,
                         scope={"component": "Contraction"})
    c2 = e2[e2.component == "Contraction"].set_index("node_id").base_quota
    assert c2["T1"] == -75.0 and c2["T2"] == -225.0 and c2["R"] == -600.0
    e3, _ = bfr.redistribute(q, "T3", scope={"component": "Contraction"})
    c3 = e3[e3.component == "Contraction"].set_index("node_id").base_quota
    assert c3["T3"] == 0.0 and round(c3["T1"] + c3["T2"], 2) == -600.0


def test_bfr01_warning_never_blames_overrides():
    from b2b_revenue_forecasting import QuotaCascader, SalesHierarchy
    h, _, _ = _signed_inputs()
    sh = SalesHierarchy()
    sh.from_dataframe(h, path_cols=["root", "territory_id"],
                      metrics_cols=["base"])
    c = QuotaCascader(sh)
    with pytest.raises(bfr.NegativeTargetError):
        c.cascade_quota("R", -10.0, metrics=BASE, verbose=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = c.cascade_quota("R", -10.0, metrics=BASE, verbose=False,
                              sign_policy="nonnegative")
    assert out == {"R": -10.0, "T1": 0.0, "T2": 0.0, "T3": 0.0}
    assert all("verride" not in str(x.message) for x in w)
    assert any(issubclass(x.category, bfr.NegativeTargetWarning) for x in w)


# ---------------------------------------------------------------- BFR-02
def _equal(n, target, **kw):
    h = pd.DataFrame({"root": ["R"] * n, "t": [f"t{i}" for i in range(n)],
                      "m": [1.0] * n})
    t = pd.DataFrame({"root": ["R"], "target": [target]})
    q, _ = cascade_many(h, t, ["root"], "target", ["root", "t"],
                        metrics=[MetricSpec("m", columns=["m"])],
                        sign_policy="signed", **kw)
    return q


def test_bfr02_issue_repro_now_conserves():
    assert sum(_cents(_equal(3, 100.0)[lambda d: d.is_leaf]
                      .cascaded_quota)) == 10000
    assert sum(_cents(_equal(7, 1_000_000.0)[lambda d: d.is_leaf]
                      .cascaded_quota)) == 100_000_000


@pytest.mark.parametrize("target", [0.01, -0.01, 0.00, 7654321.09,
                                    -123456.78])
def test_bfr02_test_vectors(target):
    q = _equal(7, target)
    leaves = q[q.is_leaf]
    assert sum(_cents(leaves.cascaded_quota)) == int(round(target * 100))
    if target == 0:
        assert (leaves.cascaded_quota == 0).all()   # no +/-0.01 dust
        assert not any(str(v).startswith("-") for v in leaves.cascaded_quota)


def test_bfr02_every_depth_conserves_in_integer_cents():
    rows = [dict(region="R", team=f"T{t}", rep=f"r{t}{i}",
                 m=float(7 * t + 3 * i + 1))
            for t in range(5) for i in range(7)]
    h = pd.DataFrame(rows)
    t = pd.DataFrame({"region": ["R"] * 3, "q": [1, 2, 3],
                      "target": [1_000_000.01, 333_333.33, 0.07]})
    q, _ = cascade_many(h, t, ["region"], "target",
                        ["region", "team", "rep"],
                        metrics=[MetricSpec("m", columns=["m"])],
                        hedge_multiplier=1.0)
    for col in ("base_quota", "cascaded_quota"):
        kids = q.groupby(["q", "parent"])[col].apply(
            lambda s: sum(_cents(s)))
        own = q.set_index(["q", "node_id"])[col]
        for (k, p), tot in kids.items():
            assert tot == int(round(own[(k, p)] * 100)), (col, k, p)
    roots = q[q.parent.isna()]
    assert _cents(roots.cascaded_quota) == _cents(roots.target)
    assert bfr.verify(q, t, grain=["region", "q"],
                      target_col="target").attrs["ok"]


def test_bfr02_reruns_are_byte_identical_and_tie_break_is_honoured():
    a = _equal(7, 100.0)
    b = _equal(7, 100.0)
    assert a.to_csv() == b.to_csv()
    stable = a[a.is_leaf].cascaded_quota.tolist()
    assert stable == [14.29, 14.29, 14.29, 14.29, 14.28, 14.28, 14.28]
    by_key = _equal(7, 100.0, tie_break="by_key")
    assert sum(_cents(by_key[by_key.is_leaf].cascaded_quota)) == 10000


def test_bfr02_unit_none_keeps_the_old_behaviour():
    old = _equal(3, 100.0, unit=None)
    assert old[old.is_leaf].cascaded_quota.tolist() == [33.33, 33.33, 33.33]
    ind = _equal(3, 100.0, rounding="independent")
    assert ind[ind.is_leaf].cascaded_quota.tolist() == [33.33, 33.33, 33.33]
    raw = _equal(3, 100.0, rounding="none")
    assert abs(raw[raw.is_leaf].cascaded_quota.iloc[0] - 100 / 3) < 1e-9


def test_bfr02_hedged_layer_ties_too():
    rows = [dict(region="R", team=f"T{t}", rep=f"r{t}{i}", m=float(i + 1))
            for t in range(3) for i in range(3)]
    q, _ = cascade_many(pd.DataFrame(rows),
                        pd.DataFrame({"region": ["R"],
                                      "target": [1_000_000.0]}),
                        ["region"], "target", ["region", "team", "rep"],
                        metrics=[MetricSpec("m", columns=["m"])],
                        hedge_multiplier=1.1)
    own = q.set_index("node_id")
    for p, g in q.groupby("parent"):
        assert sum(_cents(g.base_quota)) == \
            int(round(own.loc[p, "base_quota"] * 100))
        want = int(round(own.loc[p, "cascaded_quota"] * 1.1 * 100))
        assert abs(sum(_cents(g.cascaded_quota)) - want) <= 1
    assert bfr.reconcile(q, hedge=1.1)["ok"].all()


def test_bfr02_edits_stay_exact():
    rows = [dict(region="R", team=f"T{t}", rep=f"r{t}{i}", m=float(i + 1))
            for t in range(2) for i in range(3)]
    q, _ = cascade_many(pd.DataFrame(rows),
                        pd.DataFrame({"region": ["R"], "target": [1000.0]}),
                        ["region"], "target", ["region", "team", "rep"],
                        metrics=[MetricSpec("m", columns=["m"])])
    e, _ = bfr.apply_pins(q, [bfr.Pin("r00", 123.45)])
    e2, _ = bfr.transfer(e, "r01", "r11", amount=33.33)
    e3, _ = bfr.redistribute(e2, "r02")
    for f in (e, e2, e3):
        assert bfr.verify(f, pd.DataFrame({"region": ["R"],
                                           "target": [1000.0]}),
                          grain=["region"]).attrs["ok"]


# ---------------------------------------------------------------- BFR-03
def test_bfr03_zero_metric_leaf_gets_nothing_by_default():
    h, _, _ = _signed_inputs()
    t = pd.DataFrame({"root": ["R"], "target": [300.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error", bfr.ZeroMetricAllocationWarning)
        q, _ = cascade_many(h, t, ["root"], "target",
                            ["root", "territory_id"], metrics=BASE)
    assert q[q.is_leaf].cascaded_quota.tolist() == [100.0, 200.0, 0.0]


def _shapes():
    flat = pd.DataFrame({"pool": ["P"] * 10,
                         "leaf": [f"l{i}" for i in range(10)],
                         "base": [0.0] * 5 + [10.0, 20.0, 30.0, 40.0, 50.0]})
    nested = flat.assign(team=["Z"] * 5 + ["S"] * 5)
    t = pd.DataFrame({"pool": ["P"], "target": [1000.0]})
    return flat, nested, t


def test_bfr03_result_no_longer_depends_on_hierarchy_shape():
    flat, nested, t = _shapes()
    a, _ = cascade_many(flat, t, ["pool"], "target", ["pool", "leaf"],
                        metrics=BASE)
    b, _ = cascade_many(nested, t, ["pool"], "target",
                        ["pool", "team", "leaf"], metrics=BASE)
    la = a[a.is_leaf].set_index("node_id").base_quota
    lb = b[b.is_leaf].set_index("node_id").base_quota
    assert la.iloc[:5].sum() == 0 and lb.iloc[:5].sum() == 0
    assert (la == lb.reindex(la.index)).all()


def test_bfr03_explicit_carve_out_is_shape_independent_and_loud():
    flat, nested, t = _shapes()
    with pytest.warns(bfr.ZeroMetricAllocationWarning, match="5 zero-metric"):
        a, _ = cascade_many(flat, t, ["pool"], "target", ["pool", "leaf"],
                            metrics=BASE, new_ic_rule="all_metrics_zero")
    with pytest.warns(bfr.ZeroMetricAllocationWarning):
        b, _ = cascade_many(nested, t, ["pool"], "target",
                            ["pool", "team", "leaf"], metrics=BASE,
                            new_ic_rule="all_metrics_zero")
    la = a[a.is_leaf].set_index("node_id").base_quota
    lb = b[b.is_leaf].set_index("node_id").base_quota
    assert (la == lb.reindex(la.index)).all()
    assert la.iloc[:5].tolist() == [100.0] * 5
    reasons = a[a.is_leaf].set_index("node_id").allocation_reason
    assert set(reasons.iloc[:5]) == {"new_ic_carve_out"}
    assert set(reasons.iloc[5:]) == {"metric"}
    # the pre-0.47 sibling scope is still one keyword away
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s, _ = cascade_many(nested, t, ["pool"], "target",
                            ["pool", "team", "leaf"], metrics=BASE,
                            new_ic_rule="all_metrics_zero",
                            new_ic_scope="siblings")
    assert s[s.is_leaf].base_quota.iloc[:5].sum() == 0


def test_bfr03_every_leaf_has_an_allocation_reason():
    h = pd.DataFrame({"root": ["R"] * 4, "t": list("abcd"),
                      "base": [0.0, 0.0, 0.0, 0.0]})
    t = pd.DataFrame({"root": ["R"], "target": [100.0]})
    with pytest.warns(bfr.ZeroMetricAllocationWarning, match="equal_fallback"):
        q, _ = cascade_many(h, t, ["root"], "target", ["root", "t"],
                            metrics=BASE)
    assert q.allocation_reason.notna().all()
    assert set(q[q.is_leaf].allocation_reason) == {"equal_fallback"}
    assert sum(_cents(q[q.is_leaf].cascaded_quota)) == 10000


# ---------------------------------------------------------------- BFR-28
def test_bfr28_version_and_require():
    assert bfr.__version__ == "0.47.0"
    assert bfr.require(">=0.46") == bfr.__version__
    assert bfr.require(">=0.47,<1.0") == bfr.__version__
    with pytest.raises(bfr.VersionRequirementError, match="requires"):
        bfr.require(">=9.0")
    with pytest.raises(ImportError):               # it IS an ImportError
        bfr.require("<0.47")
    with pytest.raises(ValueError):
        bfr.require("latest")


def test_bfr28_version_matches_packaging_metadata():
    import os
    import re
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    setup = open(os.path.join(here, "setup.py"), encoding="utf-8").read()
    assert re.search(r"version\s*=\s*_VERSION|version='0\.47\.0'", setup)
    ver = open(os.path.join(here, "b2b_revenue_forecasting", "_version.py"),
               encoding="utf-8").read()
    assert f'__version__ = "{bfr.__version__}"' in ver
    assert "License :: OSI Approved :: MIT License" in setup
    assert re.search(r"license\s*=\s*['\"]MIT['\"]", setup)
    assert os.path.exists(os.path.join(here, "LICENSE"))
    assert os.path.exists(os.path.join(here, "CHANGELOG.md"))
    assert os.path.exists(os.path.join(here, "b2b_revenue_forecasting",
                                       "py.typed"))
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            assert version("b2b-revenue-forecasting") == bfr.__version__
        except PackageNotFoundError:
            pass                                   # running from source
    except ImportError:                            # pragma: no cover
        pass


def test_bfr28_warning_hierarchy():
    for cls in (bfr.ZeroMetricAllocationWarning, bfr.NegativeTargetWarning,
                bfr.IdentityBreakWarning, bfr.ZeroBaselineWarning):
        assert issubclass(cls, bfr.BFRWarning)
        assert issubclass(cls, UserWarning)        # old filters still work
    for cls in (bfr.NegativeTargetError, bfr.PinConflictError,
                bfr.FloorError, bfr.VerificationError):
        assert issubclass(cls, ValueError)
    from b2b_revenue_forecasting.errors import truncate_message
    long = truncate_message("x" * 5000, 1000)
    assert len(long) < 1100 and "truncated" in long
