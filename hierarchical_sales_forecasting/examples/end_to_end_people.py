"""
End-to-end target planning in one package (v0.47.0, BFR-29).

    plan targets -> territory targets -> pins / locks -> monthly phasing
        -> person targets (full-seat + personal) -> verify -> publish

A toy region with 3 teams, 12 territories, 2 products and 2 quarters;
about 20 people including a mid-period joiner, a leaver, a transfer, a
50/50 shared territory, one vacancy, one overlay specialist and a manager
tier. Everything is synthetic and uses opaque ids only.

Run:  python examples/end_to_end_people.py [output_dir]
"""
import sys
import tempfile
import warnings

import pandas as pd

try:
    import b2b_revenue_forecasting as bfr
except ModuleNotFoundError:      # run from a source checkout, not installed
    import pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
    import b2b_revenue_forecasting as bfr


def build_inputs():
    teams = {"East": [520, 410, 300, 150], "West": [640, 220, 180, 90],
             "Central": [330, 310, 0, 240]}
    rows, n = [], 0
    for team, sizes in teams.items():
        for s in sizes:
            n += 1
            for product, k in (("Cloud", 1.0), ("OnPrem", 0.6)):
                rows.append({"region": "AMER", "team": team,
                             "territory_id": f"T{n:02d}", "product": product,
                             "installed_base": float(s) * k})
    hierarchy = pd.DataFrame(rows)
    targets = pd.DataFrame([
        {"product": p, "period": q, "target": t}
        for p, q, t in [("Cloud", "2030-Q1", 1_250_000.33),
                        ("Cloud", "2030-Q2", 1_480_000.10),
                        ("OnPrem", "2030-Q1", 610_000.07),
                        ("OnPrem", "2030-Q2", 655_000.50)]])
    curves = pd.DataFrame([
        {"period": q, "month": m, "weight": w, "curve_id": "linearity-v3",
         "curve_version": "2029-11"}
        for q, months in (("2030-Q1", ["2030-01", "2030-02", "2030-03"]),
                          ("2030-Q2", ["2030-04", "2030-05", "2030-06"]))
        for m, w in zip(months, (0.25, 0.3333333, 0.4166666))])
    A = lambda t, pos, person, s, e, split=100.0, role="IC": dict(  # noqa
        territory_id=t, position_id=pos, person_id=person, start=s, end=e,
        split_pct=split, role_type=role)
    P0, P1 = "2030-01-01", "2030-06-30"
    roster = [
        A("T01", "S01", "E101", P0, P1), A("T02", "S02", "E102", P0, P1),
        A("T03", "S03", "E103", P0, "2030-04-30"),          # leaver
        A("T03", "S03", None, "2030-05-01", P1),            # seat vacant
        A("T04", "S04", "E104", "2030-02-12", P1),          # joiner
        A("T04", "S04", None, P0, "2030-02-11"),
        A("T05", "S05", "E105", P0, P1), A("T06", "S06", "E106", P0, P1),
        A("T07", "S07a", "E107", P0, P1, 50.0, "pod"),      # shared 50/50
        A("T07", "S07b", "E108", P0, P1, 50.0, "pod"),
        A("T08", "S08", "E109", P0, "2030-03-31"),          # transfer out
        A("T08", "S08", "E110", "2030-04-01", P1),          # transfer in
        A("T09", "S09", "E111", P0, P1), A("T10", "S10", "E112", P0, P1),
        A("T11", "S11", "E113", P0, P1),
        A("T12", "S12", None, P0, P1),                      # vacancy
    ]
    for t in ("T01", "T02", "T03", "T04"):                  # OnPrem specialist
        roster.append(A(t, "OV1", "E201", P0, P1, 100.0, "overlay"))
    assignments = pd.DataFrame(roster)
    leads = pd.DataFrame([
        dict(person_id="M301", node_id="East", start=P0, end=P1),
        dict(person_id="M302", node_id="West", start=P0, end="2030-03-31"),
        dict(person_id="M303", node_id="West", start="2030-04-01", end=P1),
        dict(person_id="M304", node_id="Central", start=P0,
             end="2030-03-31"),
        dict(person_id="M300", node_id="AMER", start=P0, end=P1),
        # the VP also runs Central directly from April: a node nested in
        # the one they already lead — credited once
        dict(person_id="M300", node_id="Central", start="2030-04-01",
             end=P1),
    ])
    events = pd.DataFrame([
        dict(person_id="E104", event_type="new_hire",
             effective_date="2030-02-12", event_id="HR-1001"),
        dict(person_id="E110", event_type="transfer",
             effective_date="2030-04-01", event_id="HR-1002"),
        dict(person_id="E112", event_type="new_hire",
             effective_date="2029-12-02", event_id="HR-0990"),
    ])
    return hierarchy, targets, curves, assignments, leads, events


def run(out_dir=None, verbose=True):
    hierarchy, targets, curves, assignments, leads, events = build_inputs()
    say = print if verbose else (lambda *a, **k: None)

    plan = bfr.TargetPlan(hierarchy, targets,
                          taxonomy=["region", "team", "territory_id"],
                          hard_keys=["region", "product", "period"],
                          group_keys=["product"])
    plan.cascade(metrics=[bfr.MetricSpec("installed_base",
                                         columns=["installed_base"])])
    # approvers lock the East team's split and pin two territories
    plan.apply(
        pins=[bfr.Pin("T05", 250_000.00,
                      scope={"product": "Cloud", "period": "2030-Q1"},
                      ref="REQ-17"),
              bfr.Pin("T11", 40_000.00,
                      scope={"product": "OnPrem", "period": "2030-Q2"},
                      ref="REQ-18")],
        locks=[bfr.Lock("East", grain=["product", "period"],
                        ref="LOCK-East")])
    plan.phase(curves)

    roster = bfr.Assignments.from_frame(
        assignments, period=("2030-01-01", "2030-06-30"),
        as_of="2029-12-15")
    policy = bfr.TargetPolicy(
        cutoff=bfr.StartCutoff(day=15, before="same_month",
                               after="next_month"),
        proration=bfr.Proration("months"),
        ramp={("IC", "new_hire"): [0.5, 0.75, 1.0],
              ("IC", "transfer"): [0.75, 1.0]})
    overlay = bfr.RoleAdapter("overlay", coverage={"product": ["OnPrem"]},
                              credit="multi")
    people = plan.to_people(roster, roles=[overlay], policies=policy,
                            events=events, leads=leads)

    checks = plan.verify(people=people)
    assert checks.attrs["ok"], checks[checks.status == "FAIL"]
    out_dir = out_dir or tempfile.mkdtemp(prefix="bfr_bundle_")
    manifest = plan.publish(out_dir, people=people)

    t = people.totals()
    say(f"territory targets   {t['territory']:>14,.2f}")
    say(f"  person full-seat  {t['assigned_full_seat']:>14,.2f}")
    say(f"  withheld          {t['withheld']:>14,.2f}   "
        f"(ties: {t['ties']})")
    say(people.withheld.groupby("reason")["amount"].sum().round(2)
        .to_string())
    say("\nBridge (territory -> full-seat -> proration -> ramp -> personal):")
    say(bfr.person_bridge(people, by=["person_id"])
        .drop(columns=["n_cells", "n_territories"]).to_string(index=False))
    say("\nWhy did T06 move? (it was never pinned)")
    say(plan.reports["solve"].ledger.query("territory_id == 'T06'")
        [["product", "period", "territory_id", "before", "after", "delta",
          "cause"]].to_string(index=False))
    say(f"\n{len(checks)} verify checks, all ok; bundle -> {out_dir}")
    say(f"run_id {manifest['run_id']}; files: "
        f"{sorted(manifest['files'])}")
    return plan, people, checks, manifest


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bfr.BFRWarning)
        run(sys.argv[1] if len(sys.argv) > 1 else None)
