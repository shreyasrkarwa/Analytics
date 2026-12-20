# People, phasing and policies

Territory targets are not yet what a person is measured against. Two
things stand between them: **time** (quarters become months) and
**people** (a seat changes hands, sits empty, or is shared). This page
covers both.

The examples start from territory targets for one quarter. In a real run
this frame is the leaf output of a cascade — `bfr.to_leaves(quotas)` —
or of the adjustment step.

```python
import pandas as pd
import b2b_revenue_forecasting as bfr

territory = pd.DataFrame(
    [("AMER", "East", "T1", "FY27-Q1", 300_000.00),
     ("AMER", "East", "T2", "FY27-Q1", 240_000.00),
     ("AMER", "West", "T3", "FY27-Q1", 180_000.00),
     ("AMER", "West", "T4", "FY27-Q1", 120_000.00)],
    columns=["region", "team", "territory_id", "period", "amount"])
```

## Split quarters into months (phasing)

Bookings are rarely even across a quarter. A **curve** says what share of
each period falls in each month:

```python
curves = pd.DataFrame({"period": "FY27-Q1",
                       "month": ["2027-01", "2027-02", "2027-03"],
                       "weight": [0.25, 0.35, 0.40]})

monthly = bfr.phase(territory, curves)
print(monthly[["territory_id", "month", "amount"]].head(6).to_string(index=False))
```

Each territory's three months add back to its quarter exactly, in cents.
Weights that do not sum to one are normalised, and the size of the
correction is recorded. Curves can differ by any column the two tables
share — a different shape per region or product — with
`key_cols=[...]`. A period with no curve raises by default.

## Describe who sits where (the roster)

The roster has one row per person, seat and date range:

```python
roster = pd.DataFrame([
    dict(territory_id="T1", position_id="S1",  person_id="ana",
         start="2027-01-01", end="2027-03-31", split_pct=100, role_type="IC"),
    # ben joins on 1 February; the seat is empty in January
    dict(territory_id="T2", position_id="S2",  person_id=None,
         start="2027-01-01", end="2027-01-31", split_pct=100, role_type="IC"),
    dict(territory_id="T2", position_id="S2",  person_id="ben",
         start="2027-02-01", end="2027-03-31", split_pct=100, role_type="IC"),
    # T3 is shared 50/50
    dict(territory_id="T3", position_id="S3a", person_id="chloe",
         start="2027-01-01", end="2027-03-31", split_pct=50,  role_type="IC"),
    dict(territory_id="T3", position_id="S3b", person_id="dev",
         start="2027-01-01", end="2027-03-31", split_pct=50,  role_type="IC"),
    # T4 has nobody all quarter
    dict(territory_id="T4", position_id="S4",  person_id=None,
         start="2027-01-01", end="2027-03-31", split_pct=100, role_type="IC"),
])

assignments = bfr.Assignments.from_frame(
    roster, period=("2027-01-01", "2027-03-31"), as_of="2026-12-15")
```

A row with no `person_id` is a vacant seat, which is normal. Rows that
are actually wrong — an end date before a start date, two people in one
seat at once, a split above 100 — are never guessed at. They are kept
and flagged, and the money for that territory is withheld with the
reason. `on_invalid="error"` raises instead.

IDs only. The library needs no names, emails or other personal data, and
`publish` drops any such column by default.

## Full-seat targets

```python
people = bfr.assign_targets(monthly, assignments)

print(people.assigned.groupby("person_id")["full_seat"].sum())
print(people.withheld[["territory_id", "month", "reason", "amount"]].to_string(index=False))
print(people.totals())
```

`people.assigned` has one row per person, territory and month.
`full_seat` is what the person carries for the time they hold the seat.
`people.withheld` holds every amount no person carries — T2's January and
all of T4 here — with the reason. The two always add back to the
territory total: `people.totals()["ties"]` is `True`.

Nothing is silently spread onto the people who happen to be present. If
you want vacant territory covered, that is a decision, and the roster is
where you record it.

## Personal targets: proration and ramp

A new hire is usually not expected to deliver a full month's number in
their first month. A `TargetPolicy` states the rules once:

```python
policy = bfr.TargetPolicy(
    cutoff=bfr.StartCutoff(day=15),              # start by the 15th: the month counts
    proration=bfr.Proration("months"),
    ramp={("IC", "new_hire"): [0.5, 0.75, 1.0]}) # 50%, 75%, then full

events = pd.DataFrame([dict(person_id="ben", event_type="new_hire",
                            effective_date="2027-02-01", event_id="HR-1")])

people = bfr.apply_policies(people, policy, events=events)
bridge = bfr.person_bridge(people, by=["person_id"])
print(bridge[["person_id", "territory_amount", "full_seat", "ramp_adj", "personal"]]
      .to_string(index=False))
```

The bridge is the explanation for each person's number, one step per
column: the territory amount, the effect of a shared split, the full-seat
amount, the proration and ramp adjustments, and the personal target.
`ben` holds T2 for February and March (180,000 full-seat) and is ramped
to 50% then 75%, giving a personal target of 114,000.

| Policy part | Options |
|---|---|
| `StartCutoff(day, before, after)` | Whether a start month counts, depending on the day of the month |
| `Proration(basis)` | `"none"`, `"days"` (active days over seat days) or `"months"` (whole months by the cutoff rule) |
| `ramp` | A schedule per `(role_type, event_type)`; month 0 is the first counted month |
| `on_missing` | `"error"` (default) if an event has no matching ramp schedule; `"no_ramp"` to treat it as full |

## Overlay and specialist roles

By default a role owns its territory: the people on it share the amount
by split and add up to it. A role that is credited *in addition* —
a product specialist covering several territories, say — is declared with
a `RoleAdapter`:

```python
specialist = bfr.RoleAdapter("overlay", credit="multi")

with_overlay = pd.concat([roster, pd.DataFrame([
    dict(territory_id=t, position_id="OV1", person_id="erin",
         start="2027-01-01", end="2027-03-31", split_pct=100, role_type="overlay")
    for t in ("T1", "T2")])], ignore_index=True)

overlay_people = bfr.assign_targets(
    monthly,
    bfr.Assignments.from_frame(with_overlay, period=("2027-01-01", "2027-03-31")),
    roles=[specialist])
print(overlay_people.assigned.groupby(["person_id", "credit_mode"])["full_seat"].sum())
assert overlay_people.totals()["ties"]
```

`erin` is credited with T1 and T2 on top of the reps who own them. Her
amount is tracked separately and never enters the check that people add
up to territories, so double-crediting cannot hide a real gap.
`coverage={"product": ["OnPrem"]}` restricts a role to some cells of the
territories it sits on.

## Manager targets

A manager's target is the roll-up of the nodes they lead, for the dates
they lead them:

```python
leads = pd.DataFrame([
    dict(person_id="mgr_east", node_id="East", start="2027-01-01", end="2027-03-31"),
    dict(person_id="vp_amer",  node_id="AMER", start="2027-01-01", end="2027-03-31")])

managers = bfr.manager_targets(monthly, leads, node_cols=["region", "team"],
                               period=assignments.period)
print(managers.groupby("person_id")["target"].sum())
```

A manager's number is the full territory roll-up — vacant seats included
— because the manager owns the whole patch. A person who leads a node and
also one of its parents is credited once.

## Mid-period changes

When someone leaves or a seat is filled after targets are published,
`bfr.apply_roster_changes(people, events)` re-derives targets for the
people the change touches and leaves everyone else's numbers exactly as
published. It returns the new targets and a diff listing each changed
person, cell and month with the event that caused it.

## The whole flow as one object

`TargetPlan` chains cascade, adjustments, phasing, people, verification
and publishing, and carries the settings between steps:

```python no-run
plan = bfr.TargetPlan(hierarchy, targets,
                      taxonomy=["region", "team", "territory_id"],
                      hard_keys=["region", "product", "period"],
                      group_keys=["product"])
plan.cascade(metrics=[bfr.MetricSpec("installed_base", columns=["installed_base"])])
plan.apply(pins=[...], locks=[...])
plan.phase(curves)
people = plan.to_people(assignments, policies=policy, events=events, leads=leads)
checks = plan.verify(people=people)
plan.publish("out/fy27-plan", people=people)
```

[`examples/end_to_end_people.py`](../examples/end_to_end_people.py) is
the runnable version, with a joiner, a leaver, a transfer, a shared
territory, a vacancy, an overlay and a manager tier.
