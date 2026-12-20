# Adjusting a plan

A cascade gives the mathematically fair answer. Then the business
negotiates: this rep carries exactly this number, that team's total is
signed off, move some money from one territory to another. This page
covers how to make those changes without breaking the totals, and how to
show afterwards what changed and why.

Every function here takes a plan frame and returns a **new** frame plus a
report. The input is never modified.

The examples continue from this cascade:

```python
import pandas as pd
import b2b_revenue_forecasting as bfr

reps = pd.DataFrame(
    [("Global", "AMER", "East",  "rep_01", 900_000, 40),
     ("Global", "AMER", "East",  "rep_02", 600_000, 35),
     ("Global", "AMER", "West",  "rep_03", 750_000, 50),
     ("Global", "AMER", "West",  "rep_04", 250_000, 20),
     ("Global", "EMEA", "North", "rep_05", 500_000, 30),
     ("Global", "EMEA", "North", "rep_06", 400_000, 45),
     ("Global", "EMEA", "South", "rep_07", 300_000, 25)],
    columns=["company", "region", "team", "rep", "prior_bookings", "accounts"])
hierarchy = reps.merge(pd.DataFrame({"product": ["Cloud", "OnPrem"]}), how="cross")
targets = pd.DataFrame(
    [("Cloud",  "FY27-Q1", 1_000_000.00), ("Cloud",  "FY27-Q2", 1_200_000.00),
     ("OnPrem", "FY27-Q1",   400_000.00), ("OnPrem", "FY27-Q2",   350_000.00)],
    columns=["product", "quarter", "target"])

quotas, _ = bfr.cascade_many(
    hierarchy, targets, group_keys=["product"], target_col="target",
    taxonomy=["company", "region", "team", "rep"],
    metrics=[bfr.MetricSpec("prior_bookings", columns=["prior_bookings"], weight=0.7),
             bfr.MetricSpec("accounts",       columns=["accounts"],       weight=0.3)])

CLOUD_Q1 = {"product": "Cloud", "quarter": "FY27-Q1"}

def cloud_q1(frame):
    part = frame[(frame["product"] == "Cloud") & (frame["quarter"] == "FY27-Q1")]
    return part.set_index("node_id")["base_quota"]
```

## Hold a node at an agreed number (pins)

A `Pin` says: this node's total is exactly this amount.

```python
pin = bfr.Pin("rep_03", 240_000.00, scope=CLOUD_Q1, ref="REQ-1")
adjusted, report = bfr.apply_pins(quotas, [pin])

before, after = cloud_q1(quotas), cloud_q1(adjusted)
print(pd.DataFrame({"before": before, "after": after}).loc[["West", "rep_03", "rep_04"]])
```

`rep_03` went up to 240,000, their teammate `rep_04` came down by the
same amount, and the West team total did not move.

| `Pin` argument | Meaning |
|---|---|
| `node` | Any node — a rep, a team, a region. Pinning a team rescales everything beneath it. |
| `total` | The amount to hold. |
| `scope` | Which slice the total applies to. Omit it to pin the node's total across every product and quarter. |
| `ref` | Your reference for the request (a ticket id, an approver). It appears in the report, the ledger and any error. Use one. |
| `basis` | `"base"` (default) pins the un-hedged amount; `"cascaded"` pins the hedged one. |
| `tolerance` | How far the result may sit from the request before it counts as a failure. Zero by default. |

### When a pin does not fit

By default only the node's unpinned siblings may absorb the difference.
If they cannot, nothing is changed and you get an error that names the
problem:

```python
too_big = bfr.Pin("rep_03", 300_000.00, scope=CLOUD_Q1, ref="REQ-2")
try:
    bfr.apply_pins(quotas, [too_big])
except bfr.PinConflictError as err:
    print(err.cell, err.pins, err.residual)
```

`300,000` is more than the whole West team holds, so `rep_04` cannot
absorb it. You have three choices, and the library makes you pick:

| Choice | How |
|---|---|
| Let a wider part of the tree absorb it | `absorb="nearest"` (nearest ancestor with room), `absorb="pool"` (the whole cascade), or `absorb="<level name>"` |
| Scale the pins down to what fits | `on_overshoot="scale_approved_pins"` |
| Look without changing anything | `on_overshoot="report"`, or `bfr.validate_pins(...)` |

```python
adjusted, report = bfr.apply_pins(quotas, [too_big], absorb="nearest")
print(report[["pin_node", "requested_total", "achieved_total", "status"]].to_string(index=False))
assert round(cloud_q1(adjusted)["Global"], 2) == 1_000_000.00
```

### Check a batch before applying it

```python
also_too_big = bfr.Pin("rep_06", 500_000.00, scope=CLOUD_Q1, ref="REQ-5")
preview = bfr.validate_pins(quotas, [pin, also_too_big], by="pin")
print(preview[["pin_ref", "status", "residual"]].to_string(index=False))
```

One row per pin. `REQ-5` is the conflict, with the shortfall in
`residual`. `REQ-1` is fine on its own, but shows `not_applied` because a
batch with a conflict is not applied at all — fix or drop `REQ-5` and it
becomes `ok`. Nothing is modified by this call.

## Freeze a team's totals (locks)

A `Lock` freezes a node's amount in every cell of a grain while leaving
its children free to move inside it. Use it when a manager's totals are
signed off and later changes must stay inside the team:

```python
lock = bfr.Lock("East", grain=["product", "quarter"], ref="LOCK-East")
inside = bfr.Pin("rep_01", 230_000.00, scope=CLOUD_Q1, ref="REQ-3")
locked, report = bfr.apply_pins(quotas, [inside], locks=[lock])

assert round(cloud_q1(locked)["East"], 2) == round(cloud_q1(quotas)["East"], 2)
print(cloud_q1(locked).loc[["East", "rep_01", "rep_02"]])
```

With no `vector`, a lock captures the node's current values. Pass a
`vector` DataFrame to lock it at amounts that were agreed elsewhere.

## Move money between nodes

| Function | Does |
|---|---|
| `transfer(frame, src, dst, amount=...)` | Moves an exact amount from one node to another, cell for cell, even across teams or regions. Both ancestor chains are updated. |
| `redistribute(frame, from_node)` | Empties a node onto its siblings. |
| `concentrate(frame, to_node)` | The reverse: collapses siblings onto one node. |
| `reallocate(frame, sources, recipients, fraction=...)` | Takes a fraction from several nodes and hands it to named recipients. |
| `resplit_by_metric(frame, node, metric)` | Re-divides a node's children by a different metric. |

```python
moved, report = bfr.transfer(quotas, "rep_01", "rep_05", amount=50_000.00, scope=CLOUD_Q1)
delta = (cloud_q1(moved) - cloud_q1(quotas)).round(2)
print(delta[delta != 0])
```

`rep_01`, its team and its region drop by 50,000; `rep_05`, its team and
its region rise by 50,000; the company total is unchanged.

## See what changed and why

Every adjusted frame carries a ledger:

```python
print(bfr.ledger(adjusted)[["ref", "origin", "node", "before", "after", "delta"]]
      .to_string(index=False))
```

`origin` separates what was asked for (`user`) from its consequences
(`absorb`, `auto_parent`). `explain` answers the question a manager
actually asks — "why did my number move?":

```python
why = bfr.explain(quotas, adjusted, node="rep_01")
print(why[["node", "baseline", "final", "delta", "cause"]].to_string(index=False))
```

`rep_01` was never pinned; the `cause` column names the request that
moved it.

## Many overlapping constraints at once (the solver)

`apply_pins` works through the tree. When a plan has many pins that cut
across each other — a regional total, a product total and several
individual numbers that all overlap — use `solve_pins`, which solves
every pin, lock and floor together and finds the smallest set of changes
that satisfies them. It needs the `[solver]` extra (SciPy).

```python
leaves = bfr.to_leaves(quotas)                    # flat table, one row per rep per cell
solved, result = bfr.solve_pins(
    leaves,
    hard_keys=["product", "quarter"],             # these totals may never change
    pins=[bfr.Pin("rep_03", 240_000.00, scope=CLOUD_Q1, ref="REQ-1"),
          bfr.Pin("AMER",   700_000.00, scope=CLOUD_Q1, ref="REQ-4")])
print(result.ok)                                  # True: every constraint holds
print(result.pins[["pin_ref", "requested", "effective", "status"]].to_string(index=False))
print(solved[(solved["product"] == "Cloud") & (solved["quarter"] == "FY27-Q1")]
      [["region", "team", "leaf_id", "amount"]].to_string(index=False))
```

`hard_keys` name the totals that must be conserved exactly. `result` has
one row per hard cell, plus `result.pins` (requested and effective amount
per pin) and `result.ledger` (every leaf that moved, with its cause). If
the constraints of a cell cannot all hold, that cell's row has
`status == "infeasible"` and `conflict_pins` names the smallest set of
requests that clash, so you know exactly which approvers to go back to:

```python
_, clash = bfr.solve_pins(
    leaves, hard_keys=["product", "quarter"],
    pins=[bfr.Pin("rep_03", 240_000.00, scope=CLOUD_Q1, ref="REQ-1"),
          bfr.Pin("West",   100_000.00, scope=CLOUD_Q1, ref="REQ-6")])   # West < rep_03
print(clash.ok, clash.loc[clash["status"] == "infeasible", "conflict_pins"].tolist())
```

`bfr.suggest_tie_out` proposes the minimal changes that would make such a
batch feasible.

## Pins across plan versions and re-orgs

- `bfr.carry_forward(pins, current_version)` decides which of last
  version's pins still apply and reports the ones that expired.
- `bfr.build_crosswalk` and `bfr.remap` re-key saved pins, locks and
  floors onto a changed hierarchy, and stop if a territory was split in a
  way that makes the mapping ambiguous.

Both are described in the [API reference](api.md).

## Defaults that protect you

| Default | Why |
|---|---|
| `on_overshoot="error"` | A pin that does not fit never silently changes a parent total. |
| `on_missing="error"` | A pin on a node that is not in the frame raises instead of being skipped. |
| `on_conflict="error"` | Two pins that fix the same cells differently raise instead of the later one winning. |
| Exact units | Adjusted frames tie out in whole cents, like the cascade. |

Pass the other value of each argument to relax it deliberately.
