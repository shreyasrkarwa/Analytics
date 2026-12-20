# Cascading targets

How to split targets down a hierarchy. If you have not run a cascade yet,
do [Getting started](getting-started.md) first.

The examples on this page share one small dataset:

```python
import pandas as pd
import b2b_revenue_forecasting as bfr

reps = pd.DataFrame(
    [("Global", "AMER", "East",  "rep_01", 900_000, 40, 120, False),
     ("Global", "AMER", "East",  "rep_02", 600_000, 35,   0, False),
     ("Global", "AMER", "West",  "rep_03", 750_000, 50, 300, False),
     ("Global", "AMER", "West",  "rep_04", 250_000, 20,  80, False),
     ("Global", "EMEA", "North", "rep_05", 500_000, 30,  60, False),
     ("Global", "EMEA", "North", "rep_06", 400_000, 45,   0, False),
     ("Global", "EMEA", "South", "rep_07", 300_000, 25, 200, False),
     ("Global", "EMEA", "South", "rep_08",       0,  0,   0, True)],   # hired last week
    columns=["company", "region", "team", "rep",
             "prior_bookings", "accounts", "onprem_seats", "is_new"])
hierarchy = reps.merge(pd.DataFrame({"product": ["Cloud", "OnPrem"]}), how="cross")
taxonomy = ["company", "region", "team", "rep"]

targets = pd.DataFrame(
    [("Cloud",  "FY27-Q1", 1_000_000.00), ("Cloud",  "FY27-Q2", 1_200_000.00),
     ("OnPrem", "FY27-Q1",   400_000.00), ("OnPrem", "FY27-Q2",   350_000.00)],
    columns=["product", "quarter", "target"])

bookings = bfr.MetricSpec("prior_bookings", columns=["prior_bookings"])

def show(frame, product="Cloud", quarter="FY27-Q1", col="base_quota"):
    part = frame[(frame["product"] == product) & (frame["quarter"] == quarter)]
    print(part[["level", "node_id", col]].to_string(index=False))
```

## Two entry points

| Use | When |
|---|---|
| `bfr.cascade_many(hierarchy_df, target_df, ...)` | Almost always. Many targets, many segments, tidy output, exact cents. |
| `bfr.QuotaCascader(hierarchy).cascade_quota(root, amount)` | One tree, one number, and you want a plain `{node: amount}` dictionary. |

The single-tree form:

```python
tree = bfr.SalesHierarchy()
tree.from_dataframe(reps, path_cols=taxonomy, metrics_cols=["prior_bookings"])
one = bfr.QuotaCascader(tree).cascade_quota("Global", 1_000_000.0,
                                            metrics=[bookings], verbose=False)
print(round(one["AMER"], 2), round(one["rep_01"], 2))
```

The rest of this page uses `cascade_many`.

## Blend several metrics

Give each metric a weight. Weights are relative, so these two mean 70/30:

```python
quotas, weights = bfr.cascade_many(
    hierarchy, targets, group_keys=["product"], target_col="target", taxonomy=taxonomy,
    metrics=[bfr.MetricSpec("prior_bookings", columns=["prior_bookings"], weight=0.7),
             bfr.MetricSpec("accounts",       columns=["accounts"],       weight=0.3)])
print(weights[["product", "metric", "direction", "normalized_share"]].to_string(index=False))
```

Use `direction="inverse"` for a metric where more should mean a *smaller*
share.

### Different metrics per segment

Pass a function instead of a list. It receives the group-key values of
the cascade and returns the metrics for it:

```python
def metrics_for(group):
    if group["product"] == "OnPrem":
        return [bfr.MetricSpec("onprem_seats", columns=["onprem_seats"])]
    return [bookings]

quotas, _ = bfr.cascade_many(
    hierarchy, targets, group_keys=["product"], target_col="target",
    taxonomy=taxonomy, metrics=metrics_for)
show(quotas, product="OnPrem")
```

## Restrict who is eligible (gates)

A gate removes leaves from a cascade. Here only reps with on-prem seats
share the OnPrem target, while the split among them still follows prior
bookings:

```python
def gate_for(group):
    if group["product"] == "OnPrem":
        return [bfr.MetricSpec("onprem_seats", columns=["onprem_seats"])]
    return None                                    # no gate for Cloud

quotas, _ = bfr.cascade_many(
    hierarchy, targets, group_keys=["product"], target_col="target",
    taxonomy=taxonomy, metrics=[bookings], gate_metrics=gate_for)
onprem = quotas[(quotas["product"] == "OnPrem") & (quotas["quarter"] == "FY27-Q1")]
assert onprem.set_index("node_id").loc["rep_02", "base_quota"] == 0
```

A gated team's share flows to its eligible sibling teams. If every child
of a funded node is gated, the default (`gate_fallback="redistribute"`)
relaxes the gate at that level as a last resort, so the money still
reaches leaves and the plan still sums to the target.
`gate_fallback="error"` raises `GateAllocationError` instead.

## New hires and leaves with no history

A leaf whose metrics are all zero gets zero by default — the library does
not invent a share for it. `rep_08` above was hired last week and has no
history:

```python
quotas, _ = bfr.cascade_many(
    hierarchy, targets, group_keys=["product"], target_col="target",
    taxonomy=taxonomy, metrics=[bookings])
cloud_q1 = quotas[(quotas["product"] == "Cloud") & (quotas["quarter"] == "FY27-Q1")]
assert cloud_q1.set_index("node_id").loc["rep_08", "base_quota"] == 0
```

To give flagged new hires an equal share first — the target divided by
the number of eligible leaves in the whole cascade — and split the rest
by metric, flag them in the hierarchy table:

```python
quotas, _ = bfr.cascade_many(
    hierarchy, targets, group_keys=["product"], target_col="target",
    taxonomy=taxonomy, metrics=[bookings],
    brand_new_col="is_new", new_ic_attr="_is_brand_new")
cloud_q1 = quotas[(quotas["product"] == "Cloud") & (quotas["quarter"] == "FY27-Q1")]
print(cloud_q1.set_index("node_id").loc[["rep_07", "rep_08"],
                                        ["base_quota", "allocation_reason"]])
```

The `allocation_reason` column says which rule gave each node its share
(`new_ic_carve_out` here), and a `ZeroMetricAllocationWarning` reports how
much money went to leaves with no metric signal. Pass
`new_ic_scope="siblings"` to measure the equal share against the new
hire's own team instead of the whole cascade. To set one person's number
directly, use a [pin](adjusting.md).

## Add a hedge

```python
hedged, _ = bfr.cascade_many(
    hierarchy, targets, group_keys=["product"], target_col="target",
    taxonomy=taxonomy, metrics=[bookings], hedge_multiplier=1.05)
show(hedged, col="cascaded_quota")
```

`base_quota` still sums to the target at every level. `cascaded_quota`
carries 5% extra at each management level, compounding down the tree.
`bfr.HedgeByDepth` sets a different rate per level; a dictionary sets it
per node. See [Concepts](concepts.md#hedge-base-and-cascaded-amounts).

## Guarantee a minimum (floors)

A floor is an amount a leaf receives before the remainder is split by
metric. Put the floor in a column of the hierarchy table:

```python
with_floor = hierarchy.assign(min_quota=20_000.00)
floored, _ = bfr.cascade_many(
    with_floor, targets, group_keys=["product"], target_col="target",
    taxonomy=taxonomy, metrics=[bookings], floor_col="min_quota")
leaves = floored[floored["is_leaf"]]
assert (leaves["base_quota"] >= 20_000.00).all()
```

If the floors of a cascade add up to more than its target, the default is
to raise `FloorError`. `on_floor_exceeds_target="scale"` shrinks the
floors pro rata instead.

## Negative targets

A negative target row — a churn or contraction allowance, for example —
raises `NegativeTargetError` by default, because cascading it by accident
is rarely what was meant. To cascade it with its sign kept:

```python
churn = pd.DataFrame([("Cloud", "FY27-Q1", -120_000.00)],
                     columns=["product", "quarter", "target"])
signed, _ = bfr.cascade_many(
    hierarchy, churn, group_keys=["product"], target_col="target",
    taxonomy=taxonomy, metrics=[bookings], sign_policy="signed")
assert round(signed[signed["is_leaf"]]["base_quota"].sum(), 2) == -120_000.00
```

`sign_policy="nonnegative"` sets negative rows aside in the
dropped-targets report instead.

## Start from an existing allocation

If last year's plan, or a spreadsheet, already holds a number per leaf,
load it instead of cascading. The result has the same shape as a cascade
output, so pins, `verify` and everything downstream work on it:

```python
existing = pd.DataFrame(
    [("AMER", "East", "T1", "Cloud", 300_000.00), ("AMER", "East", "T2", "Cloud", 200_000.00),
     ("AMER", "West", "T3", "Cloud", 500_000.00)],
    columns=["region", "team", "territory", "product", "amount"])
loaded = bfr.from_leaves(existing, taxonomy=["region", "team", "territory"],
                         value_col="amount", group_keys=["product"])
print(loaded[["level", "node_id", "base_quota"]].to_string(index=False))
```

`bfr.to_leaves(frame)` goes the other way: a flat table of the leaves
with one column per ancestor level.

## Building the metric table from account data

If your numbers live at account level, `bfr.build_leaf_metrics` rolls
them up to the leaf using an account-to-leaf map, reports coverage, and
refuses to proceed if too many accounts are unmapped. See the
[API reference](api.md#build_leaf_metrics).

## What can go wrong, and what you see

| Situation | Default behaviour |
|---|---|
| A group has targets but no rows in the hierarchy table | Skipped with a warning; listed with `return_dropped=True`. `on_error="raise"` fails fast. |
| Every metric is zero for a whole cascade | Equal split, flagged in `allocation_reason`, with a `ZeroMetricAllocationWarning`. `weight_fallback=` gives an explicit ladder of alternatives. |
| A metric column holds text such as `"1,200"` or `"$500"` | Coerced to a number; values that cannot be read warn and count as missing. |
| The same name appears at two levels (a team called `East` under a region called `East`) | Renamed with a suffix and a warning. `on_collision="error"` raises. |
| Negative target | `NegativeTargetError` unless `sign_policy` says otherwise. |

All library warnings derive from `bfr.BFRWarning` and all structured
errors from `bfr.BFRError`, so they can be filtered or caught as a group.
