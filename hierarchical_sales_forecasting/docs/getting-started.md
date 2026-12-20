# Getting started

This page takes you from an empty environment to a checked set of
targets. It assumes you know pandas and nothing about this library.

## Install

```bash
pip install b2b-revenue-forecasting
```

Optional extras:

| Extra | Adds | Needed for |
|---|---|---|
| `[solver]` | SciPy | `solve_pins`, `suggest_tie_out`, `TargetPlan.apply` |
| `[parquet]` | pyarrow | `publish(formats=("parquet",))` |
| `[all]` | both | |

```python
import b2b_revenue_forecasting as bfr
print(bfr.__version__)
```

## The two tables you bring

Everything starts from two DataFrames.

**1. The hierarchy table** — one row per lowest-level unit (a rep or a
territory). It has one column per level of the org, top to bottom, plus
the numbers you want to split by.

```python
import pandas as pd

reps = pd.DataFrame(
    [("Global", "AMER", "East",  "rep_01", 900_000, 40, 120),
     ("Global", "AMER", "East",  "rep_02", 600_000, 35,   0),
     ("Global", "AMER", "West",  "rep_03", 750_000, 50, 300),
     ("Global", "AMER", "West",  "rep_04", 250_000, 20,  80),
     ("Global", "EMEA", "North", "rep_05", 500_000, 30,  60),
     ("Global", "EMEA", "North", "rep_06", 400_000, 45,   0),
     ("Global", "EMEA", "South", "rep_07", 300_000, 25, 200)],
    columns=["company", "region", "team", "rep",
             "prior_bookings", "accounts", "onprem_seats"])
```

The level columns (`company`, `region`, `team`, `rep`) are called the
**taxonomy**. The other columns are **metrics**.

> Reading a CSV where a region is literally called `NA`? Use
> `pd.read_csv(path, keep_default_na=False)`, or pandas will turn it into
> a missing value.

**2. The targets table** — one row per number you were handed.

```python
targets = pd.DataFrame(
    [("Cloud",  "FY27-Q1", 1_000_000.00), ("Cloud",  "FY27-Q2", 1_200_000.00),
     ("OnPrem", "FY27-Q1",   400_000.00), ("OnPrem", "FY27-Q2",   350_000.00)],
    columns=["product", "quarter", "target"])
```

Targets here are per product and per quarter. The hierarchy table needs a
`product` column too, so the library knows which reps sell which product.
In this example every rep sells both:

```python
hierarchy = reps.merge(pd.DataFrame({"product": ["Cloud", "OnPrem"]}), how="cross")
```

## Cascade

```python
quotas, weights = bfr.cascade_many(
    hierarchy, targets,
    group_keys=["product"],
    target_col="target",
    taxonomy=["company", "region", "team", "rep"],
    metrics=[bfr.MetricSpec("prior_bookings", columns=["prior_bookings"], weight=0.7),
             bfr.MetricSpec("accounts",       columns=["accounts"],       weight=0.3)],
)
```

What each argument means:

| Argument | Meaning |
|---|---|
| `group_keys` | Columns present in **both** tables. Each distinct combination gets its own cascade — here one per product. |
| `target_col` | The column of `targets` that holds the amount. |
| `taxonomy` | The level columns, top of the tree first. |
| `metrics` | What to split by. Each `MetricSpec` names a column and a relative weight. Here a rep's share is 70% driven by prior bookings and 30% by account count. |

Any other column of `targets` (here `quarter`) is carried through: each
quarter is cascaded with the same weights and labelled in the output.

> **One tree, no segments?** `group_keys` needs at least one column. Use
> the top taxonomy column — `group_keys=["company"]` — and put the same
> `company` value on each target row.

## Read the output

`cascade_many` returns two frames.

`quotas` has one row per node per target row — every rep, every team,
every region, and the top, for each product and quarter:

```python
cols = ["product", "quarter", "level", "node_id", "parent", "base_quota"]
print(quotas.query("product == 'Cloud' and quarter == 'FY27-Q1'")[cols].to_string(index=False))
```

| Column | Meaning |
|---|---|
| `node_id`, `parent`, `level`, `depth`, `is_leaf` | Where the row sits in the tree |
| `base_quota` | The node's share of the target. Parents equal the sum of their children. |
| `cascaded_quota` | `base_quota` plus any over-assignment buffer (see [hedge](concepts.md#hedge-base-and-cascaded-amounts)). Equal to `base_quota` when no hedge is set. |
| `share_of_parent`, `share_of_pool` | The node's fraction of its parent, and of the whole target |
| `allocation_reason` | Why the node got its share: `metric`, or a fallback such as an equal split when no metric had signal |

`weights` records which metrics were used for each cascade and their
normalised share, so the split can be audited later.

To get only the lowest level as a flat table:

```python
leaf_table = bfr.to_leaves(quotas)
print(leaf_table.head(3).to_string(index=False))
```

## Check it

```python
checks = bfr.verify(quotas, targets, target_col="target")
print(checks[["check", "expected", "actual", "status"]].to_string(index=False))
assert checks.attrs["ok"]
```

`verify` compares the plan with the targets you were given at zero
tolerance, in whole cents: every product-and-quarter total, the grand
total, and parent-equals-children at every level.

## Where next

- [Cascading targets](cascading.md) — hedges, eligibility gates, new
  hires, minimums, negative targets, and starting from an allocation you
  already have.
- [Adjusting a plan](adjusting.md) — hold a node at an agreed number and
  see who absorbed the difference.
- [People, phasing and policies](people.md) — months, and a target per
  person.
