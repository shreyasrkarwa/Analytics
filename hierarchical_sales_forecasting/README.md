# b2b-revenue-forecasting

**Turn a company revenue target into territory and person targets that add up exactly.**

[![PyPI](https://img.shields.io/pypi/v/b2b-revenue-forecasting.svg)](https://pypi.org/project/b2b-revenue-forecasting/)
[![Python](https://img.shields.io/pypi/pyversions/b2b-revenue-forecasting.svg)](https://pypi.org/project/b2b-revenue-forecasting/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A Python library for sales and revenue operations teams who set targets
("quotas") across an org hierarchy. You give it the hierarchy, the
numbers you plan to, and the top-level targets. It gives you a target for
every node — region, team, territory, person — with every parent equal to
the sum of its children, to the cent.

```
company targets ──► territory targets ──► adjustments ──► monthly phasing ──► person targets ──► checked, published plan
                    cascade_many          apply_pins       phase              assign_targets     verify · publish
```

## Why use it

Most target plans start as a spreadsheet and break in the same places.
This library handles each of them:

| Spreadsheet problem | What the library does |
|---|---|
| Rounding leaves the plan a few cents or dollars off the board number | Allocates in whole cents, so every level ties out exactly |
| "Give this rep exactly 300k" silently breaks the team total | A pin moves the difference onto named absorbers and records every row it touched |
| Nobody can say why a territory's number changed | Every adjustment lands in a ledger; `explain` gives one row per node and cause |
| Mid-year hires, leavers and shared territories are handled by hand | Person targets are derived from a dated roster with proration and ramp rules |
| The plan that was approved is not the plan that was loaded | `verify` is a zero-tolerance gate; `publish` writes a checksummed bundle |

## Install

```bash
pip install b2b-revenue-forecasting
```

Python 3.8 or newer; depends on pandas, numpy and networkx. Two optional
extras: `pip install "b2b-revenue-forecasting[solver]"` adds SciPy for the
joint constraint solver, and `[parquet]` adds Parquet output.

## A first plan

Seven reps in two regions, two products, two quarters. Split each target
by a blend of last year's bookings and account count.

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

quotas, weights = bfr.cascade_many(
    hierarchy, targets,
    group_keys=["product"],                       # one cascade per product
    target_col="target",
    taxonomy=["company", "region", "team", "rep"],  # top of the tree to the bottom
    metrics=[bfr.MetricSpec("prior_bookings", columns=["prior_bookings"], weight=0.7),
             bfr.MetricSpec("accounts",       columns=["accounts"],       weight=0.3)],
)

print(quotas.query("product == 'Cloud' and quarter == 'FY27-Q1'")
            [["level", "node_id", "parent", "base_quota"]].to_string(index=False))
```

```text
  level node_id parent  base_quota
company  Global    NaN  1000000.00
 region    AMER Global   650523.99
 region    EMEA Global   349476.01
   team    East   AMER   374163.45
   team   North   EMEA   262107.01
   team   South   EMEA    87369.00
   team    West   AMER   276360.54
    rep  rep_01   East   217014.80
    rep  rep_02   East   157148.65
    ...
```

A regional VP wants `rep_03` at exactly 300,000 for Cloud in Q1. That is
more than the whole West team holds, so the library refuses to guess and
says what the options are. Choosing `absorb="nearest"` takes the
difference from the nearest part of the tree that has room, and the
ledger shows who paid for it:

```python
pin = bfr.Pin("rep_03", 300_000.00,
              scope={"product": "Cloud", "quarter": "FY27-Q1"}, ref="VP-ask-1")

adjusted, report = bfr.apply_pins(quotas, [pin], absorb="nearest")
print(bfr.ledger(adjusted)[["node", "origin", "before", "after", "delta"]].to_string(index=False))

checks = bfr.verify(adjusted, targets, target_col="target", pins=[pin])
assert checks.attrs["ok"]          # every total, every level, and the pin all tie
```

```text
  node      origin    before     after     delta
rep_01      absorb 217014.80 203303.91 -13710.89
rep_02      absorb 157148.65 147220.08  -9928.57
rep_03        user 204309.40 300000.00  95690.60
rep_04      absorb  72051.14      0.00 -72051.14
  West auto_parent 276360.54 300000.00  23639.46
```

The Cloud Q1 total is still exactly 1,000,000.00.

## What is in the box

| Step | You want to… | Use | Guide |
|---|---|---|---|
| 1 | Split targets down a hierarchy by one or more metrics | `cascade_many`, `QuotaCascader`, `MetricSpec` | [Cascading targets](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/cascading.md) |
| 2 | Start from an allocation you already have | `from_leaves`, `to_leaves` | [Cascading targets](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/cascading.md#start-from-an-existing-allocation) |
| 3 | Hold nodes at agreed numbers, move money between nodes | `Pin`, `Lock`, `apply_pins`, `transfer`, `redistribute`, `solve_pins` | [Adjusting a plan](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/adjusting.md) |
| 4 | See what changed and why | `ledger`, `explain` | [Adjusting a plan](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/adjusting.md#see-what-changed-and-why) |
| 5 | Add an over-assignment buffer or an uplift layer | `hedge_multiplier`, `HedgeByDepth`, `apply_uplift` | [Concepts](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/concepts.md#hedge-base-and-cascaded-amounts) |
| 6 | Split quarters into months | `phase` | [People, phasing and policies](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/people.md) |
| 7 | Turn territory targets into person targets | `Assignments`, `assign_targets`, `TargetPolicy`, `manager_targets` | [People, phasing and policies](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/people.md) |
| 8 | Prove the plan ties out, then hand it over | `verify`, `publish` | [Verify and publish](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/verify-and-publish.md) |
| 9 | Check targets against pipeline; correct forecast bias | `PipelineAdjuster`, `CommitReconciler` | [Pipeline and forecast checks](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/pipeline-and-forecast.md) |

`TargetPlan` runs steps 1 to 8 as one object. The complete worked example
— 12 territories, about 20 people, a joiner, a leaver, a shared
territory, a vacancy, an overlay specialist and a manager tier — is
[`examples/end_to_end_people.py`](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/examples/end_to_end_people.py).

## Documentation

- [Getting started](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/getting-started.md) — the input tables, a first cascade, how to read the output
- [Concepts](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/concepts.md) — the vocabulary, in plain words
- [Cascading targets](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/cascading.md) · [Adjusting a plan](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/adjusting.md) · [People, phasing and policies](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/people.md) · [Verify and publish](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/verify-and-publish.md) · [Pipeline and forecast checks](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/pipeline-and-forecast.md)
- [API reference](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/api.md) — every public function and class
- [Upgrading](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/upgrading.md) — defaults that changed between versions
- [Changelog](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/CHANGELOG.md)

The code samples in this README and in the guides run as part of the test
suite, so they stay in step with the code.

## What it does not do

- **It does not design territories.** Deciding which accounts belong to
  which territory, and balancing them, is the job of the companion package
  [`b2b-territory-optimization`](https://pypi.org/project/b2b-territory-optimization/).
  Its output is the hierarchy this package reads.
- **It does not predict revenue.** Despite the package name, the core of
  the library is target allocation. The two forecasting helpers
  (`PipelineAdjuster`, `CommitReconciler`) check a plan against pipeline
  and correct for manager forecast bias.
- **It does not calculate commission.** It produces the targets that a
  compensation system pays against.

## Compatibility and versioning

Python 3.8+ · pandas 1.3 to 3.x · numpy 1.19 to 2.x · networkx 2.5 to 3.x.
The package is typed (`py.typed`).

The version is pre-1.0, so a minor release can change a default. Each
such change is listed in [Upgrading](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/upgrading.md).
To make a pipeline fail early on the wrong build:

```python
import b2b_revenue_forecasting as bfr
bfr.require(">=0.47")
```

## Citing

The allocation method is described in: Karwa, S. (2026). *Graph-Theoretic
Approaches to Hierarchical Revenue Target Allocation in B2B Enterprises: A
Methodological Framework.* SSRN Working Paper.
<https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6456999>

## Contributing and licence

Bug reports and pull requests are welcome through
[GitHub issues](https://github.com/shreyasrkarwa/Analytics/issues); see
[CONTRIBUTING](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/CONTRIBUTING.md).
Released under the [MIT licence](https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/LICENSE).
