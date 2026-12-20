# Pipeline and forecast checks

Two smaller tools sit beside the target-setting flow. Both work on a
single tree built with `SalesHierarchy`.

## Is there enough pipeline behind each target?

`PipelineAdjuster` compares each node's target with its open pipeline and
classifies the coverage. It can also move target, within limits, from
under-covered reps to well-covered teammates.

```python
import pandas as pd
import b2b_revenue_forecasting as bfr

reps = pd.DataFrame(
    [("Global", "AMER", "rep_01", 900_000, 2_400_000),
     ("Global", "AMER", "rep_02", 600_000,   300_000),
     ("Global", "EMEA", "rep_03", 750_000, 1_900_000),
     ("Global", "EMEA", "rep_04", 250_000,   900_000)],
    columns=["company", "region", "rep", "prior_bookings", "open_pipeline"])

tree = bfr.SalesHierarchy()
tree.from_dataframe(reps, path_cols=["company", "region", "rep"],
                    metrics_cols=["prior_bookings", "open_pipeline"])
quotas = bfr.QuotaCascader(tree).cascade_quota(
    "Global", 2_000_000.0, verbose=False,
    metrics=[bfr.MetricSpec("prior_bookings", columns=["prior_bookings"])])

adjuster = bfr.PipelineAdjuster(tree, quotas, pipeline_attr="open_pipeline")
thresholds = {"_default": {"healthy": 2.0, "at_risk": 1.0}}   # pipeline ÷ target

diagnosis = adjuster.diagnose(thresholds)
print(diagnosis.head(7).to_string(index=False))
```

Thresholds are coverage ratios — pipeline divided by target — and can be
set per region; nodes inherit from the nearest ancestor that has one.

```python
rebalanced = adjuster.adjust(mode="redistribute", coverage_thresholds=thresholds,
                             max_adjustment_pct=0.20)
assert round(rebalanced["AMER"], 2) == round(quotas["AMER"], 2)   # team totals hold
```

`mode="flag_only"` returns the targets unchanged, for review.
`mode="redistribute"` moves target between the reps of each manager,
capped at `max_adjustment_pct` per rep, and never changes a manager's
total. `locked_nodes` exempts named reps. For the output of
`cascade_many`, `bfr.adjust_many` does the same across every cascade.

## Correcting manager forecast bias

Some managers habitually commit low and beat it; others commit high.
`CommitReconciler` measures each manager's historical ratio of actual to
committed and applies it to their current commit.

```python
history = pd.DataFrame({
    "Manager_ID":               ["mgr_a", "mgr_a", "mgr_b", "mgr_b"],
    "Historical_Commit":        [200_000, 250_000, 300_000, 350_000],
    "Historical_Actual_Closed": [300_000, 375_000, 270_000, 280_000]})

reconciler = bfr.CommitReconciler(history)
print(reconciler.reconcile_forecast("mgr_a", current_commit=100_000))   # 150000.0
print(reconciler.reconcile_forecast("mgr_a", 100_000, machine_forecast=120_000))
```

`mgr_a` has closed 1.5 times their commit on average, so a commit of
100,000 is read as 150,000. With `machine_forecast`, the result is the
average of the bias-corrected commit and the model's number.

This is a deliberately simple correction. It does not model seasonality,
deal stage or pipeline age.
