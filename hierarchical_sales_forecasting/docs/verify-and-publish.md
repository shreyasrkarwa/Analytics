# Verify and publish

A plan is finished when it can be proved to add up and can be handed
over in a form nobody has to re-check. `verify` does the first, `publish`
the second.

```python
import pandas as pd
import b2b_revenue_forecasting as bfr

reps = pd.DataFrame(
    [("Global", "AMER", "East",  "T1", 900_000), ("Global", "AMER", "East",  "T2", 600_000),
     ("Global", "AMER", "West",  "T3", 750_000), ("Global", "AMER", "West",  "T4", 250_000)],
    columns=["company", "region", "team", "territory_id", "prior_bookings"])
hierarchy = reps.merge(pd.DataFrame({"product": ["Cloud", "OnPrem"]}), how="cross")
targets = pd.DataFrame(
    [("Cloud", "FY27-Q1", 1_000_000.00), ("OnPrem", "FY27-Q1", 400_000.00)],
    columns=["product", "period", "target"])

quotas, _ = bfr.cascade_many(
    hierarchy, targets, group_keys=["product"], target_col="target",
    taxonomy=["company", "region", "team", "territory_id"],
    metrics=[bfr.MetricSpec("prior_bookings", columns=["prior_bookings"])])

pin = bfr.Pin("T1", 400_000.00, scope={"product": "Cloud", "period": "FY27-Q1"}, ref="REQ-1")
adjusted, _ = bfr.apply_pins(quotas, [pin])
```

## Verify

```python
checks = bfr.verify(adjusted, targets, target_col="target",
                    marginals=["product"], pins=[pin])
print(checks[["check", "expected", "actual", "gap", "status"]].to_string(index=False))
assert checks.attrs["ok"]
```

`verify` returns one row per check with the expected value, the actual
value, the gap and a status of `ok` or `FAIL`. `checks.attrs["ok"]` is
the overall verdict. The tolerance is zero and the comparison is done in
whole cents, so a plan that is one cent out fails.

What is checked depends on what you pass:

| Pass | Checks added |
|---|---|
| *(always)* | Every parent equals the sum of its children, at every level |
| `targets` | Each target row's total, and the grand total |
| `marginals=["product", ...]` | Each listed dimension ties on its own |
| `pins=[...]`, `locks=[...]` | Each pin and lock is at its amount |
| `floors="column"` | No leaf is below its floor |
| `identities=[...]` | Cross-measure identities such as total = new + renewal |
| `excluded={"col": [...]}` | Matching leaves hold exactly zero |
| `signed=False` | No leaf is negative |
| `people=person_targets` | Person targets plus withheld amounts equal each territory, cell by cell and month by month; counts agree; the numbers have not changed since people were attached |

To stop a pipeline on a failure, pass `raise_on_fail=True`
(`VerificationError` carries the failing rows), or check
`checks.attrs["ok"]` yourself.

`bfr.reconcile` is the older, lighter check: parent-and-child
conservation and hedge ratios, with a tolerance. Use `verify` for a
release gate.

## Publish

`publish` writes the plan as a folder of files plus a manifest. It runs
the checks you give it first and writes **nothing** if any fail.

```python
manifest = bfr.publish("fy27-plan", territory=bfr.to_leaves(adjusted),
                       ledger=bfr.ledger(adjusted), checks=checks)
print(sorted(manifest["files"]))
print(manifest["run_id"])
```

With person targets, pass `people=`; with a `TargetPlan`, call
`plan.publish(path, people=people)` and the plan supplies the rest.

| File | Contents |
|---|---|
| `territory.csv` | Territory targets |
| `person.csv` | One row per person and period |
| `person_detail.csv` | Person × territory × cell × month |
| `withheld.csv` | Territory money no person carries, with the reason |
| `managers.csv` | Manager roll-ups |
| `bridge.csv` | The step-by-step explanation of each person's number |
| `ledger.csv` | Every adjustment and its cause |
| `verify.csv` | The checks that were run and their results |
| `manifest.json` | A checksum, row count and total for every file; the run id; the package version; checksums of the inputs |

Three properties matter for a hand-over:

- **Reproducible.** Rows are sorted, columns are in a fixed order, money
  is written with a fixed number of decimals and nothing time-dependent is
  recorded. The same inputs give byte-identical files and the same
  `run_id`, so a re-run can be compared with a diff.
- **Fail-closed.** If a check fails nothing is written. To publish anyway,
  pass `override_reason="..."`; the reason is recorded in the manifest.
- **IDs only.** Person files carry opaque ids and amounts. Any other
  column — a name, an email, a free-text note — is dropped and listed in
  the manifest. Pass `id_only=False` to keep them.

`formats=("csv", "parquet")` also writes Parquet (needs the `[parquet]`
extra).
