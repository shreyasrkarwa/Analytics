# Upgrading

The package is pre-1.0. A minor release (0.46 → 0.47) may change a
default; a patch release (0.47.0 → 0.47.1) does not. This page lists the
changes that can alter results or raise where earlier code ran silently.
The [changelog](../CHANGELOG.md) has everything else.

To make a job fail at import time on an unexpected build:

```python
import b2b_revenue_forecasting as bfr
bfr.require(">=0.47")
```

## 0.47.0

Four defaults changed. In each case the old behaviour could produce a
plan that did not add up, or hide a decision, without saying so.

| Area | Before | Now | To get the old behaviour |
|---|---|---|---|
| Negative targets | Zeroed or sign-flipped without notice | `sign_policy="error"` raises `NegativeTargetError` | No equivalent is offered. Use `sign_policy="signed"` to cascade them or `"nonnegative"` to set them aside in a report. |
| Rounding | Each row rounded to 2 decimals on its own, so levels could differ by cents | Whole units with largest-remainder allocation: every level ties exactly | `unit=None` or `rounding="independent"` |
| Leaves with no metric signal, when `metrics=` is given | Given an equal "new hire" share within their sibling group | Get zero unless you opt in | `new_ic_rule="all_metrics_zero", new_ic_scope="siblings"` |
| `apply_pins(on_overshoot=)` | `"allow"`: returned a frame whose totals no longer added up, with a warning | `"error"`: raises `PinConflictError` and changes nothing | `"report"` returns the input untouched with the report. `"allow"` is a deprecated alias of `"report"`; `"scale_pins"` is now `"scale_approved_pins"`. |

### What to check after upgrading

1. Run your pipeline. A `NegativeTargetError` or `PinConflictError` that
   was not there before points at a case the old version handled silently.
   Decide what should happen and say so with the argument in the table.
2. Compare leaf amounts with the previous run. Differences of a cent or
   two per row are the rounding change. To keep published numbers where
   they are still a valid rounding, pass the published frame as
   `reference=` to `cascade_many`.
3. Look for leaves that dropped to zero. They had no metric signal and
   used to receive an equal share. `allocation_reason` on each row tells
   you which rule applied.

### Additions

0.47.0 also added, without changing existing behaviour: exact-unit
arithmetic throughout, floors, cross-measure identities, signed cascades,
locks, the joint solver (`solve_pins`), the adjustment ledger and
`explain`, uplift layers, phasing, the person layer (`Assignments`,
`assign_targets`, `TargetPolicy`, `manager_targets`), `verify`, `publish`
and the `TargetPlan` facade. Each is covered in the guides linked from
the [documentation index](index.md).

## Earlier versions

Releases before 0.47 added features without changing defaults in ways
that alter results. Their notes are in the [changelog](../CHANGELOG.md)
and, at length, in [Feature notes by release](feature-notes-by-release.md).
