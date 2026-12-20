"""
b2b_revenue_forecasting — turn top-level revenue targets into territory and
person targets that add up exactly.

The planning cycle, and the function for each step::

    cascade_many      split targets down an org hierarchy by one or more metrics
    from_leaves       ... or start from an allocation you already have
    apply_pins        hold nodes at agreed numbers (Pin) or freeze a team (Lock)
    transfer          move money between nodes; also redistribute, reallocate
    solve_pins        satisfy many overlapping constraints at once  [solver extra]
    ledger, explain   what changed, and why
    apply_uplift      a stretch layer on top of the plan
    phase             quarters into months
    assign_targets    territory targets to people, from a dated roster
    apply_policies    proration and ramp for joiners and movers
    manager_targets   roll-ups for the people who lead each node
    verify            zero-tolerance check that everything ties out
    publish           a reproducible, checksummed bundle
    TargetPlan        all of the above as one object

A first cascade::

    import pandas as pd
    import b2b_revenue_forecasting as bfr

    reps = pd.DataFrame(
        [("Global", "AMER", "rep_01", 900_000), ("Global", "AMER", "rep_02", 600_000),
         ("Global", "EMEA", "rep_03", 500_000)],
        columns=["company", "region", "rep", "prior_bookings"])
    targets = pd.DataFrame({"company": ["Global"], "quarter": ["Q1"],
                            "target": [1_000_000.00]})

    quotas, weights = bfr.cascade_many(
        reps, targets, group_keys=["company"], target_col="target",
        taxonomy=["company", "region", "rep"],
        metrics=[bfr.MetricSpec("prior_bookings", columns=["prior_bookings"])])

``quotas`` has one row per node. ``base_quota`` is the node's share;
every parent equals the sum of its children, in whole cents.

Amounts are held as integer units (cents by default), every function
returns a new frame, and anything that would produce a plan that does not
add up raises a ``BFRError`` instead of returning it.

Guides and the API reference are in the ``docs/`` folder of the source
repository; ``help(bfr.<name>)`` gives the full parameter list of any
function. ``bfr.require(">=0.47")`` fails fast on the wrong build.
"""
from b2b_revenue_forecasting.hierarchy import SalesHierarchy, HierarchyValidationError
from b2b_revenue_forecasting.quota_cascader import (
    QuotaCascader,
    GateAllocationError,
    HedgeByDepth,
)
from b2b_revenue_forecasting.commit_reconciler import CommitReconciler
from b2b_revenue_forecasting.pipeline_adjuster import PipelineAdjuster
from b2b_revenue_forecasting.metric_spec import MetricSpec
from b2b_revenue_forecasting.batch import (
    cascade_many,
    cascade_levels,
    route_targets,
    rollup_metrics,
    reconcile,
    adjust_many,
    Identity,
)
from b2b_revenue_forecasting.pins import Pin, apply_pins, redistribute, concentrate, enforce_identities, reallocate, resplit_by_metric, validate_pins, transfer, fit_constraints
from b2b_revenue_forecasting.pin_api import Lock, ledger, carry_forward
from b2b_revenue_forecasting.errors import (
    BFRWarning, ZeroMetricAllocationWarning, NegativeTargetWarning,
    IdentityBreakWarning, ZeroBaselineWarning, BFRError,
    NegativeTargetError, PinConflictError, EmptyScopeError, FloorError,
    PolicyError, VerificationError, CrosswalkError,
    VersionRequirementError,
)
from b2b_revenue_forecasting.leaves import from_leaves, to_leaves
from b2b_revenue_forecasting.solve import solve_pins, suggest_tie_out
from b2b_revenue_forecasting.verify import verify
from b2b_revenue_forecasting.uplift import apply_uplift, pins_to_base, UpliftRule
from b2b_revenue_forecasting.migrate import build_crosswalk, remap
from b2b_revenue_forecasting.inputs import build_leaf_metrics
from b2b_revenue_forecasting.phasing import phase
from b2b_revenue_forecasting.explain import explain
from b2b_revenue_forecasting.people import (
    Assignments, PersonTargets, RoleAdapter, register_role, assign_targets,
    manager_targets, apply_roster_changes, person_bridge,
)
from b2b_revenue_forecasting.policies import (
    TargetPolicy, StartCutoff, Proration, apply_policies,
)
from b2b_revenue_forecasting.publish import publish
from b2b_revenue_forecasting.plan import TargetPlan
from b2b_revenue_forecasting._version import __version__, require

__all__ = [
    "SalesHierarchy", "HierarchyValidationError", "QuotaCascader",
    "GateAllocationError", "HedgeByDepth", "CommitReconciler",
    "PipelineAdjuster", "MetricSpec",
    # territory stage
    "cascade_many", "cascade_levels", "route_targets", "rollup_metrics",
    "reconcile", "adjust_many", "Identity", "from_leaves", "to_leaves",
    "build_leaf_metrics",
    # pins, locks, solver
    "Pin", "Lock", "apply_pins", "redistribute", "concentrate",
    "enforce_identities", "reallocate", "validate_pins", "transfer",
    "fit_constraints", "resplit_by_metric", "solve_pins", "suggest_tie_out",
    "ledger", "carry_forward", "explain", "build_crosswalk", "remap",
    # uplift, phasing
    "apply_uplift", "pins_to_base", "UpliftRule", "phase",
    # people
    "Assignments", "PersonTargets", "RoleAdapter", "register_role",
    "assign_targets", "manager_targets", "apply_roster_changes",
    "person_bridge", "TargetPolicy", "StartCutoff", "Proration",
    "apply_policies",
    # gates and publication
    "verify", "publish", "TargetPlan",
    # errors and warnings
    "BFRWarning", "ZeroMetricAllocationWarning", "NegativeTargetWarning",
    "IdentityBreakWarning", "ZeroBaselineWarning", "BFRError",
    "NegativeTargetError", "PinConflictError", "EmptyScopeError",
    "FloorError", "PolicyError", "VerificationError", "CrosswalkError",
    "VersionRequirementError",
    "require", "__version__",
]
