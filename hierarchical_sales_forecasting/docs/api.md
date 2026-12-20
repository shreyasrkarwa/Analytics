# API reference

Generated from the docstrings of version 0.47.0 by `docs/_build_api_reference.py`. Do not edit by hand.

Everything here is importable from the top level:

```python
import b2b_revenue_forecasting as bfr
```

For a guided introduction see [Getting started](getting-started.md); for the vocabulary see [Concepts](concepts.md).

## Contents

**[Build a plan](#build-a-plan)** — Describe the hierarchy and split targets down it.  
[`cascade_many`](#cascade_many) · [`MetricSpec`](#metricspec) · [`HedgeByDepth`](#hedgebydepth) · [`Identity`](#identity) · [`SalesHierarchy`](#saleshierarchy) · [`QuotaCascader`](#quotacascader) · [`cascade_levels`](#cascade_levels) · [`from_leaves`](#from_leaves) · [`to_leaves`](#to_leaves) · [`build_leaf_metrics`](#build_leaf_metrics) · [`route_targets`](#route_targets) · [`rollup_metrics`](#rollup_metrics)

**[Adjust a plan](#adjust-a-plan)** — Hold numbers, move money, and record what changed.  
[`Pin`](#pin) · [`Lock`](#lock) · [`apply_pins`](#apply_pins) · [`validate_pins`](#validate_pins) · [`solve_pins`](#solve_pins) · [`suggest_tie_out`](#suggest_tie_out) · [`transfer`](#transfer) · [`redistribute`](#redistribute) · [`concentrate`](#concentrate) · [`reallocate`](#reallocate) · [`resplit_by_metric`](#resplit_by_metric) · [`enforce_identities`](#enforce_identities) · [`fit_constraints`](#fit_constraints) · [`ledger`](#ledger) · [`explain`](#explain) · [`carry_forward`](#carry_forward) · [`build_crosswalk`](#build_crosswalk) · [`remap`](#remap)

**[Layers: uplift and phasing](#layers-uplift-and-phasing)** — Derive published layers from the base plan.  
[`apply_uplift`](#apply_uplift) · [`UpliftRule`](#upliftrule) · [`pins_to_base`](#pins_to_base) · [`phase`](#phase)

**[People](#people)** — Turn territory targets into person and manager targets.  
[`Assignments`](#assignments) · [`RoleAdapter`](#roleadapter) · [`register_role`](#register_role) · [`assign_targets`](#assign_targets) · [`PersonTargets`](#persontargets) · [`TargetPolicy`](#targetpolicy) · [`StartCutoff`](#startcutoff) · [`Proration`](#proration) · [`apply_policies`](#apply_policies) · [`manager_targets`](#manager_targets) · [`apply_roster_changes`](#apply_roster_changes) · [`person_bridge`](#person_bridge)

**[Check and publish](#check-and-publish)** — Prove the plan ties out and hand it over.  
[`verify`](#verify) · [`reconcile`](#reconcile) · [`publish`](#publish) · [`TargetPlan`](#targetplan)

**[Pipeline and forecast](#pipeline-and-forecast)** — Compare targets with pipeline; correct forecast bias.  
[`PipelineAdjuster`](#pipelineadjuster) · [`adjust_many`](#adjust_many) · [`CommitReconciler`](#commitreconciler)

**[Errors, warnings and version](#errors-warnings-and-version)** — Everything the library raises or warns with.  
[`BFRError`](#bfrerror) · [`NegativeTargetError`](#negativetargeterror) · [`PinConflictError`](#pinconflicterror) · [`EmptyScopeError`](#emptyscopeerror) · [`FloorError`](#floorerror) · [`PolicyError`](#policyerror) · [`VerificationError`](#verificationerror) · [`CrosswalkError`](#crosswalkerror) · [`GateAllocationError`](#gateallocationerror) · [`HierarchyValidationError`](#hierarchyvalidationerror) · [`VersionRequirementError`](#versionrequirementerror) · [`BFRWarning`](#bfrwarning) · [`ZeroMetricAllocationWarning`](#zerometricallocationwarning) · [`NegativeTargetWarning`](#negativetargetwarning) · [`IdentityBreakWarning`](#identitybreakwarning) · [`ZeroBaselineWarning`](#zerobaselinewarning) · [`require`](#require) · [`__version__`](#__version__)

## Build a plan

Describe the hierarchy and split targets down it.

### cascade_many

```text
cascade_many(
    hierarchy_df: pd.DataFrame,
    target_df: pd.DataFrame,
    group_keys: List[str],
    target_col: str,
    taxonomy: List[str],
    metrics: Union[List[MetricSpec], Callable[[Dict[str, Any]], Optional[List[MetricSpec]]], None] = None,
    gate_metrics: Union[List[MetricSpec], Callable[[Dict[str, Any]], Optional[List[MetricSpec]]], None] = None,
    hedge_multiplier: Union[float, Dict[str, float]] = 1.0,
    suggest_config: Optional[Dict[str, Any]] = None,
    weights_mode: str = 'global',
    level_names: Optional[List[str]] = None,
    brand_new_col: Optional[str] = None,
    metadata_cols: Optional[List[str]] = None,
    on_error: str = 'skip',
    on_collision: str = 'suffix',
    verbose: bool = False,
    return_dropped: bool = False,
    attach_metrics: Union[bool, List[str]] = False,
    *,
    sign_policy: str = 'error',
    unit: Optional[float] = 0.01,
    rounding: str = 'largest_remainder',
    tie_break: str = 'stable',
    floor_col: Optional[str] = None,
    floors: Optional[pd.DataFrame] = None,
    on_floor_exceeds_target: str = 'error',
    identities: Optional[List[Identity]] = None,
    shared_weights_across: Optional[List[str]] = None,
    weight_fallback: Optional[List[Any]] = None,
    fallback_scope: str = 'cascade',
    return_provenance: bool = True,
    reference: Optional[pd.DataFrame] = None,
    keep_unaffected: bool = True,
    pool_map: Union[Mapping[str, Mapping[Any, Any]], Callable[[Dict[str, Any]], Any], None] = None,
    pool_col: str = 'pool_id',
    exclusive_pools: Optional[List[Any]] = None,
    excluded: Optional[Dict[str, list]] = None,
    pending: str = 'block_and_report',
    allocate_at: str = 'top_down',
    rollup_levels: Optional[List[str]] = None,
    metrics_by_group: Optional[Mapping[Any, List[MetricSpec]]] = None,
    metrics_by_group_keys: Optional[List[str]] = None,
    **cascade_kwargs: Any,
) -> Union[Tuple[pd.DataFrame, pd.DataFrame], Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]
```

Cascade many targets across many segment combinations in one call.

<details><summary>Full description and parameters</summary>

```text
For each unique combination of `group_keys` found in `target_df`:
  1. `hierarchy_df` is filtered to that combination (on whichever
     group_keys exist as hierarchy_df columns),
  2. a SalesHierarchy is built ONCE (with all validation/coercion),
  3. weights are resolved (fixed `metrics`, or suggested via
     `suggest_config` — see `weights_mode`),
  4. EVERY matching `target_df` row is cascaded against that prepared
     hierarchy — so extra target_df columns (e.g. fiscal_quarter)
     act as sub-targets and reuse the prepared group
     ("prepare once / cascade many").

Parameters
----------
hierarchy_df : pd.DataFrame
    Long frame with taxonomy columns + metric/gate columns, one row
    per leaf (rep/territory). May also carry the group_key columns
    used to slice it (e.g. sales_motion, product_line).
target_df : pd.DataFrame
    One row per cascade to run: group_key columns + `target_col`.
    Any OTHER columns (e.g. fiscal_quarter) are treated as
    sub-target identifiers — passed through to the output so each
    cascade's rows are fully tagged.
group_keys : list[str]
    Columns defining a combination. Every group_key must exist in
    target_df; those that also exist in hierarchy_df are used to
    filter it. The taxonomy root column may be one of them (typical:
    ["sales_motion", "product_line", "regional"]).
target_col : str
    Column in target_df holding the dollar target for that cascade.
taxonomy : list[str]
    Hierarchy columns from root to leaf, passed to
    SalesHierarchy.from_dataframe(path_cols=...).
metrics : list[MetricSpec] | callable, optional
    Fixed metric slate used for every combination. A STATIC list is
    mutually exclusive with `suggest_config`.

    Mixed strategies (v0.19.0): pass a CALLABLE that
    returns a fixed slate — honored verbatim — or None to fall
    through. Since v0.33.0 the callable receives the
    FULL cascade identity: group keys AND every sub-target column
    (e.g. sales_motion, fiscal_quarter), evaluated per target
    row, with values passed VERBATIM (never case-normalized). Per-sub-target routing is therefore just the
    mapping pattern below. With `suggest_config` present, None means "use the
    suggested weights for this combination" (global or per_group
    per `weights_mode`); without it, None means the legacy
    '_Attainment' path, matching cascade_quota(metrics=None)::

        ONPREM_ONLY = [MetricSpec('onprem_seats', direction='proportional',
                              weight=1.0)]
        cascade_many(...,
            metrics=lambda g: (ONPREM_ONLY
                               if g['sales_motion'] == 'Migration'
                               else None),
            suggest_config=dict(...), weights_mode='per_group')

    Errors raised by the callable follow `on_error` (skip +
    dropped-targets frame, or raise).
gate_metrics : list[MetricSpec] | callable, optional
    Gate metrics, passed straight to cascade_quota. All
    gate_fallback semantics (v0.5.0) apply; override the fallback
    via **cascade_kwargs (e.g. gate_fallback="strand_at_root").

    Conditional gating (v0.15.0): pass a CALLABLE that
    returns the gate list (or None for "no gates"). Since v0.33.0 it receives the FULL cascade identity (group keys +
    sub-target columns, verbatim) and is evaluated per target
    row — gates only where the policy says so::

        gate_metrics=lambda g: (
            [MetricSpec('onprem_seats', columns=['onprem_seats'])]
            if g['sales_motion'] == 'Migration' else None)

    A mapping-style policy is the same thing via dict.get::

        BY_TYPE = {'Migration': [MetricSpec('onprem_seats',
                                            columns=['onprem_seats'])]}
        gate_metrics=lambda g: BY_TYPE.get(g['sales_motion'])

    If the callable raises for a combination, that combination is
    handled per `on_error` (skip + dropped-targets frame, or raise).

    Family/edition entitlement bridges (e.g. a Cloud
    product gating on its OnPrem counterpart's seats) are a RECIPE,
    not an API: compute the bridged column in pandas (consumer-
    owned edition map; sum-vs-max is your catalog decision) and
    gate on it here. See README "Recipes"; pinned by
    tests/test_family_bridge_recipe.py.
hedge_multiplier : float | dict | HedgeByDepth
    Passed to cascade_quota. A HedgeByDepth spec is
    resolved against EACH combination's freshly built hierarchy —
    the only way to express a per-level hedge here, since node ids
    are never visible to the caller. E.g.
    HedgeByDepth(from_leaves={1: 1.10, 2: 1.05}). The un-hedged
    base layer is always included in the output (base_quota
    column).
suggest_config : dict, optional
    Enables data-driven weights via MetricSpec.suggest_weights.
    Shape: {"target_column": str, "candidate_metrics": [...],
            ...any other suggest_weights kwargs}.
    Mutually exclusive with `metrics`.

    Direction-mismatch warnings in per_group mode (v0.27.0): unless you explicitly set
    warn_on_direction_mismatch here, per-combination warnings are
    summarized into ONE batch-level warning ("metric X in N/M
    combinations"), with per-combo detail in
    attrs['combo_report']. Explicit True keeps per-group warnings;
    explicit False silences everything — the report column is
    populated either way.
weights_mode : str
    "global" (default) — suggest once on the FULL hierarchy_df and
    reuse for every combination. "per_group" — re-suggest on each
    combination's slice (weights adapt to the segment; slower).
    Ignored when `metrics` is given.
level_names : list[str], optional
    Human-readable names per depth (see quotas_to_dataframe).
    Defaults to `taxonomy`.
brand_new_col : str, optional
    Passed to from_dataframe for each slice; combine with
    new_ic_attr='_is_brand_new' in **cascade_kwargs.
metadata_cols : list[str], optional
    Columns carried through to the LEAF rows of quotas_long_df — and despite the name, that includes METRIC columns: list `employee_count` here and every leaf row
    carries its value, so pipeline-coverage / capacity analysis
    needs no re-join against the source frame. Carried columns are
    excluded from AUTO metric ingestion, but explicit MetricSpecs
    still resolve them (they remain node attributes) — so a column
    can drive the cascade AND ride along in the output; cascade
    numbers are identical either way (pinned by test). Non-leaf
    rows show NaN: these are leaf-grain values.

    Key identities (the footgun): a HIERARCHY LEAF is
    identified by the deepest taxonomy column (plus any group_keys
    that exist in hierarchy_df); a CASCADE ROW is identified by
    group_keys + sub-target columns (e.g. fiscal_quarter). Columns
    that live only in target_df (a sales type not present in
    hierarchy_df) are NOT valid join keys for leaf-grain data.
attach_metrics : bool | list[str]
    Explainability rollups. True — every numeric
    metadata_cols column gets a ``<col>_subtree`` companion holding
    each node's subtree aggregate (sum over descendant leaves) for
    its cascade; or pass an explicit list of carried columns. Thin
    wrapper over rollup_metrics(). The carried columns
    themselves stay leaf-grain (NaN on managers).
on_error : str
    "skip" (default) — a failing combination emits a warning and is
    excluded from the outputs; a summary warning lists all failures
    at the end. "raise" — re-raise the first failure immediately.
return_dropped : bool
    When True, a THIRD frame is returned containing every target_df
    row that was dropped (its combination failed / had no hierarchy
    branch), with all original columns plus a `reason` column —
    so dropped money is data, not log noise. The same
    rows are ALWAYS attached as
    quotas_long.attrs['dropped_targets'] (as a list of record
    dicts — reconstruct with pd.DataFrame(...)), regardless of
    this flag. Feed the frame to route_targets() to place the
    money on chosen recipients.

    The output also carries .attrs['cascade_row_keys'] (v0.21.0): the exact columns identifying one cascade
    (group_keys + sub-target columns). apply_pins reads it when
    row_keys= is omitted, so pins Just Work on this frame even
    when metadata_cols add per-node columns.

    And .attrs['combo_report'] (v0.27.0): one record per
    group-key combination — skipped + reason, targets_matched,
    rows_produced, n_gated_nodes, gate_relaxed, unallocated_total,
    weights_source ('fixed' | 'policy' | 'suggested_global' |
    'suggested_per_group' | 'default_attainment'),
    direction_mismatches and degenerate_fallback.
    Reconstruct with pd.DataFrame(q.attrs['combo_report']) — the
    batch run, auditable at a glance.
on_collision : str
    Passed to from_dataframe (v0.6.0 duplicate-level policy).
verbose : bool
    Passed to cascade_quota (default False here — batch runs would
    otherwise print one weights table per combination).
**cascade_kwargs
    Any other cascade_quota argument (new_ic_attr, new_ic_rule,
    new_ic_overrides, gate_fallback, ...).

Returns
-------
(quotas_long_df, weights_long_df)
    quotas_long_df — one row per (cascade, node): group_keys +
        sub-target columns + node_id, parent, depth, level, is_leaf,
        cascaded_quota, base_quota (un-hedged), hedge_buffer, and
        is_gated / gate_relaxed / is_unallocated when applicable.
    weights_long_df — one row per (combination, metric): group_keys
        + the normalized-weights table actually used. Empty when
        cascading via the legacy path (no metrics at all).

v0.47.0 additions (all keyword-only)
------------------------------------
sign_policy : "error" | "signed" | "nonnegative"
    "error" (default) raises NegativeTargetError listing the
    negative rows. "signed" cascades them with their sign preserved
    (children take the parent's sign; the brand-new carve-out is
    off for negative targets, so zero-weight leaves get exactly 0).
    "nonnegative" drops negative rows into the dropped-targets
    frame with reason="negative_target" — never a silent zero.
unit, rounding, tie_break
    Money is held in whole units (``unit=0.01`` -> cents) and each
    sibling set is split by the largest-remainder method against
    its parent's already-rounded units, so parent == sum(children)
    holds in integer units at every depth and the root equals the
    target. ``tie_break`` ("stable" = hierarchy order, "by_key" =
    node id, "largest_value") makes re-runs byte-identical.
    ``rounding="independent"`` or ``unit=None`` restores the
    pre-0.47 per-row round(x, 2); ``rounding="none"`` returns
    un-rounded floats.
floor_col, floors, on_floor_exceeds_target
    Committed reserves: each leaf gets at least its floor and only
    the remainder is split by strength. ``floor_col`` names the
    amount column — in ``hierarchy_df`` (leaf grain), or in a
    separate ``floors`` frame keyed by the leaf taxonomy column
    plus any cascade-identifying columns. A floor that matches no
    leaf / no cascade raises FloorError (never silently lost). A
    cascade whose floors exceed its target follows
    ``on_floor_exceeds_target``: "error" | "scale" (floors scaled
    pro rata to the target) | "report" (cascade without floors and
    list it). ``attrs['floor_report']`` records every cascade.
identities, shared_weights_across
    See :class:`Identity`. ``shared_weights_across=["component"]``
    guarantees one share vector across the values of those columns
    (they never slice the hierarchy); gaps and derived totals are
    reported in ``attrs['identity_report']``.
weight_fallback, fallback_scope, return_provenance
    An explicit fallback ladder tried when the primary metric has
    no signal: a MetricSpec (alternative metric), a list of
    group-key NAMES (the same metric aggregated at that coarser
    grain) or "equal". ``fallback_scope="cascade"`` picks one tier
    for a whole cascade, "siblings" per sibling set. Output gains
    ``weight_tier`` / ``weight_source`` / ``weight_value``.
reference, keep_unaffected
    Previously published frame: wherever a published cent is still
    a valid rounding of the new allocation it is reused, so
    unrelated leaves do not churn. ``attrs['reference_report']``
    lists every changed node with its cause.
pool_map, pool_col, exclusive_pools, excluded, pending
    Declarative routing. ``pool_map={col: {source: pool}}`` remaps
    target values (original kept in ``<col>__source``); a value
    mapped to None is a PENDING rule — blocked and reported
    (``attrs['blocked_targets']``) or raised (pending="error"). A
    callable returns the pool id written to ``pool_col``.
    ``exclusive_pools`` leaves belong to that pool only;
    ``excluded={col: [values]}`` pins matching leaves at 0.
    ``attrs['routing_summary']`` proves
    input == allocated + blocked + dropped, in units.
allocate_at, rollup_levels
    "leaf" allocates once across all leaves of a pool and derives
    every ancestor as an exact sum.
metrics_by_group
    ``{(key values...): [MetricSpec, ...]}`` keyed on
    ``metrics_by_group_keys`` (default ``group_keys``); None or "*"
    is a wildcard. Unmatched groups use ``metrics``. Output rows
    carry ``share_of_parent`` / ``share_of_pool`` from the actual
    normalised weights (share_of_pool x target == the un-rounded
    amount) and ``allocation_reason``.
```

</details>

### MetricSpec

```text
class MetricSpec(
    name: str,
    direction: str = 'proportional',
    weight: float = 1.0,
    lookback: int = 4,
    columns: Optional[List[str]] = None,
    aggregation: str = 'sum',
    impute_zeros: bool = True,
    gate_threshold: float = 0.0,
    gate_mode: str = 'gt',
) -> None
```

Specification for one metric's role in multi-metric cascading.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
name : str
    Friendly identifier for the metric (any string — e.g. "NetNewACV",
    "CloudSeats", "Renewals_Caught_Up", "Has_Cert_Coverage"). Used as
    the suffix for default column naming: "Q1_<name>", "Q2_<name>", ...
direction : str
    "proportional" — higher values pull MORE quota toward the node.
    "inverse"      — higher values pull LESS quota toward the node.
    Always a user decision; never inferred without explicit opt-in.
weight : float
    Non-negative importance weight. Weights across all metrics are
    normalized to sum=1 at cascade time, so absolute scale doesn't
    matter — only the ratio between metrics.

    How weights become influence
    ----------------------------------------
    Normalization happens across ACTIVE metrics only (weight > 0);
    inactive metrics contribute exactly 0. A metric's real influence
    is weight / sum(active weights), NOT its raw value:

        raw weights [1.0, 0.5, 0.0]  ->  shares [66.7%, 33.3%, 0%]
        raw weights [1.0, 0.98, 0.4, 0.067]
            -> 0.067 / 2.447 = 2.7% influence (not 6.7%!)

    Inspect the actual shares with MetricSpec.normalized_weights(specs)
    or cascader.weights_report (auto-printed before every verbose
    multi-metric cascade).
lookback : int
    Number of historical quarters to aggregate. Default 4.
columns : Optional[List[str]]
    Explicit list of dataframe / node-attribute column names for this
    metric. If None, defaults to [f"Q{i}_{name}" for i in 1..lookback].
    Use this when your column naming doesn't follow the Qi_<name>
    convention (e.g., a single LTM column).

    The name/columns contract
    ------------------------------------
    `name` is the metric's identity; `columns` is where its VALUES
    live. `resolved_columns()` is what the cascader actually reads:
      1. `columns` if you set it — always wins, end to end
         (including on specs returned by suggest_weights).
      2. Otherwise the Qi_<name> convention
         (Q1_<name> ... Q<lookback>_<name>).
      3. Since v0.7.1 the CASCADER adds a runtime fallback: if
         `columns` is unset and none of the Qi_<name> attributes
         exist on a leaf, it reads the attribute named exactly
         `<name>`. So a spec named "employee_count" finds a
         plain `employee_count` column with no extra code.
    Note: the `column=` field accepted by suggest_weights is the
    CORRELATION column (often an analysis-only helper like
    "CloudSeats_4Q_sum") and is intentionally never copied into
    `columns`.
aggregation : str
    How to fold the lookback columns: "sum" (default), "mean", or "last".
impute_zeros : bool
    If True (default), zero values within the lookback are imputed with
    the node's own non-zero average — mirroring the partial-history
    handling in the legacy single-metric path. Set False for metrics
    where zero is a meaningful value (rates, counts that legitimately
    can be zero, etc.). At runtime this is auto-disabled for any node-
    metric whose values are all booleans / 0-or-1, regardless of this
    setting.
```

</details>

| Member | Description |
|---|---|
| `format_normalized_weights(specs: List[MetricSpec], title: str = 'Multi-metric cascade — normalized weights:...` | Pretty-print the normalized-weights table as a string. Mirrors what QuotaCascader.cascade_quota(verbose=True) emits before the cascade runs. Useful when you want the same view in a notebook or report. |
| `normalized_weights(specs: List[MetricSpec]) -> pd.DataFrame` | Return a DataFrame showing each metric's input weight, the normalized share it actually contributes to the cascade, its direction, and whether it's active (weight > 0). |
| `resolved_columns() -> List[str]` | Return the column names this spec reads from: `columns` when set, else the Qi_<name> convention (Q1_<name> ... Q<lookback>_<name>). |
| `suggest_directions_and_weights(df: pd.DataFrame, target_column: str, candidate_metrics: List[Union[str, Dic...` | Exploratory helper — infer BOTH direction (from correlation sign) AND weight (from correlation magnitude). Use for sanity checks before locking in your domain-driven directions. |
| `suggest_weights(df: pd.DataFrame, target_column: str, candidate_metrics: List[Union[Dict[str, Any], MetricS...` | Suggest WEIGHTS (only) for user-declared MetricSpecs by correlating each metric with a designated target column. |

### HedgeByDepth

```text
class HedgeByDepth(
    from_leaves: Optional[Dict[int, float]] = None,
    from_root: Optional[Dict[int, float]] = None,
    default: float = 1.0,
)
```

Depth-keyed hedge specification. Pass as cascade_quota(hedge_multiplier=...) — or through cascade_many, where it is the ONLY way to express a per-level hedge, because the batch API builds each combination's hierarchy internally and node ids are never visible to the caller.

<details><summary>Full description and parameters</summary>

```text
The spec is resolved against whatever graph the cascader holds, at
cascade time, into an ordinary per-node dict — so all downstream
behavior (base layer, audit columns, reconciliation) is identical
to passing that dict yourself.

Parameters
----------
from_leaves : Optional[Dict[int, float]]
    Keyed by a manager's distance to its FARTHEST descendant leaf:
    1 = deepest manager (all/some children are ICs), 2 = one level
    above, ... This is the natural basis for policies like
    "front-line managers hedge 10%, their directors 5%":
    {1: 1.10, 2: 1.05}. Leaves themselves never carry a hedge
    (hedges apply when a node distributes to its children).
from_root : Optional[Dict[int, float]]
    Keyed by distance from the root (root = 0), i.e. the same
    numbers SalesHierarchy.node_depths() returns. In jagged
    hierarchies (ICs at different depths) this is NOT equivalent to
    from_leaves — pick the basis that matches your policy.
default : float
    Multiplier for nodes matched by neither mapping. Default 1.0
    (no hedge).

If a node is matched by BOTH mappings, the two multipliers COMPOSE
(multiply) — they are independent policies. At least one mapping
must be provided; all multipliers must be > 0.

Example
-------
>>> cascade_many(..., hedge_multiplier=HedgeByDepth(
...     from_leaves={1: 1.10, 2: 1.05},   # deepest mgr 10%, next 5%
... ))
```

</details>

| Member | Description |
|---|---|
| `resolve(graph: networkx.classes.digraph.DiGraph) -> Dict[str, float]` | Materialize this spec into a per-node {node_id: multiplier} dict for the given DAG. Called automatically by cascade_quota; public so consumers can inspect the mapping a given graph would get. |

### Identity

```text
class Identity(
    total: str,
    components: List[str],
    measure_col: str,
    mode: str = 'derive_total',
    tolerance: float = 0.0,
    residual_to: Optional[str] = None,
) -> None
```

A cross-measure identity ``total = sum(signed components)``.

<details><summary>Full description and parameters</summary>

```text
``measure_col`` names the target_df column holding the measure
(e.g. "component"); ``components`` carry their own signs in the
data (churn rows are negative), so the identity is a plain sum.

mode
    "derive_total" (default) — cascade the components, then derive
        the total per node as an exact integer-unit sum. A source
        row for ``total`` is used only to detect BRIDGE GAPS, which
        are reported and cascaded as their own
        ``<total>__bridge_gap`` component so nothing is hidden.
    "check" — cascade everything independently and report per-node
        gaps beyond ``tolerance``.
    "constrain" — the cascaded total is authoritative; each node's
        gap is pushed into ``residual_to`` (default: the first
        component), keeping every measure tree-consistent.
```

</details>

| Member | Description |
|---|---|
| `gap_name` |  |

### SalesHierarchy

```text
class SalesHierarchy()
```

Models a B2B Enterprise Org Chart as a Directed Acyclic Graph (DAG). Allows for flexible node depths (e.g., Global -> Region -> L2 Manager -> L1 Manager -> IC).

| Member | Description |
|---|---|
| `add_edge(parent_id: str, child_id: str)` | Creates a direct reporting relationship. |
| `add_node(node_id: str, attributes: Dict[str, Any] = None)` | Adds an entity (e.g., IC, Manager, or Region) to the reporting DAG. |
| `from_dataframe(df: pd.DataFrame, path_cols: List[str], metrics_cols: List[str] = None, brand_new_col: str =...` | Builds the hierarchy flexibly from a flattened organizational DataFrame. `path_cols` should outline the hierarchy from root to IC, e.g., ['Global', 'Region', 'Second Level Manager', 'First Level Manager', 'IC']. Because the algorithm loops sequentially, it nat… |
| `get_children(node_id: str) -> List[str]` | Returns direct reports of a given node. |
| `get_leaves(node_id: str) -> List[str]` | Returns all ICs (leaf nodes) reporting up under this node. |
| `hierarchy` | Alias for `.graph`. Some consumers naturally reach for `hierarchy.hierarchy` because QuotaCascader historically used that name internally — both now work, `.graph` is canonical. |
| `leaves(root: str = None) -> List[str]` | All leaf (IC) nodes. With `root`, only leaves under that node (same as get_leaves); without, every leaf in the hierarchy. |
| `managers(root: str = None) -> List[str]` | All non-leaf nodes (anyone with at least one direct report). With `root`, only managers strictly under that node. |
| `node_depths() -> Dict[str, int]` | Depth of every node from the root(s); roots are depth 0. Nodes reachable from multiple roots keep their shallowest depth. Handy for per-level hedging or custom per-depth reports. |
| `roots() -> List[str]` | Nodes with no parent (usually exactly one: the global root). |
| `validate() -> 'SalesHierarchy'` | Assert the graph is a DAG. Raises HierarchyValidationError naming the offending cycle (or self-loop) if not; returns self so it can be chained. Called automatically at the end of from_dataframe; call it manually after building a hierarchy via add_edge(). |

### QuotaCascader

```text
class QuotaCascader(hierarchy)
```

| Member | Description |
|---|---|
| `cascade_proportional(root_node: str, macro_target: float, metric: Optional[str] = None, metrics: Optional[D...` | Deterministic "proportional-to-metric" cascade: split the target across children in proportion to a chosen metric (or a fixed-weight blend) — no correlation, no target column, works at any slice size including n=1/2. |
| `cascade_quota(root_node: str, macro_target: float, hedge_multiplier: Union[float, Dict[str, float], HedgeBy...` | Distributes the macro_target from the root_node down to all descendants. |
| `gating_report(tolerance: float = 0.01) -> Dict[str, Any]` | One consolidated view of the most recent cascade's gating outcome — instead of assembling it from gated_nodes / gate_relaxed_nodes / unallocated / reconciliation_report by hand. |
| `hedge_ratios() -> Dict[str, float]` | Per-node hedge ratio (cascaded / base) from the most recent cascade. 1.0 where the base is 0. This is the factor that converts an EDITED base_quota back into the hedged layer. |
| `hierarchy` | Backward-compatible alias for `.graph`. `.graph` is the canonical name across the package; pre-v0.7.2 code that read `cascader.hierarchy` keeps working. |
| `quotas_diff_to_dataframe(original: Dict[str, float], adjusted: Dict[str, float], level_names: Optional[List...` | Compare two quota dicts (e.g., before vs after pipeline redistribution) and return a side-by-side DataFrame ready for CSV export. |
| `quotas_to_dataframe(quotas: Dict[str, float], level_names: Optional[List[str]] = None, unhedged_quotas: Uni...` | Convert a cascade_quota result dict into a tidy DataFrame ready to write to CSV (`.to_csv('cascaded_quotas.csv', index=False)`). |
| `reconciliation_report(quotas: Dict[str, float], target: Optional[float] = None, tolerance: float = 0.01, st...` | Per-depth reconciliation: asserts the cascade conserves the target at every level ( acceptance criterion). |
| `rehedge(edited_base: Dict[str, float]) -> Dict[str, float]` | Recompute the HEDGED layer from an edited base layer. |
| `to_html_dashboard(quotas: Dict[str, float], output_path: str, title: str = 'Quota Cascade Dashboard', macro...` | Generate a self-contained interactive HTML dashboard visualizing the cascade. Opens in any browser; no server required. Uses Chart.js loaded from CDN; cascade data is embedded inline as JSON. |

### cascade_levels

```text
cascade_levels(
    hierarchy_df: pd.DataFrame,
    root_targets: pd.DataFrame,
    taxonomy: List[str],
    target_col: str,
    level_kwargs: Optional[List[Dict[str, Any]]] = None,
    on_error: str = 'skip',
    return_dropped: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]
```

Multi-level cascade driver: cascade ONE LEVEL AT A TIME, threading level N's output into level N+1's targets, with different kwargs per transition — different metric blends, gates, hedges, pins, even suggest_config, at every level.

<details><summary>Full description and parameters</summary>

```text
result = cascade_levels(
        hierarchy_df, regional_targets,
        taxonomy=['regional', 'l3_region', 'l4_team',
                  'l5_rep_id'],
        target_col='nn_acv_target',
        level_kwargs=[
            dict(metrics=KW_SPECS),                      # d0 -> d1
            dict(metrics=KW_SPECS, hedge_multiplier=1.05),  # d1 -> d2
            dict(metrics=SEAT_SPECS,                     # d2 -> d3
                 gate_metrics=ONPREM_GATE,
                 new_ic_overrides={'East1-T4': 250_000}),
        ])

Diagnostics parity (v0.34.0): the output's .attrs carry
the per-transition weights_long, combo_report and id_map as records, each tagged with `transition` and `level` —
``pd.DataFrame(result.attrs['weights_long'])`` is the authoritative
all-transitions weights table (per-row provenance included).

Each transition is a cascade_many run with a two-column taxonomy
(every parent is its own root/combination) — the same "one-level
primitive" you can also call directly:
``cascade_many(df, targets, group_keys=[parent_col],
taxonomy=[parent_col, child_col], ...)``.

Mechanics
---------
- The BASE layer threads forward: level N children's base_quota
  becomes level N+1's targets, so each transition hedges only its
  own step (no hedge compounding across transitions) and base
  conservation holds per parent at every level.
- For non-leaf transitions, metric columns are aggregated per
  (parent, child) by SUM — identical to the cascader's leaf-summed
  rollups. Non-numeric columns are dropped from intermediate
  levels.
- Extra columns in root_targets (e.g. fiscal_quarter) are
  sub-target keys: they ride through every level and keep cascades
  separated, exactly as in cascade_many.
- Combinations that fail at any transition follow `on_error`; their
  target rows are collected (with a `level` column) into
  result.attrs['dropped_targets'] (records) and, with
  return_dropped=True, returned as a second frame.

Requirements
------------
- Child ids must be unique to one parent across the frame (usual
  qualified naming: 'Enterprise_EMEA_T1'). Ambiguous ids raise.
- Rows with a missing level value are excluded from that transition
  (with a warning) — for jagged hierarchies use the full-tree
  cascade_many instead.

Returns
-------
A tidy frame with one row per node at ITS level: `level` (taxonomy
column name), `depth` (level index), node_id, parent, is_leaf
(True only at the deepest level), base_quota, cascaded_quota, the
audit columns produced by that transition, and your key columns.
```

</details>

### from_leaves

```text
from_leaves(
    df: pd.DataFrame,
    taxonomy: List[str],
    value_col: str,
    group_keys: Optional[List[str]] = None,
    base_col: Optional[str] = None,
    metadata_cols: Optional[List[str]] = None,
    level_names: Optional[List[str]] = None,
    unit: float = 0.01,
) -> pd.DataFrame
```

Load an existing leaf allocation as a pinnable baseline.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
df : DataFrame
    One row per (group, leaf): the ``taxonomy`` columns (root ->
    leaf), ``group_keys`` identifying the cascade (product, period,
    measure ...), and the amount in ``value_col``.
taxonomy : list[str]
    Hierarchy columns from root to leaf. Each group must have exactly
    one root value.
value_col : str
    The (hedged, final) amount. Becomes ``cascaded_quota``.
group_keys : list[str]
    Columns identifying one cascade. Stamped on the result as
    ``attrs['cascade_row_keys']`` so ``apply_pins`` / ``transfer`` /
    ``reconcile`` need no ``row_keys=``.
base_col : str, optional
    Un-hedged amount. Defaults to ``value_col`` (no hedge), which
    also avoids every zero-baseline ratio warning.
metadata_cols : list[str], optional
    Leaf columns carried through (NaN on ancestors).

Returns
-------
A cascade_many-shaped frame: group keys, node_id, parent, depth,
level, is_leaf, cascaded_quota, base_quota, hedge_buffer. Parents
equal their rollups in whole units, and the leaf round trip is
identical in cents.
```

</details>

### to_leaves

```text
to_leaves(
    quotas_long: pd.DataFrame,
    value_col: str = 'base_quota',
    row_keys: Optional[List[str]] = None,
    path: bool = True,
    leaf_col: str = 'leaf_id',
    amount_col: str = 'amount',
    keep: Optional[List[str]] = None,
) -> pd.DataFrame
```

The leaf rows of a node frame as a flat allocation: cascade keys, ``leaf_col``, ``amount_col`` — plus, with ``path=True``, one column per ancestor level (named after the frame's ``level`` values, or ``depth_<d>``) holding the ancestor's node id. That is the frame ``solve_pins``, ``phase``, ``assign_targets`` and ``manager_targets`` work on.

### build_leaf_metrics

```text
build_leaf_metrics(
    entities: pd.DataFrame,
    entity_to_leaf: pd.DataFrame,
    key: str = 'entity_id',
    value_cols: Optional[List[str]] = None,
    grain: Optional[List[str]] = None,
    exclude: Union[pd.Series, Callable[[pd.DataFrame], pd.Series], Dict[str, list], None] = None,
    on_duplicate: str = 'error',
    min_coverage: float = 0.95,
    *,
    leaf_col: str = 'leaf_id',
    unit: float = 0.01,
) -> Tuple[pd.DataFrame, pd.DataFrame]
```

Build leaf weights from entity-level data (accounts, installed base, prior bookings) and an entity -> leaf map.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
entities : DataFrame
    ``key`` + ``value_cols`` (+ any extra ``grain`` dimensions such
    as product). Several rows per entity are fine.
entity_to_leaf : DataFrame
    ``key`` + ``leaf_col`` (+ ancestor columns named in ``grain``).
grain : list[str]
    Output grain; must include ``leaf_col``. Default ``[leaf_col]``.
exclude : mask | callable | {column: [values]}
    Entity rows to leave out (reported as ``excluded``).
on_duplicate : "error" | "flag"
    An entity mapped to two DIFFERENT leaves is a conflict: raise, or
    keep it out of the metrics and report it as ``conflict``.
    Exact duplicate map rows are harmless and dropped.
min_coverage : float
    Fail if mapped / (total - excluded) is below this for any value
    column.

Returns ``(leaf_metrics, coverage)``. ``coverage`` has one row per
value column with ``total == mapped + unmapped + excluded +
conflict`` to the unit, ``coverage`` and ``ok``.
```

</details>

### route_targets

```text
route_targets(
    targets: pd.DataFrame,
    quotas_long: pd.DataFrame,
    recipients: List[str],
    target_col: str,
    recipient_keys: Optional[Dict[str, Any]] = None,
    split: str = 'base_quota',
    rollup: bool = True,
    merge: bool = False,
    row_keys: Optional[List[str]] = None,
) -> pd.DataFrame
```

Route target rows onto named recipient nodes in a DIFFERENT part of the tree — e.g. carry Government+EMEA targets on six named Enterprise_EMEA reps, split by capacity, added on top of their normal quota, tagged with the original segment.

<details><summary>Full description and parameters</summary>

```text
Composes with cascade_many: run the batch, take the dropped-targets
frame, route it::

    quotas, weights, dropped = cascade_many(..., return_dropped=True)
    gov = dropped[dropped.reason.str.contains('no rows')]
    routed = route_targets(
        gov, quotas,
        recipients=['NORTH_T2', 'NORTH_T4', 'SOUTH_T3'],
        target_col='nn_acv_target',
        recipient_keys={'regional': 'Enterprise_EMEA'},
    )
    full = pd.concat([quotas, routed], ignore_index=True)

Mechanics (all on the BASE layer, by contract):
  - each target row's amount is split across `recipients` by their
    `split` values read from quotas_long (their existing base_quota
    by default — "proportional to capacity"),
  - each routed node's cascaded_quota is DERIVED from its own
    existing hedge ratio (cascaded/base), never re-hedged,
  - with rollup=True (default), ancestor rows are emitted too (base
    summed up each recipient's parent chain, hedged via each
    ancestor's ratio) so the routed slice reconciles at every depth,
  - every routed row carries ALL columns of its originating target
    row (group keys, fiscal_quarter, segment tags, ...) plus a
    `routed=True` marker — so the money stays attributable to the
    original segment after concatenation.

The result is ADDITIVE by construction: concatenate it to
quotas_long and aggregate by node to see combined carrying totals.
(For conditional exclusions — e.g. one rep must not carry Cloud
products — call route_targets twice with different `targets` filters
and `recipients` lists.)

Parameters
----------
targets : pd.DataFrame
    The target rows to route — typically (a filter of) the
    dropped-targets frame from cascade_many(return_dropped=True),
    but any frame with `target_col` works.
quotas_long : pd.DataFrame
    Output of cascade_many (or a quotas_to_dataframe result with
    the base/audit columns): supplies recipients' split weights,
    hedge ratios, and parent chains.
recipients : list[str]
    Leaf node_ids that will carry the money.
target_col : str
    Column in `targets` holding the dollar amount per row.
recipient_keys : Optional[Dict[str, Any]]
    Column=value filters applied to quotas_long first (e.g.
    {'regional': 'Enterprise_EMEA', 'fiscal_quarter': 1}). Required
    whenever a recipient matches MORE than one row (multiple
    combinations or sub-targets in the frame) — the weights and
    ratios must come from exactly one cascade snapshot.
split : str
    "base_quota" (default) — proportional to the recipients'
    existing un-hedged quota. "equal" — even split. Any other value
    must be a numeric column in quotas_long (e.g. a metadata
    capacity column). If the chosen values sum to <= 0, an equal
    split is used with a warning.
rollup : bool
    Emit ancestor rows (default True) so per-depth sums of the
    routed slice equal the routed amount.
merge : bool
    False (default) — return the routed rows only, tagged with the
    ORIGINAL target row's columns (the additive-overlay reading:
    the money stays attributable to the orphan segment as separate
    rows, and you concatenate yourself).

    True — return the FULL quotas frame with the routed
    dollars FOLDED into the matching tree rows, so node-grain
    consumers never see two rows for the same node. Mechanics:

    - each routed row ADOPTS the recipient-side identity first: the
      columns named in `recipient_keys` are overwritten with the
      recipient values (that is what makes the rows matchable — a
      Government orphan lands ON the Commercial rows it was routed
      to). The remaining target columns (e.g. fiscal_quarter) are
      kept as-is.
    - rows are matched on (node_id + cascade keys) — keys resolved
      exactly as everywhere else: explicit `row_keys` ->
      attrs['cascade_row_keys'] -> inference.
    - matched rows: base_quota / cascaded_quota summed (cascaded
      via each node's own ratio, so per-row hedge ratios are
      preserved and reconcile() stays clean); unmatched rows are
      appended and a warning names them.
    - provenance survives the fold: `routed=True` on every touched
      row, `routed_base_quota` holds the exact dollars added, and
      `routed_from` records the orphan identity that was adopted
      away (e.g. 'segment=Government').
    - derived columns are recomputed on touched rows: hedge_buffer,
      overassignment_pct, and share_of_parent (whole frame).
    - a per-row fold record lands in attrs['route_report'].

    merge=True requires rollup=True (folding leaves alone would
    break the parent/child identities it exists to protect).
row_keys : Optional[List[str]]
    Only used with merge=True: explicit cascade key columns for the
    fold match, overriding attrs['cascade_row_keys'] / inference.

Returns
-------
pd.DataFrame — with merge=False (default): routed rows only
(concatenate to quotas_long yourself), sorted by target row then
depth. With merge=True: the full merged quotas frame.
```

</details>

### rollup_metrics

```text
rollup_metrics(
    quotas_long: pd.DataFrame,
    metrics: Union[str, List[str]],
    agg: str = 'sum',
    row_keys: Optional[List[str]] = None,
) -> pd.DataFrame
```

Roll leaf-grain metric columns UP the tree on a cascade output: one new ``<metric>_subtree`` column per metric, holding each node's subtree aggregate for that cascade.

<details><summary>Full description and parameters</summary>

```text
"Does this team's pipeline cover its quota?" becomes::

    out = rollup_metrics(quotas_long, ['pipeline'])
    out['coverage'] = out['pipeline_subtree'] / out['base_quota']

Semantics
---------
- Aggregation runs over DESCENDANT LEAVES (frame-local: nodes with
  no children in the same cascade), so ``agg='mean'``/``'max'`` are
  well-defined — a manager's value is the mean/max of its leaf
  values, never a mean of means. ``'sum'`` (default) matches the
  cascader's own leaf-sum rollup semantics. Leaf rows carry their
  own value.
- The source columns are left untouched: carried metric columns
  (``metadata_cols``) stay leaf-grain with NaN on managers, per the
  v0.19.2 contract. NaN leaf values are skipped (all-NaN subtree
  -> NaN).
- Cascade identity comes from ``.attrs['cascade_row_keys']``
  (stamped by cascade_many/cascade_levels), else ``row_keys=``,
  else inference — and, as in apply_pins, a broken key set
  cannot corrupt silently: if any row's parent exists in the frame
  but not under the same cascade key, this raises naming the
  per-node columns poisoning the identity.

Parameters
----------
quotas_long : pd.DataFrame
    cascade_many / cascade_levels output (or any long frame with
    node_id, parent + the metric columns on leaf rows).
metrics : str | list[str]
    Column(s) to roll up. Must exist and be numeric.
agg : str
    'sum' (default), 'mean', 'max', or 'min' — over descendant
    leaf values.
row_keys : list[str], optional
    Columns identifying ONE cascade; rarely needed thanks to the
    attrs stamp.

Returns
-------
pd.DataFrame — a copy with the ``<metric>_subtree`` columns added.
```

</details>

## Adjust a plan

Hold numbers, move money, and record what changed.

### Pin

```text
class Pin(
    node: str,
    total: float,
    basis: str = 'base',
    scope: Optional[Dict[str, Any]] = None,
    exclude: Optional[List[str]] = None,
    *,
    ref: Optional[str] = None,
    meta: Optional[Dict[str, Any]] = None,
    tolerance: float = 0.0,
    allow_negative: bool = False,
    null: str = 'exact',
    coerce: Optional[Dict[str, Any]] = None,
    on_empty: str = 'error',
    base_version: Optional[str] = None,
    status: str = 'approved',
)
```

One aggregate pin: hold `node` (leaf OR manager) at an exact `total` across every cascade row it appears in.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
node : str
    Node id to pin. A manager pin rescales its whole subtree
    proportionally within each cascade (pin_type='subtree').
total : float
    The exact combined amount across all matched rows (>= 0).
basis : str
    "base" (default) — total refers to the un-hedged plan layer;
    hedged values derive from each row's own ratio. "cascaded" —
    total refers to the hedged layer; base derives by dividing the
    ratio back out.
scope : Optional[Dict[str, Any]]
    Column=value filters restricting WHICH of the node's rows count
    toward the total (e.g. {'fiscal_quarter': 1} pins Q1 only;
    unmatched rows are untouched).
exclude : Optional[List[str]]
    Node ids protected from this pin: siblings listed
    here never absorb the pin's delta, and descendants listed here
    keep their current values when the pinned subtree rescales
    (free siblings inside the subtree stretch to fill instead).
```

</details>

| Member | Description |
|---|---|
| `replace(**changes) -> 'Pin'` | A copy of this pin with some fields changed. |

### Lock

```text
class Lock(
    node: str,
    vector: Optional[pd.DataFrame] = None,
    grain: Optional[List[str]] = None,
    basis: str = 'base',
    version: Optional[str] = None,
    ref: Optional[str] = None,
    value_col: Optional[str] = None,
)
```

Freeze a node's ENVELOPE — its amount at every ``grain`` tuple — while its children stay editable inside it.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
node : str
    Node whose envelope is frozen.
vector : DataFrame, optional
    ``grain`` columns plus one amount column (``value_col``, default:
    the only non-grain column). ``None`` captures the node's CURRENT
    values. A grain tuple present in the data but absent from the
    vector is locked at 0 (zero tuples are constraints too).
grain : list[str]
    Columns identifying one tuple of the envelope (product, sales
    motion, period ...). Must be cascade-identifying columns.
basis : "base" | "uplifted"
    Which layer the amounts refer to. Locks are enforced on the base
    layer, so a base lock holds through any uplift.
version, ref : str, optional
    Audit identity. Conflicts are reported against ``ref``.
```

</details>

| Member | Description |
|---|---|
| `replace(**changes) -> 'Lock'` |  |

### apply_pins

```text
apply_pins(
    quotas_long: pd.DataFrame,
    pins: List[Pin],
    freeze_nodes: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
    on_missing: str = 'error',
    on_overshoot: str = 'error',
    hedge: Any = None,
    on_conflict: str = 'error',
    subset: Optional[List[str]] = None,
    *,
    absorb: str = 'siblings',
    max_absorb_level: Optional[str] = None,
    count_pinned_as_net: bool = True,
    locks: Optional[List[Lock]] = None,
    precedence: Tuple[str, ...] = ('lock', 'pin', 'floor'),
    on_error: str = 'raise',
    unit: Optional[float] = 0.01,
    allow_duplicate_refs: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]
```

Apply aggregate pins to a cascade_many output.

<details><summary>Full description and parameters</summary>

```text
The sibling-absorption mechanics (scopes, protection-aware subtree
rescale, remainder pins, hedge-ratio preservation, ``on_conflict``,
``subset`` fast path) are documented on
``pins._apply_pins_legacy`` and unchanged. v0.47.0 changes what
happens when the pins CANNOT be honoured and adds new ways to
absorb them.

on_overshoot  (default changed from "allow")
    "error" (default) — raise PinConflictError whenever the result
        would leave node != sum(children) or a pin off its total.
    "report" — return the UNMODIFIED input plus the report; never a
        partially applied frame. ("allow" is a deprecated alias.)
    "scale_approved_pins" — fit pins proportionally (the old
        "scale_pins", still accepted with a DeprecationWarning);
        every scaled pin shows requested vs effective in the report
        (status "scaled") and in the ledger.
    "rebalance" — unchanged.
    No setting returns an identity-broken frame.
absorb
    "siblings" (default) — unpinned same-parent siblings absorb.
        Offsetting pinned siblings net out first
        (``count_pinned_as_net``), so S1 +100 / S2 -100 is accepted
        with no change to anyone else.
    "nearest" — siblings absorb up to capacity; the overflow
        re-totals the parent (recorded as an ``auto_parent`` ledger
        row) and escalates to the nearest ancestor with free
        capacity. Reaching the root (or ``max_absorb_level``, or a
        lock) with money left raises.
    "pool" — absorb pro rata across the whole cascade's free leaves.
    <level name> — absorb pro rata across the pinned node's ancestor
        at that level.
    These modes run on a joint engine: pins are applied deepest
    first and netted per absorbing region, so the result does not
    depend on pin order.
locks, precedence
    ``Lock`` envelopes are equality constraints per cascade row:
    children of a locked node can be pinned as long as their sum
    stays inside it; nothing escalates through a lock. A pin on the
    locked node that disagrees with the envelope gets
    ``status="ignored_locked"``. Only the order
    ("lock", "pin", "floor") is supported.
on_error
    "raise" (default) or "collect" — return the unmodified input and
    a per-pin status table (ref, status, cell, residual, conflicts,
    hint) instead of raising.
unit
    Results are settled in whole units so parent == sum(children)
    in cents after the edit. ``None`` skips settlement.

Returns ``(edited_df, report)``. The report keeps its v0.46 columns
and gains ``ref`` and ``status``; ``feasible`` now means "the pin is
at its total and no identity is broken" (no more false alarms on
consistent nested pins). ``edited_df.attrs['ledger']`` holds the
adjustment ledger (see :func:`ledger`); frames with negative
cascades take ``Pin(..., allow_negative=True)``.
```

</details>

### validate_pins

```text
validate_pins(
    quotas_long: pd.DataFrame,
    pins: List[Pin],
    targets: Optional[pd.DataFrame] = None,
    target_col: Optional[str] = None,
    hedge: Any = None,
    row_keys: Optional[List[str]] = None,
    freeze_nodes: Optional[List[str]] = None,
    tolerance: float = 0.05,
    *,
    by: str = 'parent',
    locks: Optional[List[Lock]] = None,
    absorb: str = 'siblings',
) -> pd.DataFrame
```

Dry-run a pin batch without touching the frame.

<details><summary>Full description and parameters</summary>

```text
by="parent" (default) — the v0.44 feasibility table: one row per
    (cascade, parent) with capacity, slack and ``feasible`` (see
    ``pins._validate_pins_parent``).
by="pin" — one row per pin: ``pin_ref``, ``status`` ("ok",
    "conflict", "not_applied", "skipped", "ignored_locked" ...),
    ``cell``, ``residual``, ``conflicts`` (the other pins / locks in
    the conflicting set), ``hint`` and ``candidate_absorbers``.
    Every failure maps to input pin refs — nothing to parse out of
    an error string. ``locks`` / ``absorb`` are honoured exactly as
    ``apply_pins`` would.
```

</details>

### solve_pins

```text
solve_pins(
    leaves: pd.DataFrame,
    hard_keys: List[str],
    pins: Sequence[Pin],
    locks: Sequence[Lock] = (),
    floors_col: Optional[str] = None,
    eligibility_col: Optional[str] = None,
    objective: str = 'min_abs_deviation',
    unit: float = 0.01,
    time_limit_s: Optional[float] = None,
    backend: str = 'highs',
    *,
    value_col: Optional[str] = None,
    node_cols: Optional[List[str]] = None,
    priority: Tuple[str, ...] = ('lock', 'pin', 'floor'),
    floor_exceptions: Sequence[Any] = (),
    rounding_policy: str = 'exact',
    max_correction_per_pin: float = 0.99,
    fallback: str = 'local',
    reference: Optional[pd.DataFrame] = None,
    decompose: str = 'by_component',
    warm_start: Optional[pd.DataFrame] = None,
    n_jobs: int = 1,
    signed: bool = False,
) -> Tuple[pd.DataFrame, SolveReport]
```

Solve every pin, lock and floor of a plan JOINTLY, in whole units.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
leaves : DataFrame
    Leaf grain: the ``hard_keys``, any number of soft-split columns
    (segment, sub-region, team, leaf id ...) and the amount
    (``value_col``; default "amount", else "base_quota").
    ``bfr.to_leaves(quotas_long)`` produces it from a cascade.
hard_keys : list[str]
    The hard conservation grain. Every hard cell's total is
    conserved exactly; everything inside it is a recommendation that
    pins may reshape.
pins : list[Pin]
    ``Pin.node`` is matched against the soft-split columns
    (``node_cols``; default: every non-numeric, non-hard column) and
    ``Pin.scope`` narrows it — so pins on different splits may
    overlap freely. ``Pin("*", total, scope={...})`` pins a pure
    scope. ``Pin.tolerance`` bounds how far the effective total may
    sit from the requested one.
locks : list[Lock]
    Equality per ``Lock.grain`` tuple; never relaxed.
floors_col : str, optional
    Leaf floors (committed reserves). See ``priority``.
eligibility_col : str, optional
    Boolean column; False rows are frozen at their baseline.
objective
    "min_abs_deviation" (default), "min_relative_deviation",
    "proportional" (IPF preference, then nearest integers) or
    "min_changes_vs_reference" (stay on ``reference`` cents).
priority, floor_exceptions
    Only ("lock", "pin", "floor") is supported. A pin set BELOW the
    floors it covers raises with both refs unless its ref is listed
    in ``floor_exceptions``. A floor made unreachable by a
    combination of locks / pins yields — the report lists each
    ``floor_shortfall`` and what it ``yielded_to``.
rounding_policy, max_correction_per_pin
    "exact" — pins hold exactly (or within their own ``tolerance``).
    "min_correction" — every pin may move by up to its tolerance
    (default ``max_correction_per_pin``) and the TOTAL absolute
    correction is minimised first. Locks and hard cells never move.
fallback
    "local" (default) — an unsolvable component is left at its
    baseline and reported; the others still solve. "global" — raise
    PinConflictError.
reference, warm_start
    Previously published leaves. With
    ``objective="min_changes_vs_reference"`` unaffected leaves keep
    their published cents exactly. A ``warm_start`` that already
    satisfies a component is accepted without solving.
decompose
    "by_component" (default) solves independent groups of hard cells
    separately — a timeout fails closed for that component only.
    "by_hard_cell" pre-splits pins that span cells; "none" solves
    everything at once.

Returns
-------
(leaves_out, report)
    ``leaves_out`` — a copy with the solved amounts.
    ``report`` — one row per hard cell: status in {solved,
    unchanged, infeasible, timeout}, the minimal conflicting set
    (``conflict_pins`` / ``conflict_locks`` / ``conflict_floors``),
    ``residual`` and solve time; plus ``report.pins``,
    ``report.reconciliations``, ``report.floors``, ``report.ledger``
    and ``report.ok``.
```

</details>

### suggest_tie_out

```text
suggest_tie_out(
    leaves: pd.DataFrame,
    pins: Sequence[Pin],
    locks: Sequence[Lock] = (),
    floors_col: Optional[str] = None,
    hard_keys: Optional[List[str]] = None,
    adjustable: str = 'pins',
    method: str = 'pro_rata',
    *,
    unit: float = 0.01,
    value_col: Optional[str] = None,
    node_cols: Optional[List[str]] = None,
    signed: bool = False,
) -> pd.DataFrame
```

The minimal adjustments that make a pin batch feasible.

<details><summary>Full description and parameters</summary>

```text
adjustable="pins"
    method="min_abs" — the smallest total |delta| over all pins.
    method="pro_rata" — within each infeasible component, the pins
    in the minimal conflicting set are scaled by one common factor
    (the usual "tie out pro rata" a planner sends back for
    approval), rounded to units by largest remainder.
adjustable="unpinned"
    Pins stay as requested; the suggestion is the set of unpinned
    leaf movements that absorbs them (one row per leaf).

Locks, floors and hard-cell totals are never changed. Returns
``DataFrame[pin_ref, requested, suggested, delta, reason]``;
re-running ``solve_pins`` with the suggested totals is feasible.
```

</details>

### transfer

```text
transfer(
    quotas_long: pd.DataFrame,
    src: str,
    dst: str,
    amount: Optional[float] = None,
    to_total: Optional[float] = None,
    scope: Optional[Dict[str, Any]] = None,
    match_on: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]
```

Cell-matched dollar move between two nodes: "move $250,000 of OnPrem business from rep A to rep B" — where the money must stay in the SAME cell (sales type x product x quarter) on both sides. The missing fourth member of the move family:

<details><summary>Full description and parameters</summary>

```text
redistribute — empty a node across its siblings
  concentrate  — collapse siblings onto one node
  reallocate   — fractional multi-source moves, sibling-scoped
  transfer     — exact dollars, node to node (cross-parent fine),
                 every matched cell conserved across the pair

Unlike the other three, transfer is NOT pin sugar: pins let
siblings absorb deltas, but a transfer must move the money along
BOTH ancestor chains — src's parents drop by the amount, dst's
rise by it, netting to zero at any shared ancestor. So transfer
edits cells directly (route_targets-style algebra): the amount is
drawn across src's eligible cells proportional to what's there
(BASE layer), the IDENTICAL per-cell amount lands on dst's
matched rows, ancestor rows adjust per combo, and every touched
row's cascaded value re-derives from its OWN hedge ratio
(zero-baseline dst cells get the v0.40.0 derived ratio).
reconcile() stays clean by construction.

Parameters
----------
src, dst : str
    Node ids. May live under different parents, different
    regions, even different cascades (see match_on).
amount : float
    Dollars to move (BASE layer). Negative runs the move in
    reverse (dst -> src, scope then applying to dst's cells).
to_total : float
    Alternative to amount: the POST-move total of src's eligible
    cells ("EAST_T1 OnPrem must end at 163,779.42") —
    amount = eligible_total - to_total.
scope : Optional[Dict[str, Any]]
    Column=value filters choosing src's ELIGIBLE cells. Values
    may be scalars or collections
    ({'product_line': ONPREM_PRODUCTS} with a list works).
match_on : Optional[List[str]]
    Columns identifying "the identical cell" on dst. Defaults to
    the cascade keys — right whenever src and dst share cascades.
    When they live in DIFFERENT cascades (group keys differ),
    pass the sub-target/cell columns only. Every drawn cell must
    find exactly one dst row; misses raise naming the cells.

Returns
-------
(edited_df, report) — report has one row per matched cell:
match_on values, moved, src_before/after, dst_before/after,
exact (verified against the edited frame).
```

</details>

### redistribute

```text
redistribute(
    quotas_long: pd.DataFrame,
    from_node: str,
    to_nodes: Optional[List[str]] = None,
    weights: Union[str, Dict[str, float]] = 'proportional',
    scope: Optional[Dict[str, Any]] = None,
    freeze_nodes: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]
```

Move a node's ENTIRE (optionally scoped) quota to its siblings, reshaping source and destination subtrees at every depth.

<details><summary>Full description and parameters</summary>

```text
"MM_AMER_EAST gets zero Migration; move it to CENTRAL/WEST
proportionally" is::

    edited, report = redistribute(quotas_long, 'EAST',
                                  scope={'sales_motion': 'Migration'})

Custom split (the issue's `weights=`)::

    edited, report = redistribute(quotas_long, 'EAST',
                                  weights={'CENTRAL': .7, 'WEST': .3},
                                  scope={'sales_motion': 'Migration'})

This is a thin convenience over `apply_pins` — it writes the pins
for you (source pinned to $0, each destination pinned to
baseline + share x source), so it inherits the whole pin contract:
subtrees rescale at every depth, parents conserve, each row's
hedged value re-derives from its own hedge ratio, other
scopes untouched, frozen nodes never move, floors at $0. Siblings
that are neither source nor destination end EXACTLY at baseline
(sequential proportional absorption cancels — verified, not
assumed: the returned report checks it).

Parameters
----------
quotas_long : pd.DataFrame
    cascade_many output (or equivalent long frame).
from_node : str
    Source node (leaf or manager; not a root). Its scoped subtree
    goes to $0.
to_nodes : list[str], optional
    Restrict recipients. Default: every unfrozen sibling. Ignored
    for dict `weights` (the keys are the recipients).
weights : 'proportional' | 'equal' | dict[node, weight]
    How the source total splits across recipients.
    'proportional' (default) — by the recipients' baseline mix;
    'equal' — evenly; dict — explicit shares (normalized). All-zero
    recipient baselines fall back to equal, with a warning.
scope : dict, optional
    Column=value filters (Pin.scope): only matching cascades move.
freeze_nodes : list[str], optional
    Passed to apply_pins; frozen nodes are never recipients and
    never modified.
row_keys : list[str], optional
    Passed to apply_pins (rarely needed — cascade_many outputs
    carry .attrs['cascade_row_keys']).

Returns
-------
(edited_df, report)
    report — one row per involved node: node, role
    ('source'/'destination'/'bystander'), baseline_total,
    target_total, achieved_total, exact. Destinations land on
    their targets by construction; bystander rows verify the
    cancellation identity. Any inexact row warns.

Notes
-----
Recipients must be SIBLINGS of `from_node` (same parent) — moving
value across different parents changes both parents' totals, which
is route_targets' job, not a redistribution.
```

</details>

### concentrate

```text
concentrate(
    quotas_long: pd.DataFrame,
    to_node: str,
    from_nodes: Optional[List[str]] = None,
    scope: Optional[Dict[str, Any]] = None,
    freeze_nodes: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]
```

Collapse siblings' (scoped) quota ONTO one sibling, zeroing them — the inverse of `redistribute`.

<details><summary>Full description and parameters</summary>

```text
"All of CENTRAL's Migration lands on the CENTRAL6-MIGRATION team;
every other CENTRAL team = 0" is::

    edited, report = concentrate(quotas_long, 'CENTRAL6-MIGRATION',
                                 scope={'sales_motion': 'Migration'})

This is also the "route 100% of a parent's quota to a single
child" mode and the "concentrate a group onto one
team/subtree" helper: the survivor gets the FULL
parent pool (computed for you — no pre-computed hedged pool, no
sibling enumeration), nothing leaks, and because hedged values
re-derive from each row's own ratio the survivor carries the
hedged pool automatically. A manager destination is detected from
the graph (pin_type='subtree'), so team-vs-rep misclassification
of ids like 'WEST6-MIGRATION' cannot happen.

Thin sugar over `apply_pins`, exactly like `redistribute`: it pins
`to_node` to the summed scoped baseline of `to_node + from_nodes`
and pins each source to $0, so the whole pin contract applies —
source subtrees zero and the destination subtree grows AT EVERY
DEPTH (its internal mix preserved), the parent conserves, hedged
values re-derive from each row's own ratio, other scopes stay
untouched, frozen nodes never move. No per-rep pins, no `exclude`,
no hand-computed group total.

Parameters
----------
quotas_long : pd.DataFrame
    cascade_many output (or equivalent long frame).
to_node : str
    The sibling that receives the whole group total (not a root).
from_nodes : list[str], optional
    Which siblings to zero. Default: every unfrozen sibling of
    `to_node`. Siblings NOT listed become bystanders and are
    verified to stay exactly at baseline.
scope : dict, optional
    Column=value filters (Pin.scope): only matching cascades move.
freeze_nodes : list[str], optional
    Passed to apply_pins; frozen nodes are never zeroed and never
    modified (and are excluded from the default `from_nodes`).
row_keys : list[str], optional
    Passed to apply_pins (rarely needed — cascade_many outputs
    carry .attrs['cascade_row_keys']).

Returns
-------
(edited_df, report)
    report — one row per involved node: node, role
    ('destination'/'source'/'bystander'), baseline_total,
    target_total, achieved_total, exact. Any inexact row warns.

Notes
-----
Sources must be SIBLINGS of `to_node` (same parent) — pulling value
across different parents changes both parents' totals, which is
route_targets' job, not a concentration.
```

</details>

### reallocate

```text
reallocate(
    quotas_long: pd.DataFrame,
    sources: Union[str, List[str]],
    recipients: Optional[List[str]] = None,
    fraction: float = 1.0,
    weights: Union[str, Dict[str, float]] = 'proportional',
    scope: Optional[Dict[str, Any]] = None,
    freeze_nodes: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]
```

Generalized sibling move: take a FRACTION of one or more sources' (scoped) quota and hand it to named recipients under an explicit split — "cut 75% of these reps' Cloud quota and move it 60/40 to those two reps" is one call::

<details><summary>Full description and parameters</summary>

```text
edited, report = reallocate(
        quotas_long, sources=['r1', 'r2'], fraction=0.75,
        weights={'r3': 0.6, 'r4': 0.4},
        scope={'product_line': 'Cloud'})

`redistribute(x, ...)` is exactly `reallocate([x], fraction=1.0,
...)` (pinned by test). Thin sugar over apply_pins like its
siblings: each source is pinned to (1 - fraction) x its baseline,
each recipient to baseline + share x moved total — so the whole
pin contract applies (per-depth subtree reshaping, parent
conservation, per-row hedge re-derivation, scope isolation,
freeze, $0 floors), and unlisted siblings are VERIFIED to stay at
baseline.

Parameters mirror redistribute; `fraction` must be in (0, 1];
dict `weights` keys are the recipients (normalized); sources and
recipients must all be siblings (same parent) and disjoint.

Returns (edited_df, report): node, role ('source' / 'destination'
/ 'bystander'), baseline_total, target_total, achieved_total,
exact — source targets are (1 - fraction) x baseline.
```

</details>

### resplit_by_metric

```text
resplit_by_metric(
    quotas_long: pd.DataFrame,
    node: str,
    metric: str,
    scope: Optional[Dict[str, Any]] = None,
    freeze_nodes: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]
```

Re-split `node`'s CHILDREN proportional to a carried metric column: "re-split this team's Migration by onprem_seats" is::

<details><summary>Full description and parameters</summary>

```text
edited, report = resplit_by_metric(
        quotas_long, 'CENTRAL6-MIGRATION', 'onprem_seats',
        scope={'sales_motion': 'Migration'})

Per cascade slice: each child's weight is the SUM of `metric` over
its descendant leaves (the metric must be ON the frame — carry it
with cascade_many(metadata_cols=[...]); the rollup is
computed internally, same semantics as rollup_metrics). Frozen
children hold their values; free children split the remaining
parent budget by metric shares (equal split if the free metric
pool is 0, with a warning); child subtrees rescale proportionally;
hedged values re-derive from each row's own ratio and
share_of_parent is recomputed — reconcile() stays clean.

NOTE: this is a DELIBERATE overwrite of the node's internal
allocation — is_pinned provenance on children is NOT honored here
(that's the point of a re-split); use freeze_nodes to protect
specific children.

Returns (edited_df, report): one row per (cascade, child) —
cascade keys, node_id, frozen, metric_sum, metric_share, old_base,
new_base, exact.
```

</details>

### enforce_identities

```text
enforce_identities(
    quotas_long: pd.DataFrame,
    on_overshoot: str = 'scale_pins',
    tolerance: float = 0.05,
    freeze_nodes: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
    anchor: str = 'root',
    subset: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]
```

reconcile() that FIXES instead of reporting: force every parent-child identity per cascade slice.

<details><summary>Full description and parameters</summary>

```text
subset=: pass seed node ids to confine the run to
those nodes' full subtrees — the per-region pattern that turns a
whole-frame pass into a slice pass. The library does the
slice-and-stitch itself: original index and row order preserved,
attrs carried through (a hand-rolled pd.concat stitch silently
DROPS attrs['cascade_row_keys'], changing key resolution — the
real footgun behind "row order changed my results"). Identities
of parents OUTSIDE the subset are not enforced — run reconcile()
on the full frame afterwards if you need that proof.

Anchors
-------------------
anchor='root' (default) — parents are budgets, children conform:
  pinned children hold, free children scale to fill, and on
  overshoot the `on_overshoot` policy decides (below).
anchor='leaves' — the DUAL: children stand, every parent is
  DERIVED as the exact sum of its children, bottom-up, all the way
  to the root (which floats). Pins are never touched; conservation
  holds by construction. `on_overshoot` is ignored.

on_overshoot (anchor='root')
----------------------------
'scale_pins' (default) — per (cascade, parent) slice: free rows
  floor first, then pinned children scale down proportionally to
  fit (factors recorded per row and named in the warning).
  CAUTION: this is per-combo and one-directional; when a
  node's AGGREGATE is correct but combos deliberately over/under-
  shoot (concentrate / resplit_by_metric composed with aggregate
  pins), it removes the overshoot without restoring the
  undershoot — use 'rebalance'.
'rebalance' — processed bottom-up ACROSS combos: when a
  node's aggregate matches its children's aggregate (within
  `tolerance`), the node's per-combo values FLOAT to the child
  sums — the aggregate is conserved, so AGGREGATE PINS on that
  node stay exact (a Pin is an aggregate total by definition).
  Only a genuinely-off aggregate falls back to per-combo
  scale-down (subtrees rescaled proportionally, factors recorded).
'error' — raise naming (parent, cascade, gap).
'allow' — leave gaps in place (recorded).

Everything else is unchanged from v0.35.0: pinned = is_pinned
provenance + freeze_nodes; pins are NEVER scaled up implicitly;
cascaded re-derives from each row's own ratio so hedged
identities restore automatically (pinned by reconcile() in tests);
share_of_parent recomputed; clean frames return bit-identical.

Returns (edited_df, report): one row per adjusted / broken
(cascade, parent): cascade keys, node_id, gap_before, action
('scaled_free' | 'scaled_pins' | 'rebalanced' | 'floated' |
'left'), factor (pin scale factor where applicable), pins_scaled,
resolved.
```

</details>

### fit_constraints

```text
fit_constraints(
    quotas_long: pd.DataFrame,
    node: str,
    constraints: List[Dict[str, Any]],
    tolerance: float = 0.05,
    max_iter: int = 200,
    freeze_nodes: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]
```

Satisfy SEVERAL overlapping totals on one node at once: per-sales_type totals AND a product-group total — two different cuts of the same cell matrix, jointly:

<details><summary>Full description and parameters</summary>

```text
edited, cells = fit_constraints(q, 'EAST_T1', [
        {'scope': {'sales_motion': 'Expansion/Upgrade'},
         'total': 2_451_246},
        {'scope': {'sales_motion': 'Migration'},
         'total': 200_000},
        {'scope': {'sales_motion': 'New'}, 'total': 1_818_789},
        {'scope': {'product_line': ONPREM_PRODUCTS},
         'total': 163_779.42},
    ])

Mechanics: iterative proportional fitting (IPF / RAS) on the
node's cells — cyclically rescale each constraint's cell set to
its total until every constraint holds within `tolerance`
dollars. The fit moves money BETWEEN cuts only where they cross
(OnPrem <-> Cloud within each sales type), preserves the baseline
mix inside every intersection, and keeps zero-baseline cells at
zero (support-preserving). Scope values may be scalars or
collections; constraints may overlap arbitrarily — that's the
point.

The fitted cells are then applied as per-cell scoped pins through
apply_pins, so every pin-engine guarantee is inherited: siblings
absorb per combo, subtrees rescale protection-aware, frozen nodes
hold, each row's hedged value re-derives from its own ratio —
reconcile() stays clean.

Infeasibility is LOUD (the issue's second ask): if the residual
exceeds `tolerance` after `max_iter` sweeps, a ValueError lists
every constraint's achieved vs requested — "the OnPrem total exceeds
what the sales-type totals can supply" becomes explicit
arithmetic. A constraint whose matched cells hold $0 baseline
also raises (nothing to scale — seed the cells first).

Returns
-------
(edited_df, cells) — cells has one row per fitted cell (cascade
keys, before, fitted, achieved, exact — achieved read back from
the edited frame). edited_df.attrs['fit_report'] carries the
per-constraint summary (scope, requested, achieved, exact) plus
n_sweeps.
```

</details>

### ledger

```text
ledger(frame: pd.DataFrame) -> pd.DataFrame
```

The adjustment ledger attached to an edited frame, as a DataFrame.

### explain

```text
explain(
    baseline: pd.DataFrame,
    final: pd.DataFrame,
    ledger: Optional[Any] = None,
    node: Optional[str] = None,
    *,
    by: Optional[List[str]] = None,
    value_col: Optional[str] = None,
    row_keys: Optional[List[str]] = None,
    unit: float = 0.01,
) -> pd.DataFrame
```

Why did each node move? One row per (node, cause).

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
baseline, final : DataFrame
    The frame before and after ``apply_pins`` / ``solve_pins`` (same
    rows). Node frames are explained at every node; flat leaf frames
    are explained per group of the ``by`` columns.
ledger : DataFrame | list[dict], optional
    The adjustment ledger — ``bfr.ledger(final)`` or
    ``report.ledger``. Defaults to ``final.attrs['ledger']``.
node : str, optional
    Restrict the output to one node (any level).

Returns ``DataFrame[<cascade keys>, node, scope, baseline, final,
delta, cause]`` where ``delta`` is the amount attributed to that
cause and ``node_delta`` the node's total movement. Causes are
``pin:<ref>``, ``lock:<ref>``, ``floor``, ``absorb_from:<ref>`` or
``rounding`` — so an UNPINNED sibling that moved names the
constraint that moved it. For every node the attributed deltas sum
exactly to ``final - baseline``.
```

</details>

### carry_forward

```text
carry_forward(
    pins: List[Pin],
    current_version: str,
    policy: str = 'until_withdrawn',
    reject_newer_than_base: bool = True,
    version_order: Optional[List[str]] = None,
) -> Tuple[List[Pin], pd.DataFrame]
```

Pin lifecycle across plan versions.

<details><summary>Full description and parameters</summary>

```text
``policy="until_withdrawn"`` keeps every approved pin whose
``base_version`` is not newer than ``current_version``;
``"same_version_only"`` keeps only pins authored on this version.
Withdrawn pins are dropped; pins authored on a NEWER version than the
one being built are rejected (``reject_newer_than_base``). Versions
compare by ``version_order`` when given, else naturally ("v9" < "v10").
Returns ``(kept_pins, report)``.
```

</details>

### build_crosswalk

```text
build_crosswalk(
    old_assignments: pd.DataFrame,
    new_assignments: pd.DataFrame,
    key: str = 'entity_id',
    by: str = 'majority',
    require_one_to_one: bool = True,
    *,
    old_col: str = 'leaf_id',
    new_col: str = 'leaf_id',
    weight_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]
```

Build an old-leaf -> new-leaf crosswalk from the entities (accounts) each leaf holds: an old leaf maps to the new leaf that received the MAJORITY of its entities (or of ``weight_col``).

<details><summary>Full description and parameters</summary>

```text
Returns ``(crosswalk, report)``. ``crosswalk`` has ``old_id``,
``new_id``, ``share`` (of the old leaf's entities that moved there)
and ``n_entities``. ``report`` lists EVERY old id with a status:
``mapped``, ``unmapped`` (no entity found in the new assignment),
``ambiguous`` (no strict majority) or ``many_to_one`` (several old
ids land on one new id). With ``require_one_to_one=True`` anything
but ``mapped`` raises CrosswalkError carrying the problem rows.
```

</details>

### remap

```text
remap(
    crosswalk: pd.DataFrame,
    pins: Optional[Sequence[Pin]] = None,
    locks: Optional[Sequence[Lock]] = None,
    floors: Optional[pd.DataFrame] = None,
    reference: Optional[pd.DataFrame] = None,
    strict: bool = True,
    *,
    id_cols: Sequence[str] = ('leaf_id', 'node_id', 'parent', 'territory_id'),
    valid_ids: Optional[Collection[Any]] = None,
) -> Remapped
```

Re-key saved constraints onto a new hierarchy.

<details><summary>Full description and parameters</summary>

```text
Every node id referenced by a pin (``node``, ``exclude``), a lock, or
the ``id_cols`` of the ``floors`` / ``reference`` frames is looked up
in ``crosswalk`` (``old_id`` -> ``new_id``). An id missing from the
crosswalk is kept only if it is listed in ``valid_ids`` (ids that
exist unchanged in the new hierarchy — regions, unchanged teams);
otherwise it is an ORPHAN: strict mode raises CrosswalkError listing
them, non-strict mode drops the constraint / rows and reports it.
A crosswalk that is not one-to-one raises in strict mode.
```

</details>

## Layers: uplift and phasing

Derive published layers from the base plan.

### apply_uplift

```text
apply_uplift(
    leaves: pd.DataFrame,
    rate: Union[float, str, List[UpliftRule]],
    level: str = 'leaf',
    unit: float = 0.01,
    group_keys: Optional[List[str]] = None,
    max_rate: float = 5.0,
    *,
    value_col: Optional[str] = None,
    out_col: str = 'uplifted',
    reference: Optional[pd.DataFrame] = None,
    pins: Optional[Sequence[Pin]] = None,
    node_cols: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]
```

Add an uplifted layer: ``uplifted = round(base x (1 + rate))`` per LEAF, in whole units.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
leaves : DataFrame
    A flat leaf frame, or a cascade_many node frame — then ancestors
    get the exact SUM of their leaves' uplifted amounts (rates do not
    compound up the tree).
rate : float | column name | list[UpliftRule]
    Per-leaf rate; ``1.2`` means +120%. Rates above ``max_rate`` or
    below 0 raise.
group_keys : list[str]
    Grain of the returned report (typically the hard keys).
reference : DataFrame, optional
    Previously published uplifted frame; a published cent is kept
    wherever it is still a valid rounding.
pins : list[Pin], optional
    Uplifted-basis pins to settle EXACTLY: the uplifted cents inside
    the pin's rows are re-split (each leaf moves by less than one
    unit) so they sum to the pin. Use after solving the base layer
    with ``pins_to_base``.

Returns ``(frame, report)``: the frame gains ``out_col``,
``uplift_rate`` and ``uplift_source``; the report has base /
uplifted totals and the effective rate per ``group_keys``.
```

</details>

### UpliftRule

```text
class UpliftRule(
    rate: float,
    match: Dict[str, Any] = ...,
    priority: int = 0,
    ref: Optional[str] = None,
) -> None
```

One rate rule: rows matching every ``match`` column get ``rate``. The highest ``priority`` wins; ties go to the later rule. An empty ``match`` is the default rate.

### pins_to_base

```text
pins_to_base(
    pins: Sequence[Pin],
    leaves: pd.DataFrame,
    rate: Union[float, str, List[UpliftRule]],
    unit: float = 0.01,
    max_rate: float = 5.0,
    *,
    value_col: Optional[str] = None,
    node_cols: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
) -> List[Pin]
```

Convert uplifted-basis pins to the base layer.

<details><summary>Full description and parameters</summary>

```text
For a pin over leaves with rates r_i the base total is the amount
that, with the leaves' current mix, uplifts to the pin:
``base = total x sum(b_i) / sum(b_i x (1 + r_i))`` (``total / (1 +
r)`` when the rate is uniform). The original total is kept in
``meta['uplifted_total']``; pass the ORIGINAL pins to
``apply_uplift(pins=...)`` afterwards to settle the last cents, so
the uplifted pin and every parent above it tie exactly.
Base / cascaded pins pass through unchanged.
```

</details>

### phase

```text
phase(
    q: pd.DataFrame,
    curves: pd.DataFrame,
    period_col: str = 'period',
    sub_period_col: str = 'month',
    key_cols: Optional[List[str]] = None,
    unit: float = 0.01,
    normalize: bool = True,
    on_missing: str = 'error',
    calendar: Optional[pd.DataFrame] = None,
    *,
    value_cols: Optional[List[str]] = None,
    weight_col: str = 'weight',
    row_keys: Optional[List[str]] = None,
    norm_tolerance: float = 0.001,
) -> pd.DataFrame
```

Split each period amount across its sub-periods.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
q : DataFrame
    A flat leaf frame or a cascade_many node frame carrying
    ``period_col``. On a node frame the LEAVES are phased and every
    ancestor is the exact sum of its leaves per sub-period.
curves : DataFrame
    ``period_col``, ``sub_period_col``, ``weight_col`` plus the
    scope columns in ``key_cols``. A curve may leave a scope column
    null — it then applies to every value of that column, and the
    most specific curve wins. Optional provenance columns
    ``curve_id`` / ``curve_version`` are carried onto every row.
key_cols : list[str]
    Columns of ``q`` used to pick a curve (besides the period).
normalize : bool
    True — weights are rescaled to sum to 1 (a curve summing to
    0.9999999 still produces sub-periods that sum EXACTLY to the
    period); the deviation is reported per row
    (``curve_norm_deviation``) and a warning fires beyond
    ``norm_tolerance``. False — a curve that does not sum to 1
    raises.
on_missing : "error" | "block"
    A row with no curve never defaults: "error" raises listing the
    missing scopes; "block" leaves those rows out and reports them
    (with their amount) in ``attrs['blocked']``.
calendar : DataFrame, optional
    ``period_col`` + ``sub_period_col``: the fiscal calendar. Every
    curve must cover exactly the calendar's sub-periods of its
    period — no more, no fewer.

Always validated, fail-closed: duplicate (scope, period, sub-period)
rows, negative or missing weights, all-zero curves and calendar
mismatches raise.
```

</details>

## People

Turn territory targets into person and manager targets.

### Assignments

```text
class Assignments(
    frame: pd.DataFrame,
    period: Tuple[Any, Any],
    as_of: Optional[Any],
    notes: Optional[List[str]] = None,
)
```

A validated, frozen roster: which person fills which position on which territory, from when to when, at what split.

<details><summary>Full description and parameters</summary>

```text
Build with :meth:`from_frame`. ``frame`` holds the canonical columns
(territory_id, position_id, person_id, start, end, split_pct,
role_type) plus ``valid`` / ``invalid_reason`` / ``is_vacant`` /
``is_placeholder`` and any extra source columns (adapters may use
them). Positions and people are separate ids throughout.
```

</details>

| Member | Description |
|---|---|
| `from_frame(df: pd.DataFrame, territory_col: str = 'territory_id', position_col: str = 'position_id', person...` | Parameters ---------- period : (start, end) The planning period; intervals are clipped to it. as_of : date, optional Snapshot date. With ``recorded_col`` (when each row was entered), rows recorded AFTER ``as_of`` are ignored, so a re-run on a later, edited ros… |
| `invalid` |  |
| `snapshot_id() -> str` |  |

### RoleAdapter

```text
class RoleAdapter(
    name: str,
    coverage: Union[Callable[[pd.DataFrame, pd.Series], Any], Dict[str, list], None] = None,
    credit: str = 'multi',
    split: Optional[str] = None,
) -> None
```

How one role type maps to territory cells.

<details><summary>Full description and parameters</summary>

```text
name : the value found in the assignments' role column.
credit : "exclusive" — the role OWNS the cells; all exclusive roles
    on a territory share it by split % and conserve to it.
    "multi" — intentional multi-crediting (overlays / specialists):
    the person is credited with the cells they cover and is NEVER
    part of the territory conservation check.
coverage : which of a territory's cells the role covers — a callable
    ``(cells, assignment_row) -> cells subset or boolean mask`` or a
    ``{column: [values]}`` filter. None = every cell.
split : optional assignments column holding this role's split %.
```

</details>

| Member | Description |
|---|---|
| `cover(cells: pd.DataFrame, row: pd.Series) -> pd.DataFrame` |  |

### register_role

```text
register_role(adapter: RoleAdapter) -> RoleAdapter
```

Register a role type for every later ``assign_targets`` call. A new role needs nothing but its adapter — no change to core code.

### assign_targets

```text
assign_targets(
    leaf_targets: pd.DataFrame,
    assignments: Assignments,
    sub_period_col: Optional[str] = 'month',
    roles: Optional[Sequence[RoleAdapter]] = None,
    *,
    territory_col: str = 'territory_id',
    value_col: str = 'amount',
    unit: float = 0.01,
    calendar: Optional[pd.DataFrame] = None,
    reference: Union[PersonTargets, pd.DataFrame, None] = None,
    tie_break: str = 'by_key',
) -> PersonTargets
```

Turn territory targets into person FULL-SEAT targets.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
leaf_targets : DataFrame
    Territory grain: ``territory_col``, any cell dimensions (product,
    motion, period ...), the sub-period label (``sub_period_col``,
    monthly "YYYY-MM" labels or see ``calendar``) and ``value_col``.
    ``bfr.phase(...)`` output of leaves is the usual input.
assignments : Assignments
roles : list[RoleAdapter], optional
    Adapters used for this call, on top of the registered ones (IC
    and pod are exclusive; overlay is multi-credit). Rows whose role
    is "manager" are ignored here — see :func:`manager_targets`.
reference : PersonTargets | DataFrame, optional
    Previously PUBLISHED person targets. Wherever a published cent
    is still a valid split it is kept, so a roster change moves only
    the people it touches.

Full-seat semantics: a person's full-seat amount for a sub-period is
the territory amount x their split x the share of the sub-period's
days they hold the seat — no tenure adjustment. Days nobody holds
are withheld as "vacant".
```

</details>

### PersonTargets

```text
class PersonTargets(assigned, withheld, assignments, leaf_targets, meta)
```

Result of :func:`assign_targets`.

<details><summary>Full description and parameters</summary>

```text
assigned : one row per person x position x territory x cell x
    sub-period: ``full_seat`` (and, after ``apply_policies``,
    ``prorated`` / ``personal`` with their factors), ``role_type``
    and ``credit_mode``.
withheld : territory money not assigned, with a ``reason`` in
    {vacant, invalid_interval, overlap, unmapped, split_not_100}.
Conservation (exclusive roles):
    sum(assigned.full_seat) + sum(withheld.amount) == territory
    amount, per territory x cell x sub-period, to the unit.
```

</details>

| Member | Description |
|---|---|
| `cell_cols` |  |
| `copy() -> 'PersonTargets'` |  |
| `dims` |  |
| `exclusive() -> pd.DataFrame` |  |
| `totals() -> Dict[str, float]` |  |

### TargetPolicy

```text
class TargetPolicy(
    cutoff: Optional[StartCutoff] = None,
    proration: Proration = ...,
    ramp: Dict[Tuple[str, str], List[float]] = ...,
    order: Tuple[str, ...] = ('phase', 'prorate', 'ramp'),
    on_missing: str = 'error',
    policy_id: Optional[str] = None,
    leave_event_types: Tuple[str, ...] = ('leave',),
) -> None
```

<details><summary>Full description and parameters</summary>

```text
cutoff : StartCutoff, optional
proration : Proration
ramp : {(role_type, event_type): [factor for month 0, 1, 2, ...]}
    Month 0 is the first COUNTED month (per ``cutoff``). After the
    schedule ends the factor is 1. A ramp that started before the
    planning period continues at the right month index.
order : the order of operations, recorded on the output. Proration
    and ramp are both multiplicative; ("phase", "prorate", "ramp")
    and ("phase", "ramp", "prorate") are accepted.
on_missing : "error" (default) — a start event whose (role, event
    type) has no ramp schedule raises PolicyError, as does an
    unknown event type. "no_ramp" treats it as factor 1 and records
    ``policy_missing=True``.
leave_event_types : event types that remove time (with ``end_date``).
```

</details>

| Member | Description |
|---|---|
| `start_event_types` |  |

### StartCutoff

```text
class StartCutoff(
    day: int = 15,
    before: str = 'same_month',
    after: str = 'next_month',
) -> None
```

Start-date cutoff rule: a start on or before ``day`` counts from ``before`` ("same_month" | "next_month"), a later one from ``after``.

| Member | Description |
|---|---|
| `first_counted_month(start: pd.Timestamp) -> pd.Period` |  |

### Proration

```text
class Proration(basis: str = 'none') -> None
```

How partial time in seat reduces the personal target.

<details><summary>Full description and parameters</summary>

```text
"none"   — no adjustment (the full-seat amount is already time-sliced).
"days"   — active days / seat days (start events and leave windows).
"months" — whole sub-periods per the cutoff rule: the start month
           counts in full or not at all; later months count in full.
```

</details>

### apply_policies

```text
apply_policies(
    people: Any,
    policy: TargetPolicy,
    events: Optional[pd.DataFrame] = None,
    *,
    sub_period_col: Optional[str] = None,
    period_col: Optional[str] = 'period',
    calendar: Optional[pd.DataFrame] = None,
    unit: Optional[float] = None,
    known_event_types: Sequence[str] = (),
) -> Any
```

Add personal targets to full-seat targets.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
people : PersonTargets | DataFrame
    ``assign_targets`` output, or a ``manager_targets`` frame (so a
    manager's own target can be prorated / ramped too; pass
    ``sub_period_col``).
policy : TargetPolicy
events : DataFrame[person_id, event_type, effective_date, ...]
    Optional ``end_date`` (leave windows), ``event_id``,
    ``role_type`` (restrict the event to one role).

Adds, per row: ``proration_factor``, ``ramp_factor``, ``ramp_month``,
``policy_id``, ``event_id``, ``prorated`` and ``personal``.
``prorated`` and ``personal`` are settled by largest remainder so
that, per person x period, they sum to round(sum(full_seat x
factors)) — each row within one unit of its own exact product.
```

</details>

### manager_targets

```text
manager_targets(
    leaf_targets: pd.DataFrame,
    leads: pd.DataFrame,
    basis: str = 'full_seat',
    dedupe_nested: bool = True,
    *,
    node_cols: Optional[List[str]] = None,
    sub_period_col: Optional[str] = 'month',
    value_col: str = 'amount',
    period: Optional[Tuple[Any, Any]] = None,
    calendar: Optional[pd.DataFrame] = None,
    people: Optional[PersonTargets] = None,
    territory_col: str = 'territory_id',
    unit: float = 0.01,
) -> pd.DataFrame
```

Manager targets: the rollup of the hierarchy nodes each manager leads, time-sliced by their lead dates.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
leaf_targets : DataFrame
    Territory grain with the ANCESTOR columns in ``node_cols``
    (``bfr.to_leaves(q)`` adds them) — a node is any value found in
    those columns (or in ``territory_col``).
leads : DataFrame[person_id, node_id, start, end]
basis : "full_seat" | "personal"
    "full_seat" — rollup of territory targets (what leaders of
    manager nodes roll up, too). "personal" — rollup of the people's
    PERSONAL targets under the node; needs ``people`` with policies
    applied. The output is labelled in ``basis``.
dedupe_nested : bool
    A manager leading a node AND a node nested inside it is credited
    with the outer node's money once.

Returns one row per manager x cell x sub-period with ``target``,
``basis``, ``nodes_led``, ``role_type="manager"`` and a ``full_seat``
alias so ``apply_policies`` can add a manager's own proration / ramp.
``attrs['by_node']`` holds the per-node detail and
``attrs['withheld']`` the days nobody led a node — together they
prove sum(managers of a node) + withheld == the node's rollup, per
sub-period, to the unit.
```

</details>

### apply_roster_changes

```text
apply_roster_changes(
    people: PersonTargets,
    events: pd.DataFrame,
    coverage_policy: str = 'withhold',
    reference: Optional[PersonTargets] = None,
) -> Tuple[PersonTargets, pd.DataFrame]
```

Apply mid-period roster events and re-derive person targets, changing only the people the events touch.

<details><summary>Full description and parameters</summary>

```text
events : DataFrame[event_type, person_id, position_id,
         effective_date, ...]
    "vacate" / "terminate" — the person leaves the position on
        ``effective_date``; the seat is vacant from then on.
    "fill" / "hire" — the person fills the position from
        ``effective_date`` (a NEW seat also needs ``territory_id``
        and optionally ``split_pct`` / ``role_type``).
    "move" — ``from_position_id`` -> ``position_id``.
    "cover" — temporary coverage of a vacant seat until
        ``end_date``.
    Optional ``event_id`` labels the diff.
coverage_policy
    "withhold" — a vacant seat's target is withheld (reason
        "vacant"); a "cover" event carries no target.
    "placeholder" — it is carried by a placeholder position row
        (``person_id = "TBH:<position>"``, ``is_placeholder=True``)
        until the seat is filled.
    "cover_with_target" — as "withhold", but a covering person
        receives the seat's target for the coverage window.
reference : PersonTargets
    The PUBLISHED targets (default: ``people``). Published cents are
    reused wherever still valid, so unaffected people keep their
    numbers exactly.

Returns ``(people2, diff)`` — ``diff`` lists every changed person x
cell x sub-period (and every changed withheld amount) with the
triggering event(s).
```

</details>

### person_bridge

```text
person_bridge(
    people: PersonTargets,
    policies: Any = None,
    by: Optional[List[str]] = None,
    events: Optional[pd.DataFrame] = None,
) -> pd.DataFrame
```

The explainable bridge behind every person target::

<details><summary>Full description and parameters</summary>

```text
territory cells assigned  -> full-seat  -> - proration
        -> - ramp  -> +/- uplift  -> personal target

One row per ``by`` group (default person, plus "period" when the
frame has it), every step in whole units: ``territory_amount``
(the full amount of the cells the person touches), ``share_adj``
(split and time-in-seat), ``full_seat``, ``proration_adj``,
``ramp_adj``, ``uplift_adj`` and ``personal``; ``ties`` proves
full_seat + proration_adj + ramp_adj + uplift_adj == personal.
``n_cells`` / ``n_territories`` give the granular footprint.
```

</details>

## Check and publish

Prove the plan ties out and hand it over.

### verify

```text
verify(
    q: pd.DataFrame,
    targets: Optional[pd.DataFrame] = None,
    *,
    grain: Optional[List[str]] = None,
    marginals: Sequence[str] = (),
    unit: float = 0.01,
    tolerance: float = 0.0,
    signed: bool = True,
    pins: Sequence[Any] = (),
    locks: Sequence[Any] = (),
    floors: Optional[str] = None,
    identities: Sequence[Any] = (),
    excluded: Optional[Dict[str, list]] = None,
    people: Any = None,
    value_col: Optional[str] = None,
    target_col: Optional[str] = None,
    node_cols: Optional[List[str]] = None,
    row_keys: Optional[List[str]] = None,
    downstream: Optional[Mapping[str, pd.DataFrame]] = None,
    raise_on_fail: bool = False,
) -> pd.DataFrame
```

Check a plan against everything it must tie to, in whole units.

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
q : DataFrame
    A cascade_many / from_leaves node frame, or a flat leaf frame.
targets : DataFrame
    Plan targets at ``grain`` (+ ``target_col``).
grain : list[str]
    The hard conservation grain shared by ``q`` and ``targets``.
marginals : list[str]
    Single dimensions that must also tie on their own.
tolerance : float
    Allowed absolute gap (default 0 — exact). A negative cell that
    is off by one unit fails exactly like a positive one.
signed : bool
    False additionally fails any negative leaf.
pins, locks : constraint satisfaction (a pin may sit within its own
    ``tolerance``). Locks need an explicit ``vector``.
floors : str
    Leaf column holding floors: no leaf may end below its floor.
identities : list[Identity]
    total == sum(components) at every node / leaf.
excluded : {column: [values]}
    Matching leaves must hold exactly 0.
people : PersonTargets
    Person-stage checks: (1) sum(full-seat) + withheld == territory
    per cell and sub-period, (2) personal targets equal what each
    ``downstream`` consumer frame carries, (3) the financial payload
    is unchanged since the people were attached (checksum), (4)
    people / seat counts agree across outputs — plus multi-credit
    roles tying to their covered cells, checked separately from the
    exclusive family.

Returns ``DataFrame[check, scope, expected, actual, gap, status]``
(status "ok" / "FAIL"; ``attrs['ok']`` is the overall verdict).
Structural checks (every rollup level, pool separation by grain,
signs) run automatically. ``raise_on_fail=True`` raises
VerificationError.
```

</details>

### reconcile

```text
reconcile(
    quotas_long: pd.DataFrame,
    hedge: Any = None,
    tolerance: float = 0.05,
    ratio_tolerance: float = 0.0001,
    row_keys: Optional[List[str]] = None,
    targets: Optional[pd.DataFrame] = None,
    target_col: Optional[str] = None,
    target_total: Optional[float] = None,
    on_fail: str = 'warn',
) -> pd.DataFrame
```

(v0.47.0: rows with a NEGATIVE base are checked like any other; pass ``tolerance=0.0`` for an exact gate, or use ``bfr.verify`` — the zero-tolerance, integer-unit gate covering grain totals, marginals, pins, locks, floors, identities and person targets in one call.)

<details><summary>Full description and parameters</summary>

```text
One-call validator for cascade outputs: per-parent
BASE-layer conservation and, when `hedge` is given, per-node hedge
identities — the checks everyone hand-writes after a run
(d0==d1 sums, d2==base x 1.05, d3==base x 1.155, ...).

    frame = reconcile(quotas_long,
                      hedge=HedgeByDepth(from_leaves={1: 1.10,
                                                      2: 1.05}))
    assert frame.ok.all()

NOTE on tolerances: `tolerance` is ABSOLUTE DOLLARS —
the default 0.05 means five CENTS, not five percent. It is the
`atol` financial audits want; a 1% gap on a $1M team ($10,000) is
~200,000x the default tolerance and is always flagged.

Checks (one tidy row each; `check` column says which):
  conservation — every parent's base_quota vs the sum of its
    children's base_quota, per cascade, within `tolerance` dollars.
  hedge_ratio  — each node's actual cascaded/base ratio vs the
    expected CUMULATIVE ratio from `hedge`, within
    `ratio_tolerance` (relative). Rows with base <= 0 are skipped
    (a gated node has no ratio).
  depth_conservation (v0.39.0) — per cascade, the depth
    AGGREGATE view auditors hand-write ("d0 == d1 == d2"): the sum
    of base_quota at depth d vs the sum at depth d-1 over nodes
    that HAVE children (so jagged trees — leaves at shallow depths
    — never false-alarm). Implied by per-parent conservation, but
    first-class so the audit reads like the ledger. Emitted when
    the frame has a depth column; node_id is None on these rows.
  target_total (v0.39.0) — "the total plan must never
    change": depth-0 (root) base vs the INPUT targets. This is the
    one identity internal checks cannot see — dropped targets, or
    edits that legitimately float the root (enforce_identities
    anchor='leaves'/'rebalance', route_targets(merge=True)), leave
    every internal identity clean while the plan total drifts.
    Pass `targets=` (the frame you cascaded, with `target_col=`)
    for one row per cascade combo (target combos with NO quota
    rows appear as expected=amount / actual=0) plus one global
    row; or pass a scalar `target_total=` for the global row only.

`hedge` accepts:
  float           — flat multiplier; expected = hedge ** depth.
  dict            — {depth: cumulative_ratio}, exactly the
                    hand-written identity list (missing depths
                    default to 1.0).
  HedgeByDepth    — resolved per cascade with the REAL
                    HedgeByDepth.resolve() on a graph rebuilt from
                    the frame's parent links, manager multipliers
                    compounded root-down — so the expectation
                    cannot drift from what the engine does.

Post-edit frames reconcile too: apply_pins / redistribute /
concentrate preserve each row's original hedge ratio (the contract) and conserve parents, so a clean edit stays clean here.

`on_fail` (v0.39.0): 'warn' (default) — ONE summary warning when
any ok=False, silent otherwise; 'raise' — ValueError naming the
offending (check, node, combo) rows, for pipelines that must fail
loudly without a hand-written assert.

Returns a tidy DataFrame: cascade key columns, node_id, parent,
depth, check, expected, actual, delta, ok.
```

</details>

### publish

```text
publish(
    path: str,
    plan: Any = None,
    people: Any = None,
    formats: Sequence[str] = ('csv',),
    include: Sequence[str] = ('territory', 'person', 'person_detail', 'bridge', 'ledger', 'verify'),
    id_only: bool = True,
    fail_on_verify: bool = True,
    *,
    territory: Optional[pd.DataFrame] = None,
    ledger: Optional[pd.DataFrame] = None,
    checks: Optional[pd.DataFrame] = None,
    override_reason: Optional[str] = None,
    run_id: Optional[str] = None,
    unit: Optional[float] = None,
    extra_manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]
```

Write the plan as a reproducible bundle in directory ``path``.

<details><summary>Full description and parameters</summary>

```text
Files (those in ``include`` that have content): ``territory``,
``person`` (one row per person x period), ``person_detail`` (person
x territory x cell x sub-period), ``withheld``, ``managers``,
``bridge``, ``ledger``, ``verify`` — each as CSV and, with
``"parquet"`` in ``formats``, Parquet (needs pyarrow) — plus
``manifest.json``.

Determinism: rows are sorted, columns keep a fixed order, money is
written with a fixed number of decimals and nothing time-dependent
is recorded — identical inputs give byte-identical files and
manifest checksums. ``run_id`` defaults to a hash of the content.

Fail-closed: if any ``verify`` check fails, nothing is written and
VerificationError is raised — unless ``override_reason`` is given,
which is then recorded in the manifest (``fail_on_verify=False``
also requires a reason to be on record).

``id_only=True``: person files carry opaque ids and amounts only;
any other column (names, emails, free text) is dropped and listed
in the manifest. Names are never needed.

Returns the manifest dict (also written to ``manifest.json``):
sha256, row count, columns and totals in units per file; run id;
package version; input checksums; policy / roster snapshot ids.
```

</details>

### TargetPlan

```text
class TargetPlan(
    hierarchy: pd.DataFrame,
    targets: pd.DataFrame,
    taxonomy: List[str],
    hard_keys: List[str],
    unit: float = 0.01,
    target_col: str = 'target',
    group_keys: Optional[List[str]] = None,
)
```

<details><summary>Full description and parameters</summary>

```text
Parameters
----------
hierarchy : DataFrame
    Leaf rows with the ``taxonomy`` columns and metric columns (the
    ``cascade_many`` ``hierarchy_df``).
targets : DataFrame
    Plan targets: cascade keys + ``target_col``.
taxonomy : list[str]
    Root-to-leaf hierarchy columns; the last one is the territory.
hard_keys : list[str]
    The hard conservation grain used for pins / locks (columns of
    the leaf frame: cascade keys and / or ancestor levels).
group_keys : list[str], optional
    ``cascade_many`` group keys (default: target columns that are
    also hierarchy columns, else the taxonomy root).

Attributes after ``cascade()``: ``quotas`` (node frame), ``leaves``
(flat territory frame: cascade keys, ancestor columns, the territory
column and ``amount``), ``ledger`` (all adjustments so far).
```

</details>

| Member | Description |
|---|---|
| `apply(pins: Sequence[Any] = (), locks: Sequence[Any] = (), floors: Optional[Any] = None, uplift: Any = None...` | Solve pins / locks / floors jointly on the leaf frame (``solve_pins``; fails closed by default) and optionally add the uplift layer. ``floors`` is a leaf column name or a frame keyed by the territory column (+ cascade keys) with a ``floor`` column. |
| `cascade(metrics=None, **kwargs) -> 'TargetPlan'` | Run ``cascade_many`` (all its keywords pass through: ``weight_fallback=``, ``sign_policy=``, ``floor_col=`` ...). |
| `fingerprint() -> Dict[str, Any]` |  |
| `phase(curves: pd.DataFrame, period_col: str = 'period', sub_period_col: str = 'month', **kwargs) -> 'Target...` |  |
| `publish(path: str, people: Any = None, **kwargs) -> Dict[str, Any]` |  |
| `to_people(assignments: Any, roles: Optional[Sequence[Any]] = None, policies: Any = None, events: Optional[p...` | Territory -> person targets. ``assignments`` is an ``Assignments`` (or a raw frame + ``period=`` in kwargs); ``policies`` adds personal targets; ``leads`` adds manager targets (``people.managers``). |
| `verify(people: Any = None, **kwargs) -> pd.DataFrame` | Territory-stage and (with ``people``) person-stage gate in one call: plan targets at the cascade grain, every hard-key marginal, pins, locks, floors, and the person checks. |

## Pipeline and forecast

Compare targets with pipeline; correct forecast bias.

### PipelineAdjuster

```text
class PipelineAdjuster(
    hierarchy,
    cascaded_quotas: Dict[str, float],
    pipeline_attr: Union[str, List[str]] = 'Current_Pipeline',
)
```

Post-cascade pipeline health analyzer and quota adjuster.

<details><summary>Full description and parameters</summary>

```text
After QuotaCascader distributes targets top-down, the PipelineAdjuster
evaluates pipeline coverage at each node and optionally redistributes
quota among ICs within the same manager based on pipeline health.

Key design constraints:
  - Only IC-level quotas are adjusted; manager and above quotas are NEVER
    changed.
  - Redistribution is zero-sum within each manager's team.
  - Coverage thresholds are fully configurable per-node with ancestor
    inheritance.
  - Locked nodes (CRO-mandated quotas) are excluded from adjustment.
```

</details>

| Member | Description |
|---|---|
| `adjust(mode: str = 'flag_only', coverage_thresholds: Dict = None, max_adjustment_pct: float = 0.2, locked_n...` | Adjusts cascaded quotas based on pipeline health. |
| `diagnose(coverage_thresholds: Dict = None) -> pd.DataFrame` | Returns a diagnostic DataFrame showing pipeline coverage and risk status for every node in the hierarchy. |

### adjust_many

```text
adjust_many(
    quotas_long: pd.DataFrame,
    pipeline_cols: Union[str, List[str]],
    mode: str = 'flag_only',
    coverage_thresholds: Optional[Dict[str, Any]] = None,
    max_adjustment_pct: float = 0.2,
    locked_nodes: Any = None,
    row_keys: Optional[List[str]] = None,
) -> pd.DataFrame
```

PipelineAdjuster for batch outputs: pipeline-coverage diagnosis (and optional zero-sum redistribution) on a cascade_many / cascade_levels long frame — per cascade, with the REAL PipelineAdjuster driving every number.

<details><summary>Full description and parameters</summary>

```text
out = adjust_many(quotas_long, 'Current_Pipeline')       # flag
    out = adjust_many(quotas_long, ['Open_Pipeline',
                                    'Late_Stage_Commit'],
                      mode='redistribute',
                      coverage_thresholds={'NA': {'healthy': 1.5,
                                                  'at_risk': 0.8}},
                      locked_nodes={'IC_007'})

How it works: for each cascade (identity from
.attrs['cascade_row_keys'], as everywhere), the graph and quota
dict PipelineAdjuster expects are rebuilt from the frame's parent
links and carried pipeline column(s), and the real class runs —
Risk_Status bands, ancestor-inherited thresholds, zero-sum
redistribution, max_adjustment_pct rails, locked_nodes, all of it.
No duplicated logic, nothing to drift.

Parameters
----------
quotas_long : pd.DataFrame
    Batch output. The pipeline column(s) must be ON the frame —
    carry them with cascade_many(metadata_cols=[...]) (v0.8.0;
    despite the name it carries metric values).
pipeline_cols : str | list[str]
    Column(s) summed into each IC's pipeline (same contract as
    PipelineAdjuster's pipeline_attr — same-unit dollars).
mode : str
    'flag_only' (default) — diagnosis columns only, quotas
    untouched. 'redistribute' — IC quotas rebalanced zero-sum
    within each manager on the CASCADED layer (PipelineAdjuster's
    contract); base_quota re-derives from each row's own hedge
    ratio, which keeps the base layer exactly conservative
    for depth-uniform hedges (flat / HedgeByDepth). Managers are
    never changed.
coverage_thresholds : dict, optional
    Same shape as PipelineAdjuster's: node ids (ancestors inherit)
    + '_default', each {'healthy': x, 'at_risk': y}.
max_adjustment_pct : float
    Safety rail per IC (default 0.20), redistribute mode.
locked_nodes : set | dict, optional
    ICs excluded from donor/receiver pools (dict form also fixes
    their quota), redistribute mode.
row_keys : list[str], optional
    Rarely needed — the attrs stamp covers batch outputs.

Returns
-------
pd.DataFrame — a copy with `pipeline`, `coverage_ratio`,
`healthy_threshold`, `at_risk_threshold`, `risk_status` on every
row, plus (redistribute) adjusted cascaded_quota / base_quota, a
`quota_delta` audit column (cascaded-layer change, zero-sum per
team), and share_of_parent recomputed. reconcile() stays clean on
the result.
```

</details>

### CommitReconciler

```text
class CommitReconciler(historical_data: pd.DataFrame)
```

A mathematical engine to reconcile bottom-up CRM pipeline coverage with human-in-the-loop managerial commits by quantifying historical bias.

| Member | Description |
|---|---|
| `reconcile_all(commits_df: pd.DataFrame, manager_col: str = 'Manager_ID', commit_col: str = 'Current_Commit'...` | Batch-reconcile a DataFrame of current-quarter commits and return a tidy DataFrame ready for CSV export (`.to_csv('commit_reconciliation.csv', index=False)`). |
| `reconcile_forecast(manager_id: str, current_commit: float, machine_forecast: float = None) -> float` | Reconciles the current quarter's commit by adjusting for the manager's historical bias. Optionally blends the result with a pure machine-learning baseline. |

## Errors, warnings and version

Everything the library raises or warns with.

### BFRError

```text
class BFRError
```

Base class of structured b2b_revenue_forecasting errors. Subclass of `ValueError, Exception`.

### NegativeTargetError

```text
class NegativeTargetError
```

Negative targets met ``sign_policy="error"``. Subclass of `BFRError, ValueError`.

### PinConflictError

```text
class PinConflictError
```

A pin / lock / floor combination cannot be satisfied. Subclass of `BFRError, ValueError`.

### EmptyScopeError

```text
class EmptyScopeError
```

A pin's node/scope matched no rows. Subclass of `PinConflictError, BFRError`.

### FloorError

```text
class FloorError
```

Floors exceed their cell target or reference unknown leaves. Subclass of `BFRError, ValueError`.

### PolicyError

```text
class PolicyError
```

A person-target policy is missing or an event type is unknown. Subclass of `BFRError, ValueError`.

### VerificationError

```text
class VerificationError
```

A fail-closed gate found failing checks. Subclass of `BFRError, ValueError`.

### CrosswalkError

```text
class CrosswalkError
```

A hierarchy crosswalk is not one-to-one or leaves ids unmapped. Subclass of `BFRError, ValueError`.

### GateAllocationError

```text
class GateAllocationError
```

Raised by cascade_quota(gate_fallback="error") when a funded node's children are ALL gated, so its target cannot be placed anywhere below it without either relaxing the gate or stranding the money. Subclass of `ValueError, Exception`.

### HierarchyValidationError

```text
class HierarchyValidationError
```

Raised when the built hierarchy is not a DAG (contains a cycle or self-loop), or when from_dataframe(on_collision='error') encounters a row whose adjacent levels hold the same value. Subclass of `ValueError, Exception`.

### VersionRequirementError

```text
class VersionRequirementError
```

``bfr.require()`` found an incompatible installed version. Subclass of `ImportError, Exception`.

### BFRWarning

```text
class BFRWarning
```

Base class of every b2b_revenue_forecasting warning. Subclass of `UserWarning, Warning`.

### ZeroMetricAllocationWarning

```text
class ZeroMetricAllocationWarning
```

A leaf with no metric signal received money (carve-out or equal fallback). Subclass of `BFRWarning, UserWarning`.

### NegativeTargetWarning

```text
class NegativeTargetWarning
```

A negative target was cascaded or dropped under a non-default sign policy. Subclass of `BFRWarning, UserWarning`.

### IdentityBreakWarning

```text
class IdentityBreakWarning
```

A parent != sum(children) or pin-total identity does not hold. Subclass of `BFRWarning, UserWarning`.

### ZeroBaselineWarning

```text
class ZeroBaselineWarning
```

A zero-baseline row received money and its hedge ratio had to be derived. Subclass of `BFRWarning, UserWarning`.

### require

```text
require(spec: str) -> str
```

Fail loudly when the importable build is not the one the code expects::

<details><summary>Full description and parameters</summary>

```text
import b2b_revenue_forecasting as bfr
    bfr.require(">=0.47")          # or ">=0.47,<0.50", "==0.47.0"

An import-only check passes on ANY old build; this one raises
VersionRequirementError naming the installed version and where it was
imported from. Returns the installed version on success.
```

</details>

### __version__

The installed version string, for example `"0.47.0"`.
