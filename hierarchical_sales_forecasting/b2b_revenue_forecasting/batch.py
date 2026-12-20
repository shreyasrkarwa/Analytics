"""
Batch / multi-combination cascading (issue #4).

Real planning runs cascade many targets across many segments — every
(sales_type, product, regional) combination, for every quarter. Before
v0.7.0 every consumer hand-rolled the same loop: filter the hierarchy
per combo, build a SalesHierarchy, suggest weights, cascade, tag the
outputs with the combo keys, concat. `cascade_many` centralizes that
loop — and with it all the correctness work the package already does
(value coercion, self-loop/collision handling, DAG validation, root
never gated, per-depth reconciliation of the base layer).
"""
import dataclasses
import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting.errors import (
    BFRWarning, FloorError, IdentityBreakWarning, NegativeTargetError,
    NegativeTargetWarning,
)
from b2b_revenue_forecasting.hierarchy import SalesHierarchy
from b2b_revenue_forecasting.metric_spec import MetricSpec
from b2b_revenue_forecasting.quota_cascader import QuotaCascader, HedgeByDepth

_WEIGHTS_MODES = ("global", "per_group")
_ON_ERROR = ("skip", "raise")


def _cascade_many_core(
    hierarchy_df: pd.DataFrame,
    target_df: pd.DataFrame,
    group_keys: List[str],
    target_col: str,
    taxonomy: List[str],
    metrics: Optional[Union[
        List[MetricSpec],
        Callable[[Dict[str, Any]], Optional[List[MetricSpec]]],
    ]] = None,
    gate_metrics: Optional[Union[
        List[MetricSpec],
        Callable[[Dict[str, Any]], Optional[List[MetricSpec]]],
    ]] = None,
    hedge_multiplier: Union[float, Dict[str, float]] = 1.0,
    suggest_config: Optional[Dict[str, Any]] = None,
    weights_mode: str = "global",
    level_names: Optional[List[str]] = None,
    brand_new_col: Optional[str] = None,
    metadata_cols: Optional[List[str]] = None,
    on_error: str = "skip",
    on_collision: str = "suffix",
    verbose: bool = False,
    return_dropped: bool = False,
    attach_metrics: Union[bool, List[str]] = False,
    sign_policy: str = "error",
    unit: Optional[float] = 0.01,
    rounding: str = "largest_remainder",
    tie_break: str = "stable",
    reference: Optional[pd.DataFrame] = None,
    keep_unaffected: bool = True,
    allocate_at: str = "top_down",
    rollup_levels: Optional[List[str]] = None,
    weight_fallback: Optional[List[Any]] = None,
    fallback_scope: str = "cascade",
    return_provenance: bool = True,
    _shared_keys: Tuple[str, ...] = (),
    _excluded: Optional[Dict[str, list]] = None,
    **cascade_kwargs: Any,
) -> Union[Tuple[pd.DataFrame, pd.DataFrame],
           Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """
    Cascade many targets across many segment combinations in one call.
    (Engine behind the public :func:`cascade_many`, which adds pools,
    floors, identities and per-group metric maps on top.)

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

        Mixed strategies (issue #35, v0.19.0): pass a CALLABLE that
        returns a fixed slate — honored verbatim — or None to fall
        through. Since v0.33.0 (issue #51) the callable receives the
        FULL cascade identity: group keys AND every sub-target column
        (e.g. sales_motion, fiscal_quarter), evaluated per target
        row, with values passed VERBATIM (never case-normalized —
        issue #52). Per-sub-target routing is therefore just the
        mapping pattern below (issue #53). With `suggest_config` present, None means "use the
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

        Conditional gating (issue #14, v0.15.0): pass a CALLABLE that
        returns the gate list (or None for "no gates"). Since v0.33.0
        (issue #51) it receives the FULL cascade identity (group keys +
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

        Family/edition entitlement bridges (issue #27, e.g. a Cloud
        product gating on its OnPrem counterpart's seats) are a RECIPE,
        not an API: compute the bridged column in pandas (consumer-
        owned edition map; sum-vs-max is your catalog decision) and
        gate on it here. See README "Recipes"; pinned by
        tests/test_family_bridge_recipe.py.
    hedge_multiplier : float | dict | HedgeByDepth
        Passed to cascade_quota. A HedgeByDepth spec (issue #13) is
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

        Direction-mismatch warnings in per_group mode (issue #19,
        v0.27.0): unless you explicitly set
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
        Columns carried through to the LEAF rows of quotas_long_df
        (issue #7) — and despite the name, that includes METRIC columns
        (issue #16): list `employee_count` here and every leaf row
        carries its value, so pipeline-coverage / capacity analysis
        needs no re-join against the source frame. Carried columns are
        excluded from AUTO metric ingestion, but explicit MetricSpecs
        still resolve them (they remain node attributes) — so a column
        can drive the cascade AND ride along in the output; cascade
        numbers are identical either way (pinned by test). Non-leaf
        rows show NaN: these are leaf-grain values.

        Key identities (the #16 footgun): a HIERARCHY LEAF is
        identified by the deepest taxonomy column (plus any group_keys
        that exist in hierarchy_df); a CASCADE ROW is identified by
        group_keys + sub-target columns (e.g. fiscal_quarter). Columns
        that live only in target_df (a sales type not present in
        hierarchy_df) are NOT valid join keys for leaf-grain data.
    attach_metrics : bool | list[str]
        Explainability rollups (issue #49). True — every numeric
        metadata_cols column gets a ``<col>_subtree`` companion holding
        each node's subtree aggregate (sum over descendant leaves) for
        its cascade; or pass an explicit list of carried columns. Thin
        wrapper over rollup_metrics() (issue #17). The carried columns
        themselves stay leaf-grain (NaN on managers).
    on_error : str
        "skip" (default) — a failing combination emits a warning and is
        excluded from the outputs; a summary warning lists all failures
        at the end. "raise" — re-raise the first failure immediately.
    return_dropped : bool
        When True, a THIRD frame is returned containing every target_df
        row that was dropped (its combination failed / had no hierarchy
        branch), with all original columns plus a `reason` column —
        so dropped money is data, not log noise (issue #26). The same
        rows are ALWAYS attached as
        quotas_long.attrs['dropped_targets'] (as a list of record
        dicts — reconstruct with pd.DataFrame(...)), regardless of
        this flag. Feed the frame to route_targets() to place the
        money on chosen recipients (issues #25/#32).

        The output also carries .attrs['cascade_row_keys'] (v0.21.0,
        issue #40): the exact columns identifying one cascade
        (group_keys + sub-target columns). apply_pins reads it when
        row_keys= is omitted, so pins Just Work on this frame even
        when metadata_cols add per-node columns.

        And .attrs['combo_report'] (v0.27.0, issue #20): one record per
        group-key combination — skipped + reason, targets_matched,
        rows_produced, n_gated_nodes, gate_relaxed, unallocated_total,
        weights_source ('fixed' | 'policy' | 'suggested_global' |
        'suggested_per_group' | 'default_attainment'),
        direction_mismatches (issue #19) and degenerate_fallback.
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
    """
    # ---- Argument validation -----------------------------------------
    if weights_mode not in _WEIGHTS_MODES:
        raise ValueError(f"weights_mode must be one of {_WEIGHTS_MODES}, "
                         f"got '{weights_mode}'.")
    if on_error not in _ON_ERROR:
        raise ValueError(f"on_error must be one of {_ON_ERROR}, "
                         f"got '{on_error}'.")
    if (metrics is not None and not callable(metrics)
            and suggest_config is not None):
        raise ValueError(
            "Pass either metrics=[MetricSpec, ...] (fixed slate) OR "
            "suggest_config={...} (data-driven weights) — not both. "
            "(A CALLABLE metrics= policy may coexist with suggest_config: "
            "combinations where it returns None use the suggested "
            "weights — issue #35.)"
        )
    missing_keys = [k for k in group_keys if k not in target_df.columns]
    if missing_keys:
        raise ValueError(f"group_keys {missing_keys} not found in target_df "
                         f"columns: {list(target_df.columns)}")
    if target_col not in target_df.columns:
        raise ValueError(f"target_col '{target_col}' not found in target_df.")
    missing_tax = [c for c in taxonomy if c not in hierarchy_df.columns]
    if missing_tax:
        raise ValueError(f"taxonomy columns {missing_tax} not found in "
                         f"hierarchy_df.")

    if level_names is None:
        level_names = list(taxonomy)

    # group_keys that can actually slice hierarchy_df (keys whose weights
    # are SHARED across their values never slice it — BFR-11)
    filter_keys = [k for k in group_keys if k in hierarchy_df.columns
                   and k not in _shared_keys]

    if sign_policy not in ("error", "signed", "nonnegative"):
        raise ValueError("sign_policy must be 'error', 'signed' or "
                         f"'nonnegative', got '{sign_policy}'.")
    if rounding not in _cents.ROUNDINGS:
        raise ValueError(f"rounding must be one of {_cents.ROUNDINGS}, "
                         f"got '{rounding}'.")
    if tie_break not in _cents.TIE_BREAKS:
        raise ValueError(f"tie_break must be one of {_cents.TIE_BREAKS}, "
                         f"got '{tie_break}'.")
    if allocate_at not in ("top_down", "leaf"):
        raise ValueError("allocate_at must be 'top_down' or 'leaf', "
                         f"got '{allocate_at}'.")
    if fallback_scope not in ("siblings", "cascade"):
        raise ValueError("fallback_scope must be 'siblings' or 'cascade', "
                         f"got '{fallback_scope}'.")
    _exact = unit is not None and rounding == "largest_remainder"

    # ---- Sign policy (BFR-01): never a silent zero ---------------------
    _neg_dropped: Optional[pd.DataFrame] = None
    _tnum = pd.to_numeric(target_df[target_col], errors="coerce")
    _neg = _tnum < 0
    if bool(_neg.any()):
        if sign_policy == "error":
            bad = target_df.loc[_neg]
            raise NegativeTargetError(
                f"cascade_many: {int(_neg.sum())} target row(s) are "
                f"negative (total {float(_tnum[_neg].sum()):,.2f}). Pass "
                f"sign_policy='signed' to cascade them with their sign "
                f"preserved, or 'nonnegative' to drop them into the "
                f"dropped-targets frame (reason='negative_target'). "
                f"First rows: {bad.head(5).to_dict('records')}",
                rows=bad.to_dict("records"),
                total=float(_tnum[_neg].sum()))
        if sign_policy == "nonnegative":
            _neg_dropped = target_df.loc[_neg].assign(
                reason="negative_target")
            warnings.warn(
                f"cascade_many: {int(_neg.sum())} negative target row(s) "
                f"totalling {float(_tnum[_neg].sum()):,.2f} were NOT "
                f"cascaded (sign_policy='nonnegative'); they are in the "
                f"dropped-targets frame with reason='negative_target'.",
                NegativeTargetWarning, stacklevel=3)
            target_df = target_df.loc[~_neg]

    # ---- Reference cents (BFR-15) --------------------------------------
    _ref_lookup: Dict[tuple, Dict[str, Tuple[float, float]]] = {}
    _ref_keys: List[str] = []
    if reference is not None and len(reference):
        _ref_keys = [c for c in target_df.columns
                     if c != target_col and c in reference.columns]
        _rb = ("base_quota" if "base_quota" in reference.columns
               else "cascaded_quota")
        for kv, grp in (reference.groupby(_ref_keys, sort=False,
                                          dropna=False)
                        if _ref_keys else [((), reference)]):
            if not isinstance(kv, tuple):
                kv = (kv,)
            _ref_lookup[tuple(kv)] = {
                str(n): (float(b), float(c)) for n, b, c in zip(
                    grp["node_id"], grp[_rb], grp["cascaded_quota"])}

    # Direction-mismatch policy (issue #19): with per_group suggestion,
    # a warning per (group x metric) floods the output. Unless the
    # caller EXPLICITLY set warn_on_direction_mismatch, per-combo runs
    # are silenced and one aggregated summary is emitted after the
    # loop; the per-combo mismatches always land in
    # attrs['combo_report'] (data, not noise).
    _user_set_dir_warn = (suggest_config is not None
                          and "warn_on_direction_mismatch"
                          in suggest_config)
    _summarize_dir = (suggest_config is not None
                      and weights_mode == "per_group"
                      and not _user_set_dir_warn)

    def _suggest(df_slice: pd.DataFrame,
                 silence_direction: bool = False,
                 ) -> Tuple[List[MetricSpec], Dict[str, Any]]:
        cfg = dict(suggest_config)
        if silence_direction:
            cfg["warn_on_direction_mismatch"] = False
        suggested, report = MetricSpec.suggest_weights(
            df_slice,
            target_column=cfg.pop("target_column"),
            candidate_metrics=cfg.pop("candidate_metrics"),
            **cfg,
        )
        return suggested, report

    def _report_flags(report: Dict[str, Any]) -> Tuple[List[str], bool]:
        mismatches = sorted(
            n for n, r in (report or {}).items()
            if r.get("direction_matches_data") is False)
        degenerate = any(r.get("degenerate") for r in (report or {}).values())
        return mismatches, degenerate

    # Global weights resolved once, if applicable
    metrics_policy = metrics if callable(metrics) else None
    global_metrics: Optional[List[MetricSpec]] = (
        None if callable(metrics) else metrics)
    _global_report: Dict[str, Any] = {}
    if suggest_config is not None and weights_mode == "global":
        global_metrics, _global_report = _suggest(hierarchy_df)

    quota_frames: List[pd.DataFrame] = []
    weight_frames: List[pd.DataFrame] = []
    failures: List[Tuple[tuple, str]] = []
    dropped_frames: List[pd.DataFrame] = []
    combo_records: List[Dict[str, Any]] = []   # issue #20
    id_map_records: List[Dict[str, Any]] = []  # issue #18

    passthrough_cols = [c for c in target_df.columns
                        if c not in group_keys and c != target_col]

    # ---- Iterate combinations (prepare once ... ) ----------------------
    for combo_vals, combo_targets in target_df.groupby(group_keys, sort=False):
        if not isinstance(combo_vals, tuple):
            combo_vals = (combo_vals,)
        combo_dict = dict(zip(group_keys, combo_vals))
        try:
            # 1. Filter the hierarchy to this combination
            df_slice = hierarchy_df
            for k in filter_keys:
                df_slice = df_slice[df_slice[k] == combo_dict[k]]
            if df_slice.empty:
                raise ValueError(
                    f"hierarchy_df has no rows for combination {combo_dict} "
                    f"(filtered on {filter_keys})."
                )

            # 2. Identify a single root for the slice
            roots = df_slice[taxonomy[0]].dropna().unique()
            if len(roots) != 1:
                raise ValueError(
                    f"Combination {combo_dict} yields {len(roots)} distinct "
                    f"'{taxonomy[0]}' roots ({list(roots)[:5]}); expected "
                    f"exactly 1. Add '{taxonomy[0]}' to group_keys or "
                    f"pre-split the data."
                )
            root = str(roots[0])

            # 2b. Weight-fallback ladder (BFR-12): coarser-grain tiers of
            # the SAME metric are materialised as synthetic columns.
            _tier_cols: List[str] = []
            _coarse_tiers: Dict[int, str] = {}
            for _ti, _ent in enumerate(weight_fallback or [], start=1):
                if (isinstance(_ent, (list, tuple)) and _ent
                        and all(isinstance(x, str) for x in _ent)):
                    _coarse = hierarchy_df
                    for k in filter_keys:
                        if k in _ent:
                            _coarse = _coarse[_coarse[k] == combo_dict[k]]
                    _num = [c for c in hierarchy_df.columns
                            if c not in taxonomy and c not in group_keys
                            and c != target_col
                            and pd.api.types.is_numeric_dtype(
                                hierarchy_df[c])]
                    _agg = (_coarse.groupby(list(taxonomy), sort=False,
                                            dropna=False)[_num].sum()
                            .rename(columns={c: f"__t{_ti}__{c}"
                                             for c in _num})
                            .reset_index())
                    df_slice = df_slice.merge(_agg, on=list(taxonomy),
                                              how="left")
                    _tier_cols += [f"__t{_ti}__{c}" for c in _num]
                    _coarse_tiers[_ti] = "grain:" + "+".join(_ent)

            # 3. Build the hierarchy ONCE for this combination
            h = SalesHierarchy()
            metric_cols = [c for c in hierarchy_df.columns
                           if c not in taxonomy and c not in group_keys
                           and c != target_col
                           and c not in (metadata_cols or [])] + _tier_cols
            h.from_dataframe(df_slice, path_cols=taxonomy,
                             metrics_cols=metric_cols,
                             brand_new_col=brand_new_col,
                             on_collision=on_collision,
                             metadata_cols=metadata_cols)
            cascader = QuotaCascader(h)
            for _san, _orig in (h.id_map or {}).items():   # issue #18
                id_map_records.append({**combo_dict, "sanitized": _san,
                                       "original": _orig})

            # 4. Combo-level FALLBACK slate (suggested / global /
            # legacy), resolved lazily. Callable policies (issues
            # #35/#51/#53) are evaluated PER TARGET ROW with the FULL
            # cascade identity — group keys + sub-target columns, values
            # passed VERBATIM (#52: this package never case-normalizes)
            # — and a None return falls through to this fallback.
            combo_report_flags: Tuple[List[str], bool] = ([], False)
            _rep: Dict[str, Any] = {}
            _fb: Dict[str, Any] = {}

            def _fallback():
                nonlocal combo_report_flags, _rep
                if "slate" in _fb:
                    return _fb["slate"], _fb["source"]
                if (suggest_config is not None
                        and weights_mode == "per_group"):
                    slate, _rep = _suggest(
                        df_slice, silence_direction=_summarize_dir
                        or ("warn_on_direction_mismatch" in suggest_config
                            and not suggest_config[
                                "warn_on_direction_mismatch"]))
                    combo_report_flags = _report_flags(_rep)
                    source = "suggested_per_group"
                else:
                    slate = global_metrics
                    if suggest_config is not None:
                        source = "suggested_global"
                        combo_report_flags = _report_flags(_global_report)
                    elif global_metrics is not None:
                        source = "fixed"
                    else:
                        source = "default_attainment"
                _fb["slate"], _fb["source"] = slate, source
                return slate, source

            def _validate_slate(val, what, ident):
                if val is not None and not (
                        isinstance(val, list)
                        and all(isinstance(m, MetricSpec) for m in val)):
                    raise ValueError(
                        f"{what} callable must return a list of "
                        f"MetricSpec or None for {ident}, got "
                        f"{type(val).__name__}.")

            def _add_weights_record(slate, gates, source, extra):
                # The AUTHORITATIVE record of what drove the run (issue
                # #50): blend slate (or the legacy default), gate slate,
                # provenance, per-metric suggest-fallback flags — tagged
                # with the sub-target columns when per-row policies are
                # in play (#51). Never re-derive by re-invoking your
                # callables.
                if slate:
                    wdf = MetricSpec.normalized_weights(slate)
                else:                 # legacy '_Attainment' default path
                    wdf = pd.DataFrame([{
                        "metric": "_Attainment",
                        "direction": "proportional",
                        "input_weight": 1.0, "normalized_share": 1.0,
                        "active": True,
                    }])
                wdf["role"] = "blend"
                wdf["gate_threshold"] = None
                wdf["gate_mode"] = None
                if gates:
                    gdf = pd.DataFrame([{
                        "metric": g.name, "direction": g.direction,
                        "input_weight": None, "normalized_share": None,
                        "active": True, "role": "gate",
                        "gate_threshold": g.gate_threshold,
                        "gate_mode": g.gate_mode,
                    } for g in gates])
                    wdf = pd.concat([wdf, gdf], ignore_index=True)
                wdf["weights_source"] = source
                deg_map: Dict[str, bool] = {}
                if source == "suggested_per_group":
                    deg_map = {n: bool(r.get("degenerate"))
                               for n, r in (_rep or {}).items()}
                elif source == "suggested_global":
                    deg_map = {n: bool(r.get("degenerate"))
                               for n, r in (_global_report or {}).items()}
                wdf["degenerate"] = (wdf["metric"].map(deg_map)
                                     .fillna(False) if deg_map else False)
                for k_, v_ in {**combo_dict, **extra}.items():
                    wdf[k_] = v_
                weight_frames.append(wdf)

            # 4b. Row plans (issue #51): resolve slates for EVERY target
            # row BEFORE cascading, so a callable error still skips the
            # whole combination atomically (on_error contract).
            _per_row = (metrics_policy is not None
                        or callable(gate_metrics))
            static_gates = (None if callable(gate_metrics)
                            else gate_metrics)
            row_plans = []
            if _per_row:
                for _, trow in combo_targets.iterrows():
                    g_full = {**combo_dict,
                              **{c: trow[c] for c in passthrough_cols}}
                    if metrics_policy is not None:
                        row_metrics = metrics_policy(dict(g_full))
                        _validate_slate(row_metrics, "metrics", g_full)
                        if row_metrics is None:
                            row_metrics, row_source = _fallback()
                        else:
                            row_source = "policy"
                    else:
                        row_metrics, row_source = _fallback()
                    if callable(gate_metrics):
                        row_gates = gate_metrics(dict(g_full))
                        _validate_slate(row_gates, "gate_metrics",
                                        g_full)
                    else:
                        row_gates = static_gates
                    _add_weights_record(
                        row_metrics, row_gates, row_source,
                        {c: trow[c] for c in passthrough_cols})
                    row_plans.append((trow, row_metrics, row_gates,
                                      row_source))
                _srcs = {rp[3] for rp in row_plans}
                weights_source = (_srcs.pop() if len(_srcs) == 1
                                  else "mixed")
            else:
                combo_metrics, weights_source = _fallback()
                _add_weights_record(combo_metrics, static_gates,
                                    weights_source, {})
                row_plans = [(trow, combo_metrics, static_gates,
                              weights_source)
                             for _, trow in combo_targets.iterrows()]

            # 5. Cascade every sub-target row against the prepared group
            _rows_produced = 0
            _gated_union: set = set()
            _relaxed_any = False
            _unallocated_total = 0.0
            _zero_events: List[Dict[str, Any]] = []    # issue #66
            _carveouts: set = set()
            # Excluded leaves (BFR-19) are pinned at exactly 0.
            _excl_ids: List[str] = []
            if _excluded:
                _inv = {str(o): sn for sn, o in (h.id_map or {}).items()}
                _m = pd.Series(False, index=df_slice.index)
                for _c, _vals in _excluded.items():
                    if _c in df_slice.columns:
                        _m |= df_slice[_c].isin(list(_vals))
                for _lv in df_slice.loc[_m, taxonomy[-1]].dropna().unique():
                    _nid = _inv.get(str(_lv), str(_lv))
                    if _nid in h.graph and _nid != root:
                        _excl_ids.append(_nid)
            for trow, row_metrics, row_gates, _src in row_plans:
                target = float(trow[target_col])
                call_kwargs = dict(cascade_kwargs)
                if _excl_ids:
                    _ov = dict(call_kwargs.get("new_ic_overrides") or {})
                    _ov.update({i: 0.0 for i in _excl_ids})
                    call_kwargs["new_ic_overrides"] = _ov
                # ---- weight-fallback ladder (BFR-12) ------------------
                _tier_offset = 0
                _tier_names: Dict[int, str] = {0: "primary"}
                if weight_fallback:
                    ladder: List[Any] = []
                    for _ti, _ent in enumerate(weight_fallback, start=1):
                        if isinstance(_ent, str) and _ent == "equal":
                            ladder.append("equal")
                            _tier_names[_ti] = "equal"
                        elif isinstance(_ent, MetricSpec):
                            ladder.append(_ent)
                            _tier_names[_ti] = _ent.name
                        elif _ti in _coarse_tiers:
                            if not row_metrics:
                                raise ValueError(
                                    "weight_fallback grain tiers need an "
                                    "explicit primary metrics= slate.")
                            ladder.append([
                                dataclasses.replace(
                                    m, columns=[
                                        f"__t{_ti}__{c}" for c in (
                                            m.resolved_columns()
                                            if m.columns is not None
                                            else [m.name])])
                                for m in row_metrics])
                            _tier_names[_ti] = _coarse_tiers[_ti]
                        elif (isinstance(_ent, (list, tuple)) and all(
                                isinstance(x, MetricSpec) for x in _ent)):
                            ladder.append(list(_ent))
                            _tier_names[_ti] = "+".join(
                                m.name for m in _ent)
                        else:
                            raise ValueError(
                                f"weight_fallback entry {_ent!r} must be a "
                                f"MetricSpec, a list of group-key names "
                                f"(coarser grain) or 'equal'.")
                    if "equal" not in ladder:
                        # no implicit equal split: an exhausted ladder is
                        # an error, never a silent basis change
                        pass
                    if fallback_scope == "cascade" and row_metrics:
                        def _has_signal(slate):
                            return any(
                                m.weight > 0 and cascader.
                                _aggregate_node_metric(root, m) != 0.0
                                for m in slate)
                        if not _has_signal(row_metrics):
                            for _k, _ent in enumerate(ladder, start=1):
                                if isinstance(_ent, str):
                                    break
                                _sl = [_ent] if isinstance(
                                    _ent, MetricSpec) else _ent
                                if _has_signal(_sl):
                                    row_metrics = _sl
                                    _tier_offset = _k
                                    ladder = ladder[_k:]
                                    break
                    call_kwargs["on_zero_metric"] = "fallback"
                    call_kwargs["metric_fallback"] = (
                        ladder if ladder else ["equal"])
                    if "equal" not in ladder and ladder:
                        call_kwargs["metric_fallback"] = ladder
                call_kwargs.setdefault("sign_policy", sign_policy)
                _tw: List[warnings.WarningMessage] = []
                with warnings.catch_warnings(record=True) as _tw:
                    warnings.simplefilter("always")
                    if allocate_at == "leaf":
                        quotas = _leaf_allocate(
                            cascader, root, target, row_metrics, row_gates,
                            hedge_multiplier, call_kwargs)
                    else:
                        quotas = cascader.cascade_quota(
                            root, target,
                            hedge_multiplier=hedge_multiplier,
                            metrics=row_metrics,
                            gate_metrics=row_gates,
                            verbose=verbose,
                            **call_kwargs,
                        )
                for _w in _tw:
                    if (weight_fallback and issubclass(
                            _w.category, BFRWarning)
                            and "zero-metric" in str(_w.message)):
                        continue    # the ladder made this an explicit choice
                    if "has ZERO signal" in str(_w.message) \
                            and weight_fallback:
                        continue
                    warnings.warn_explicit(_w.message, _w.category,
                                           _w.filename, _w.lineno)
                qdf = cascader.quotas_to_dataframe(
                    quotas, level_names=level_names,
                    unhedged_quotas="auto",
                    metadata_cols=metadata_cols,
                )
                qdf = qdf.rename(columns={"unhedged_quota": "base_quota"})
                # ---- exact-unit rounding + shares (BFR-02 / BFR-23) ----
                _refk = tuple(combo_dict.get(c, trow.get(c))
                              for c in _ref_keys)
                _finalize_layers(
                    qdf, cascader, quotas, root, target, hedge_multiplier,
                    unit=unit, rounding=rounding, tie_break=tie_break,
                    overrides=call_kwargs.get("new_ic_overrides") or {},
                    reference=(_ref_lookup.get(_refk)
                               if (_ref_lookup and keep_unaffected)
                               else None),
                    leaf_flat=(allocate_at == "leaf"))
                # ---- provenance (BFR-03 / BFR-12) ----------------------
                _reasons = getattr(cascader, "allocation_reasons", {}) or {}
                _gated = set(cascader.gated_nodes or ())
                _relaxed = set(cascader.gate_relaxed_nodes or ())
                qdf["allocation_reason"] = [
                    "target" if p_ is None
                    else "excluded" if n_ in _excl_ids
                    else _reasons.get(
                        n_, "gated" if (n_ in _gated
                                        and n_ not in _relaxed) else "metric")
                    for n_, p_ in zip(qdf["node_id"], qdf["parent"])]
                if _tier_offset > 0:
                    qdf["allocation_reason"] = qdf[
                        "allocation_reason"].replace(
                            {"metric": "metric_fallback"})
                if return_provenance and weight_fallback:
                    _prov = getattr(cascader, "share_provenance", {}) or {}
                    _tiers, _srcs_, _vals = [], [], []
                    for n_ in qdf["node_id"]:
                        pv = _prov.get(n_)
                        if pv is None:
                            _tiers.append(np.nan)
                            _srcs_.append(None)
                            _vals.append(np.nan)
                            continue
                        t_ = int(pv["weight_tier"]) + _tier_offset
                        if pv["weight_source"] == "equal":
                            src_ = "equal"
                        else:
                            src_ = _tier_names.get(t_, pv["weight_source"])
                        _tiers.append(t_)
                        _srcs_.append(src_)
                        _vals.append(pv["weight_value"])
                    qdf["weight_tier"] = _tiers
                    qdf["weight_source"] = _srcs_
                    qdf["weight_value"] = _vals
                if rollup_levels is not None and "level" in qdf.columns:
                    qdf = qdf[qdf["level"].isin(list(rollup_levels))
                              | qdf["is_leaf"]
                              | qdf["parent"].isna()].reset_index(drop=True)
                # Tag with group keys + sub-target identifiers + the target
                for k, v in combo_dict.items():
                    qdf[k] = v
                for c in passthrough_cols:
                    qdf[c] = trow[c]
                qdf[target_col] = target
                quota_frames.append(qdf)
                # Per-combination bookkeeping (issue #20)
                _rows_produced += len(qdf)
                _gated_union |= set(cascader.gated_nodes)
                _relaxed_any = _relaxed_any or bool(
                    cascader.gate_relaxed_nodes)
                _unallocated_total += float(cascader.unallocated or 0.0)
                _zero_events.extend(getattr(cascader, "zero_metric_events",
                                            []) or [])
                _carveouts |= set(getattr(cascader, "carveout_nodes",
                                          set()) or set())

            combo_records.append({
                **combo_dict,
                "skipped": False, "reason": None,
                "targets_matched": int(len(combo_targets)),
                "rows_produced": _rows_produced,
                "n_gated_nodes": len(_gated_union),
                "gate_relaxed": _relaxed_any,
                "unallocated_total": round(_unallocated_total, 2),
                "weights_source": weights_source,
                "direction_mismatches": combo_report_flags[0],
                "degenerate_fallback": combo_report_flags[1],
                # issue #66: zero-signal sibling sets + carve-outs are
                # DATA in the report, never an invisible basis change.
                "zero_metric_parents": sorted(
                    {e["parent"] for e in _zero_events}),
                "zero_metric_fallbacks": sorted(
                    {e["fallback_used"] for e in _zero_events}),
                "carveout_nodes": sorted(_carveouts),
            })

        except Exception as exc:  # noqa: BLE001 — reported per policy
            if on_error == "raise":
                raise
            failures.append((combo_vals, f"{type(exc).__name__}: {exc}"))
            combo_records.append({
                **combo_dict,
                "skipped": True,
                "reason": f"{type(exc).__name__}: {exc}",
                "targets_matched": int(len(combo_targets)),
                "rows_produced": 0, "n_gated_nodes": 0,
                "gate_relaxed": False, "unallocated_total": 0.0,
                "weights_source": None, "direction_mismatches": [],
                "degenerate_fallback": False,
            })
            # Issue #26: dropped money must be data, not log noise —
            # keep the full original target rows with the reason.
            dropped_frames.append(
                combo_targets.assign(reason=f"{type(exc).__name__}: {exc}"))
            warnings.warn(
                f"cascade_many: combination {combo_dict} skipped — "
                f"{type(exc).__name__}: {exc}",
                UserWarning,
                stacklevel=2,
            )

    if failures:
        warnings.warn(
            f"cascade_many finished with {len(failures)} of "
            f"{target_df.groupby(group_keys).ngroups} combination(s) "
            f"skipped: {[dict(zip(group_keys, f[0])) for f in failures[:10]]}",
            UserWarning,
            stacklevel=2,
        )

    # ---- Assemble tidy long outputs ------------------------------------
    id_cols = group_keys + passthrough_cols + [target_col]
    if quota_frames:
        quotas_long = pd.concat(quota_frames, ignore_index=True)
        lead = [c for c in id_cols if c in quotas_long.columns]
        rest = [c for c in quotas_long.columns if c not in lead]
        quotas_long = quotas_long[lead + rest]
    else:
        quotas_long = pd.DataFrame()

    if weight_frames:
        weights_long = pd.concat(weight_frames, ignore_index=True)
        lead = [c for c in group_keys if c in weights_long.columns]
        rest = [c for c in weights_long.columns if c not in lead]
        weights_long = weights_long[lead + rest]
    else:
        weights_long = pd.DataFrame()

    # ---- Dropped-targets frame (issue #26) ------------------------------
    # Always available on the output's attrs; opt into an explicit third
    # return value with return_dropped=True.
    if _neg_dropped is not None:
        dropped_frames.append(_neg_dropped)
    if dropped_frames:
        dropped_long = pd.concat(dropped_frames, ignore_index=True)
    else:
        dropped_long = pd.DataFrame(
            columns=list(target_df.columns) + ["reason"])
    # Stored as RECORDS, not a DataFrame: pandas compares .attrs with ==
    # during pd.concat, and a DataFrame value there makes concatenating
    # two cascade outputs raise "truth value is ambiguous". Reconstruct
    # with pd.DataFrame(quotas_long.attrs['dropped_targets']).
    quotas_long.attrs["dropped_targets"] = dropped_long.to_dict("records")
    # Cascade-identity stamp (issue #40): the columns that identify ONE
    # cascade in this frame. apply_pins(row_keys=None) reads this instead
    # of inferring keys from "every non-structural column" — which broke
    # silently when per-node columns (metadata_cols) were present.
    # Stored as a plain list of strings (attrs-concat safe).
    quotas_long.attrs["cascade_row_keys"] = list(group_keys) + \
        [c for c in passthrough_cols if c in quotas_long.columns]
    # Per-combination diagnostics (issue #20). Stored as RECORDS
    # (attrs-concat safe); reconstruct with
    # pd.DataFrame(quotas_long.attrs['combo_report']).
    quotas_long.attrs["combo_report"] = combo_records
    # Sanitized-id mapping per combination (issue #18) — records, like
    # the other attrs. Also normalize the original_id/original_parent
    # columns batch-wide: combos WITHOUT renames emitted no column, so
    # concat left NaN where the contract says "the id itself".
    quotas_long.attrs["id_map"] = id_map_records
    quotas_long.attrs["unit"] = unit if _exact else None
    if "_raw_base" in quotas_long.columns:
        if _ref_lookup:
            _rr = []
            _kcols = _ref_keys
            for d in quotas_long.to_dict("records"):
                rk = tuple(d[c] for c in _kcols)
                rv = _ref_lookup.get(rk, {}).get(str(d["node_id"]))
                if rv is None:
                    continue
                if abs(d["base_quota"] - rv[0]) > 1e-9:
                    _rr.append({**{c: d[c] for c in _kcols},
                                "node_id": d["node_id"],
                                "is_leaf": d["is_leaf"],
                                "reference": rv[0],
                                "new": d["base_quota"],
                                "delta": round(d["base_quota"] - rv[0], 6),
                                "cause": (
                                    "allocation_changed"
                                    if abs(d["_raw_base"] - rv[0])
                                    >= (unit or 0.01) else
                                    "rounding_residual")})
            quotas_long.attrs["reference_report"] = _cents.Records(_rr)
        quotas_long = quotas_long.drop(columns=["_raw_base"])
    if "original_id" in quotas_long.columns:
        quotas_long["original_id"] = quotas_long["original_id"].where(
            quotas_long["original_id"].notna(), quotas_long["node_id"])
    if "original_parent" in quotas_long.columns:
        quotas_long["original_parent"] = \
            quotas_long["original_parent"].where(
                quotas_long["original_parent"].notna()
                | quotas_long["parent"].isna(),
                quotas_long["parent"])

    # Aggregated direction-mismatch summary (issue #19): one warning
    # for the whole batch instead of one per (group x metric).
    if _summarize_dir:
        n_suggested = sum(1 for r in combo_records
                          if r["weights_source"] == "suggested_per_group")
        counts: Dict[str, int] = {}
        for r in combo_records:
            for m in r["direction_mismatches"]:
                counts[m] = counts.get(m, 0) + 1
        if counts:
            detail = ", ".join(f"'{m}' in {n}/{n_suggested} combinations"
                               for m, n in sorted(counts.items()))
            warnings.warn(
                f"suggest_weights direction mismatches across the batch: "
                f"{detail}. Directions were kept as declared. Per-combo "
                f"detail in quotas_long.attrs['combo_report'] "
                f"('direction_mismatches'). Set "
                f"warn_on_direction_mismatch in suggest_config to True "
                f"for per-group warnings or False to silence.",
                UserWarning, stacklevel=2,
            )

    # Explainability rollups (issue #49) — see rollup_metrics (#17).
    if attach_metrics:
        if attach_metrics is True:
            roll_cols = [c for c in (metadata_cols or [])
                         if c in quotas_long.columns
                         and pd.api.types.is_numeric_dtype(
                             quotas_long[c])]
            if not roll_cols:
                raise ValueError(
                    "attach_metrics=True needs numeric metric columns "
                    "carried via metadata_cols=[...] (v0.8.0; carries "
                    "metric values too — issue #16).")
        else:
            roll_cols = list(attach_metrics)
        stamped = dict(quotas_long.attrs)
        quotas_long = rollup_metrics(quotas_long, roll_cols)
        quotas_long.attrs.update(stamped)

    if return_dropped:
        return quotas_long, weights_long, dropped_long
    return quotas_long, weights_long


@dataclasses.dataclass
class Identity:
    """
    A cross-measure identity ``total = sum(signed components)`` (BFR-11).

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
    """
    total: str
    components: List[str]
    measure_col: str
    mode: str = "derive_total"
    tolerance: float = 0.0
    residual_to: Optional[str] = None

    def __post_init__(self):
        if self.mode not in ("derive_total", "check", "constrain"):
            raise ValueError("Identity.mode must be 'derive_total', "
                             f"'check' or 'constrain', got '{self.mode}'.")
        self.components = list(self.components)
        if not self.components:
            raise ValueError("Identity needs at least one component.")
        if self.total in self.components:
            raise ValueError("Identity.total cannot be one of its "
                             "components.")

    @property
    def gap_name(self) -> str:
        return f"{self.total}__bridge_gap"


def cascade_many(
    hierarchy_df: pd.DataFrame,
    target_df: pd.DataFrame,
    group_keys: List[str],
    target_col: str,
    taxonomy: List[str],
    metrics: Optional[Union[
        List[MetricSpec],
        Callable[[Dict[str, Any]], Optional[List[MetricSpec]]],
    ]] = None,
    gate_metrics: Optional[Union[
        List[MetricSpec],
        Callable[[Dict[str, Any]], Optional[List[MetricSpec]]],
    ]] = None,
    hedge_multiplier: Union[float, Dict[str, float]] = 1.0,
    suggest_config: Optional[Dict[str, Any]] = None,
    weights_mode: str = "global",
    level_names: Optional[List[str]] = None,
    brand_new_col: Optional[str] = None,
    metadata_cols: Optional[List[str]] = None,
    on_error: str = "skip",
    on_collision: str = "suffix",
    verbose: bool = False,
    return_dropped: bool = False,
    attach_metrics: Union[bool, List[str]] = False,
    *,
    sign_policy: str = "error",
    unit: Optional[float] = 0.01,
    rounding: str = "largest_remainder",
    tie_break: str = "stable",
    floor_col: Optional[str] = None,
    floors: Optional[pd.DataFrame] = None,
    on_floor_exceeds_target: str = "error",
    identities: Optional[List[Identity]] = None,
    shared_weights_across: Optional[List[str]] = None,
    weight_fallback: Optional[List[Any]] = None,
    fallback_scope: str = "cascade",
    return_provenance: bool = True,
    reference: Optional[pd.DataFrame] = None,
    keep_unaffected: bool = True,
    pool_map: Optional[Union[Mapping[str, Mapping[Any, Any]],
                             Callable[[Dict[str, Any]], Any]]] = None,
    pool_col: str = "pool_id",
    exclusive_pools: Optional[List[Any]] = None,
    excluded: Optional[Dict[str, list]] = None,
    pending: str = "block_and_report",
    allocate_at: str = "top_down",
    rollup_levels: Optional[List[str]] = None,
    metrics_by_group: Optional[Mapping[Any, List[MetricSpec]]] = None,
    metrics_by_group_keys: Optional[List[str]] = None,
    **cascade_kwargs: Any,
) -> Union[Tuple[pd.DataFrame, pd.DataFrame],
           Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """
    Cascade many targets across many segment combinations in one call.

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

        Mixed strategies (issue #35, v0.19.0): pass a CALLABLE that
        returns a fixed slate — honored verbatim — or None to fall
        through. Since v0.33.0 (issue #51) the callable receives the
        FULL cascade identity: group keys AND every sub-target column
        (e.g. sales_motion, fiscal_quarter), evaluated per target
        row, with values passed VERBATIM (never case-normalized —
        issue #52). Per-sub-target routing is therefore just the
        mapping pattern below (issue #53). With `suggest_config` present, None means "use the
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

        Conditional gating (issue #14, v0.15.0): pass a CALLABLE that
        returns the gate list (or None for "no gates"). Since v0.33.0
        (issue #51) it receives the FULL cascade identity (group keys +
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

        Family/edition entitlement bridges (issue #27, e.g. a Cloud
        product gating on its OnPrem counterpart's seats) are a RECIPE,
        not an API: compute the bridged column in pandas (consumer-
        owned edition map; sum-vs-max is your catalog decision) and
        gate on it here. See README "Recipes"; pinned by
        tests/test_family_bridge_recipe.py.
    hedge_multiplier : float | dict | HedgeByDepth
        Passed to cascade_quota. A HedgeByDepth spec (issue #13) is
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

        Direction-mismatch warnings in per_group mode (issue #19,
        v0.27.0): unless you explicitly set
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
        Columns carried through to the LEAF rows of quotas_long_df
        (issue #7) — and despite the name, that includes METRIC columns
        (issue #16): list `employee_count` here and every leaf row
        carries its value, so pipeline-coverage / capacity analysis
        needs no re-join against the source frame. Carried columns are
        excluded from AUTO metric ingestion, but explicit MetricSpecs
        still resolve them (they remain node attributes) — so a column
        can drive the cascade AND ride along in the output; cascade
        numbers are identical either way (pinned by test). Non-leaf
        rows show NaN: these are leaf-grain values.

        Key identities (the #16 footgun): a HIERARCHY LEAF is
        identified by the deepest taxonomy column (plus any group_keys
        that exist in hierarchy_df); a CASCADE ROW is identified by
        group_keys + sub-target columns (e.g. fiscal_quarter). Columns
        that live only in target_df (a sales type not present in
        hierarchy_df) are NOT valid join keys for leaf-grain data.
    attach_metrics : bool | list[str]
        Explainability rollups (issue #49). True — every numeric
        metadata_cols column gets a ``<col>_subtree`` companion holding
        each node's subtree aggregate (sum over descendant leaves) for
        its cascade; or pass an explicit list of carried columns. Thin
        wrapper over rollup_metrics() (issue #17). The carried columns
        themselves stay leaf-grain (NaN on managers).
    on_error : str
        "skip" (default) — a failing combination emits a warning and is
        excluded from the outputs; a summary warning lists all failures
        at the end. "raise" — re-raise the first failure immediately.
    return_dropped : bool
        When True, a THIRD frame is returned containing every target_df
        row that was dropped (its combination failed / had no hierarchy
        branch), with all original columns plus a `reason` column —
        so dropped money is data, not log noise (issue #26). The same
        rows are ALWAYS attached as
        quotas_long.attrs['dropped_targets'] (as a list of record
        dicts — reconstruct with pd.DataFrame(...)), regardless of
        this flag. Feed the frame to route_targets() to place the
        money on chosen recipients (issues #25/#32).

        The output also carries .attrs['cascade_row_keys'] (v0.21.0,
        issue #40): the exact columns identifying one cascade
        (group_keys + sub-target columns). apply_pins reads it when
        row_keys= is omitted, so pins Just Work on this frame even
        when metadata_cols add per-node columns.

        And .attrs['combo_report'] (v0.27.0, issue #20): one record per
        group-key combination — skipped + reason, targets_matched,
        rows_produced, n_gated_nodes, gate_relaxed, unallocated_total,
        weights_source ('fixed' | 'policy' | 'suggested_global' |
        'suggested_per_group' | 'default_attainment'),
        direction_mismatches (issue #19) and degenerate_fallback.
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
    sign_policy : "error" | "signed" | "nonnegative"   (BFR-01)
        "error" (default) raises NegativeTargetError listing the
        negative rows. "signed" cascades them with their sign preserved
        (children take the parent's sign; the brand-new carve-out is
        off for negative targets, so zero-weight leaves get exactly 0).
        "nonnegative" drops negative rows into the dropped-targets
        frame with reason="negative_target" — never a silent zero.
    unit, rounding, tie_break                          (BFR-02)
        Money is held in whole units (``unit=0.01`` -> cents) and each
        sibling set is split by the largest-remainder method against
        its parent's already-rounded units, so parent == sum(children)
        holds in integer units at every depth and the root equals the
        target. ``tie_break`` ("stable" = hierarchy order, "by_key" =
        node id, "largest_value") makes re-runs byte-identical.
        ``rounding="independent"`` or ``unit=None`` restores the
        pre-0.47 per-row round(x, 2); ``rounding="none"`` returns
        un-rounded floats.
    floor_col, floors, on_floor_exceeds_target         (BFR-08)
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
    identities, shared_weights_across                  (BFR-11)
        See :class:`Identity`. ``shared_weights_across=["component"]``
        guarantees one share vector across the values of those columns
        (they never slice the hierarchy); gaps and derived totals are
        reported in ``attrs['identity_report']``.
    weight_fallback, fallback_scope, return_provenance (BFR-12)
        An explicit fallback ladder tried when the primary metric has
        no signal: a MetricSpec (alternative metric), a list of
        group-key NAMES (the same metric aggregated at that coarser
        grain) or "equal". ``fallback_scope="cascade"`` picks one tier
        for a whole cascade, "siblings" per sibling set. Output gains
        ``weight_tier`` / ``weight_source`` / ``weight_value``.
    reference, keep_unaffected                         (BFR-15)
        Previously published frame: wherever a published cent is still
        a valid rounding of the new allocation it is reused, so
        unrelated leaves do not churn. ``attrs['reference_report']``
        lists every changed node with its cause.
    pool_map, pool_col, exclusive_pools, excluded, pending  (BFR-19)
        Declarative routing. ``pool_map={col: {source: pool}}`` remaps
        target values (original kept in ``<col>__source``); a value
        mapped to None is a PENDING rule — blocked and reported
        (``attrs['blocked_targets']``) or raised (pending="error"). A
        callable returns the pool id written to ``pool_col``.
        ``exclusive_pools`` leaves belong to that pool only;
        ``excluded={col: [values]}`` pins matching leaves at 0.
        ``attrs['routing_summary']`` proves
        input == allocated + blocked + dropped, in units.
    allocate_at, rollup_levels                         (BFR-21)
        "leaf" allocates once across all leaves of a pool and derives
        every ancestor as an exact sum.
    metrics_by_group                                   (BFR-23)
        ``{(key values...): [MetricSpec, ...]}`` keyed on
        ``metrics_by_group_keys`` (default ``group_keys``); None or "*"
        is a wildcard. Unmatched groups use ``metrics``. Output rows
        carry ``share_of_parent`` / ``share_of_pool`` from the actual
        normalised weights (share_of_pool x target == the un-rounded
        amount) and ``allocation_reason`` (BFR-03).
    """
    if isinstance(group_keys, str):
        group_keys = [group_keys]
    if not group_keys and not callable(pool_map):
        # (a callable pool_map supplies the grouping column itself)
        top = taxonomy[0] if taxonomy else "company"
        raise ValueError(
            "cascade_many: group_keys is empty. It must name at least one "
            "column present in BOTH hierarchy_df and target_df; each "
            "distinct combination is one cascade. For a single tree with "
            f"no segments, use the top taxonomy column — group_keys=['{top}'] "
            f"— and put the same '{top}' value on each target row.")
    if on_floor_exceeds_target not in ("error", "scale", "report"):
        raise ValueError("on_floor_exceeds_target must be 'error', 'scale' "
                         f"or 'report', got '{on_floor_exceeds_target}'.")
    if pending not in ("block_and_report", "error"):
        raise ValueError("pending must be 'block_and_report' or 'error', "
                         f"got '{pending}'.")
    group_keys = list(group_keys)
    tdf = target_df.copy()
    hdf = hierarchy_df
    u = unit if unit is not None else 0.01
    shared = tuple(shared_weights_across or ())
    identities = list(identities or [])
    identity_report: List[Dict[str, Any]] = []
    missing_keys = [k for k in group_keys if k not in tdf.columns
                    and not (callable(pool_map) and k == pool_col)]
    if missing_keys:
        raise ValueError(f"group_keys {missing_keys} not found in target_df "
                         f"columns: {list(tdf.columns)}")
    if target_col not in tdf.columns:
        raise ValueError(f"target_col '{target_col}' not found in target_df.")

    # ---- identities: source bridge gaps (BFR-11) -----------------------
    for idn in identities:
        mc = idn.measure_col
        if mc not in tdf.columns:
            raise ValueError(f"Identity.measure_col '{mc}' not in target_df.")
        if idn.mode != "derive_total":
            continue
        other = [c for c in tdf.columns if c not in (mc, target_col)]
        tot_rows = tdf[tdf[mc] == idn.total]
        comp = tdf[tdf[mc].isin(idn.components)]
        gaps = []
        for _, tr in tot_rows.iterrows():
            sel = comp
            for c in other:
                sel = sel[sel[c] == tr[c]]
            src = _cents.to_units(tr[target_col], u)
            got = int(sum(_cents.to_units(v, u) for v in sel[target_col]))
            gap = src - got
            identity_report.append({
                **{c: tr[c] for c in other}, "identity": idn.total,
                "node_id": None, "kind": "source",
                "expected": _cents.from_units(src, u),
                "actual": _cents.from_units(got, u),
                "gap": _cents.from_units(gap, u),
                "status": "ok" if gap == 0 else "bridge_gap"})
            if gap != 0:
                g_row = tr.copy()
                g_row[mc] = idn.gap_name
                g_row[target_col] = _cents.from_units(gap, u)
                gaps.append(g_row)
        tdf = tdf[tdf[mc] != idn.total]
        if gaps:
            tdf = pd.concat([tdf, pd.DataFrame(gaps)], ignore_index=True)
            warnings.warn(
                f"Identity '{idn.total}': {len(gaps)} source cell(s) do not "
                f"bridge (total != sum of components). The gap is cascaded "
                f"as '{idn.gap_name}' and listed in "
                f"attrs['identity_report'].", IdentityBreakWarning,
                stacklevel=2)
    input_units = int(sum(_cents.to_units(v, u) for v in tdf[target_col]))

    # ---- pools (BFR-19) -------------------------------------------------
    blocked = pd.DataFrame(columns=list(tdf.columns) + ["reason"])
    if pool_map is not None:
        pend = pd.Series(False, index=tdf.index)
        if callable(pool_map):
            vals = [pool_map(dict(r)) for r in tdf.to_dict("records")]
            tdf[pool_col] = vals
            pend = tdf[pool_col].isna()
            if pool_col not in hdf.columns:
                raise ValueError(
                    f"A callable pool_map writes '{pool_col}' on the "
                    f"targets; hierarchy_df needs the same column to "
                    f"say which leaves belong to each pool.")
            if pool_col not in group_keys:
                group_keys.append(pool_col)
        else:
            for col, mp in pool_map.items():
                if col not in tdf.columns:
                    raise ValueError(f"pool_map column '{col}' is not in "
                                     f"target_df.")
                src = tdf[col]
                mapped = src.map(lambda v, mp=mp: mp[v] if v in mp else v)
                pend |= src.map(lambda v, mp=mp: v in mp and mp[v] is None)
                if bool((mapped.astype(object) != src.astype(object)).any()):
                    tdf[f"{col}__source"] = src
                tdf[col] = mapped
        if bool(pend.any()):
            if pending == "error":
                raise ValueError(
                    f"pool_map: {int(pend.sum())} target row(s) hit a "
                    f"PENDING rule: "
                    f"{tdf[pend].head(5).to_dict('records')}")
            blocked = tdf[pend].assign(reason="pending_rule")
            warnings.warn(
                f"cascade_many: {int(pend.sum())} target row(s) totalling "
                f"{float(tdf.loc[pend, target_col].sum()):,.2f} are BLOCKED "
                f"by a pending pool rule (attrs['blocked_targets']).",
                BFRWarning, stacklevel=2)
            tdf = tdf[~pend]
    if exclusive_pools:
        fk = [k for k in group_keys if k in hdf.columns]
        pk = pool_col if pool_col in hdf.columns else (
            fk[0] if len(fk) == 1 else None)
        if pk is None:
            raise ValueError(
                "exclusive_pools needs to know which column names the "
                f"pool: put '{pool_col}' on hierarchy_df (or use exactly "
                f"one hierarchy group key).")
        leafc = taxonomy[-1]
        in_ex = hdf[pk].isin(list(exclusive_pools))
        ex_leaves = set(hdf.loc[in_ex, leafc])
        hdf = hdf[~(hdf[leafc].isin(ex_leaves) & ~in_ex)]

    # ---- per-group metric maps (BFR-23) ---------------------------------
    if metrics_by_group is not None:
        if callable(metrics):
            raise ValueError("Pass metrics_by_group OR a callable metrics= "
                             "policy, not both.")
        static = metrics
        mkeys = list(metrics_by_group_keys or group_keys)
        table = []
        for key, slate in metrics_by_group.items():
            kt = key if isinstance(key, tuple) else (key,)
            if len(kt) != len(mkeys):
                raise ValueError(
                    f"metrics_by_group key {key!r} has {len(kt)} value(s) "
                    f"but metrics_by_group_keys is {mkeys}.")
            table.append((kt, list(slate)))

        def _by_group(g, _t=table, _k=mkeys, _s=static):
            for kt, slate in _t:
                if all(v is None or (isinstance(v, str) and v == "*")
                       or g.get(c) == v for c, v in zip(_k, kt)):
                    return slate
            return _s
        metrics = _by_group

    # ---- shared weights (BFR-11) ----------------------------------------
    for k in shared:
        if k not in tdf.columns:
            raise ValueError(f"shared_weights_across column '{k}' is not in "
                             f"target_df.")
    sh_in_h = [k for k in shared if k in hdf.columns]
    if sh_in_h:
        gb = list(taxonomy) + [k for k in group_keys
                               if k in hdf.columns and k not in shared]
        num = [c for c in hdf.columns if c not in gb and c not in sh_in_h
               and pd.api.types.is_numeric_dtype(hdf[c])]
        oth = [c for c in hdf.columns if c not in gb and c not in sh_in_h
               and c not in num]
        hdf = (hdf.groupby(gb, sort=False, dropna=False)
               .agg({**{c: "sum" for c in num},
                     **{c: "first" for c in oth}}).reset_index())

    # ---- floors: reserve first (BFR-08) ---------------------------------
    floor_plan: Dict[tuple, Dict[str, Any]] = {}
    floor_report: List[Dict[str, Any]] = []
    id_cols_pre = [c for c in tdf.columns if c != target_col]
    if floor_col is not None:
        hm = hedge_multiplier
        if not (isinstance(hm, (int, float)) and float(hm) == 1.0):
            raise ValueError(
                "Floors are placed on the base layer: use "
                "hedge_multiplier=1.0 and add overassignment afterwards "
                "with apply_uplift().")
        leafc = taxonomy[-1]
        hk = [k for k in group_keys if k in hdf.columns and k not in shared]
        if floors is None:
            if floor_col not in hdf.columns:
                raise ValueError(f"floor_col '{floor_col}' is not in "
                                 f"hierarchy_df (or pass floors=<frame>).")
            fdf = hdf[hk + [leafc, floor_col]].copy()
            hdf = hdf.drop(columns=[floor_col])
        else:
            fdf = floors.copy()
            if floor_col not in fdf.columns or leafc not in fdf.columns:
                raise ValueError(
                    f"floors needs columns '{leafc}' and '{floor_col}'.")
        fdf = fdf[pd.to_numeric(fdf[floor_col], errors="coerce")
                  .fillna(0) != 0].copy()
        fdf["_used"] = False
        known = set(hdf[leafc].astype(str))
        bad = fdf[~fdf[leafc].astype(str).isin(known)]
        if len(bad):
            raise FloorError(
                f"{len(bad)} floor row(s) totalling "
                f"{float(bad[floor_col].sum()):,.2f} reference leaves that "
                f"do not exist in hierarchy_df: "
                f"{bad.drop(columns=['_used']).head(5).to_dict('records')}",
                rows=bad.drop(columns=["_used"]).to_dict("records"))
        jcols = [c for c in fdf.columns
                 if c in id_cols_pre and c not in (leafc,)]
        for ix, tr in tdf.iterrows():
            f = fdf
            for c in jcols:
                f = f[f[c] == tr[c]]
            sl = hdf
            for k in hk:
                if k in tdf.columns:
                    sl = sl[sl[k] == tr[k]]
            f = f[f[leafc].isin(set(sl[leafc]))]
            if not len(f):
                continue
            fdf.loc[f.index, "_used"] = True
            per_leaf: Dict[str, int] = {}
            for lf, amt in zip(f[leafc], f[floor_col]):
                per_leaf[str(lf)] = per_leaf.get(str(lf), 0) + \
                    _cents.to_units(amt, u)
            tgt_u = _cents.to_units(tr[target_col], u)
            tot_f = sum(per_leaf.values())
            rec = {**{c: tr[c] for c in id_cols_pre},
                   "target": _cents.from_units(tgt_u, u),
                   "floors": _cents.from_units(tot_f, u),
                   "n_floors": len(per_leaf), "status": "applied",
                   "floor_shortfall": 0.0}
            if tot_f > tgt_u or tgt_u < 0:
                if on_floor_exceeds_target == "error":
                    raise FloorError(
                        f"Floors ({_cents.from_units(tot_f, u):,.2f}) exceed "
                        f"the target ({_cents.from_units(tgt_u, u):,.2f}) "
                        f"for cascade {rec}. Use "
                        f"on_floor_exceeds_target='scale' or 'report'.",
                        rows=[rec])
                if on_floor_exceeds_target == "report":
                    rec["status"] = "floors_skipped_exceed_target"
                    rec["floor_shortfall"] = _cents.from_units(tot_f, u)
                    floor_report.append(rec)
                    continue
                ks = list(per_leaf)
                sc = _cents.allocate_units(
                    [per_leaf[k_] for k_ in ks], max(tgt_u, 0), keys=ks,
                    tie_break=tie_break)
                rec["status"] = "floors_scaled"
                rec["floor_shortfall"] = _cents.from_units(
                    tot_f - int(sc.sum()), u)
                per_leaf = dict(zip(ks, (int(x) for x in sc)))
                tot_f = int(sc.sum())
            floor_report.append(rec)
            key = tuple(tr[c] for c in id_cols_pre)
            floor_plan[key] = {"orig": _cents.from_units(tgt_u, u),
                               "floors": per_leaf}
            tdf.at[ix, target_col] = _cents.from_units(tgt_u - tot_f, u)
        lost = fdf[~fdf["_used"]]
        if len(lost):
            raise FloorError(
                f"{len(lost)} floor row(s) totalling "
                f"{float(lost[floor_col].sum()):,.2f} match no cascade "
                f"(no target row for their keys): "
                f"{lost.drop(columns=['_used']).head(5).to_dict('records')}",
                rows=lost.drop(columns=["_used"]).to_dict("records"))

    out = _cascade_many_core(
        hdf, tdf, group_keys, target_col, taxonomy,
        metrics=metrics, gate_metrics=gate_metrics,
        hedge_multiplier=hedge_multiplier, suggest_config=suggest_config,
        weights_mode=weights_mode, level_names=level_names,
        brand_new_col=brand_new_col, metadata_cols=metadata_cols,
        on_error=on_error, on_collision=on_collision, verbose=verbose,
        return_dropped=True, attach_metrics=attach_metrics,
        sign_policy=sign_policy, unit=unit, rounding=rounding,
        tie_break=tie_break, reference=reference,
        keep_unaffected=keep_unaffected, allocate_at=allocate_at,
        rollup_levels=rollup_levels, weight_fallback=weight_fallback,
        fallback_scope=fallback_scope, return_provenance=return_provenance,
        _shared_keys=shared, _excluded=excluded, **cascade_kwargs)
    q, w, dropped = out
    stamped = dict(q.attrs)
    keys = list(stamped.get("cascade_row_keys", []))
    nd = _cents.decimals(u)

    # ---- floors: add the reserves back ----------------------------------
    if floor_plan and len(q):
        if "floor_amount" not in q.columns:
            q["floor_amount"] = 0.0
        idc = [c for c in id_cols_pre if c in q.columns]
        leaf_id = "original_id" if "original_id" in q.columns else "node_id"
        for _pos in _cents.group_positions(q, idc):
            sub = q.iloc[_pos]
            idx = sub.index
            kv = tuple(sub.iloc[0][c] for c in idc)
            plan = floor_plan.get(tuple(kv))
            if plan is None:
                continue
            add: Dict[Any, int] = {}
            pos = dict(zip(sub["node_id"], sub.index))
            par = dict(zip(sub["node_id"], sub["parent"]))
            by_leaf = dict(zip(sub[leaf_id].astype(str), sub["node_id"]))
            for lf, fu in plan["floors"].items():
                n = by_leaf.get(lf)
                if n is None:
                    raise FloorError(
                        f"floor for leaf '{lf}' could not be placed in "
                        f"cascade {dict(zip(idc, kv))}.")
                q.at[pos[n], "floor_amount"] = _cents.from_units(fu, u)
                while n is not None and n in pos:
                    add[n] = add.get(n, 0) + fu
                    n = par.get(n)
                    if n is not None and isinstance(n, float) and n != n:
                        n = None
            for n, fu in add.items():
                for col in ("base_quota", "cascaded_quota"):
                    q.at[pos[n], col] = round(
                        float(q.at[pos[n], col]) + fu * u, nd)
            q.loc[idx, target_col] = plan["orig"]
            tg = plan["orig"]
            if tg:
                q.loc[idx, "share_of_pool"] = q.loc[idx, "base_quota"] / tg
        for kv, plan in floor_plan.items():
            if len(dropped):
                m = pd.Series(True, index=dropped.index)
                for c, v in zip(id_cols_pre, kv):
                    if c in dropped.columns:
                        m &= dropped[c] == v
                dropped.loc[m, target_col] = plan["orig"]

    # ---- identities: derive / check / constrain (BFR-11) ----------------
    for idn in identities:
        if not len(q):
            break
        mc = idn.measure_col
        cell = [k for k in keys if k != mc]
        gcols = cell + ["node_id"]
        vcols = [c for c in ("cascaded_quota", "base_quota") if c in q.columns]
        names = idn.components + [idn.gap_name]
        parts = q[q[mc].isin(names)]
        if not len(parts):
            continue

        def _usum(s_):
            return _cents.from_units(
                int(sum(_cents.to_units(v, u) for v in s_)), u)
        agg = parts.groupby(gcols, sort=False, dropna=False)[
            vcols + [target_col]].agg(_usum).reset_index()
        if idn.mode == "derive_total":
            first = parts.drop_duplicates(gcols).drop(
                columns=vcols + [target_col])
            tot = first.merge(agg, on=gcols, how="left")
            tot[mc] = idn.total
            if "hedge_buffer" in tot.columns:
                tot["hedge_buffer"] = (tot["cascaded_quota"]
                                       - tot["base_quota"]).round(nd)
            if "allocation_reason" in tot.columns:
                tot["allocation_reason"] = "identity"
            for c in ("share_of_pool", "share_of_parent", "weight_tier",
                      "weight_source", "weight_value", "floor_amount"):
                if c in tot.columns:
                    tot[c] = np.nan if c != "weight_source" else None
            q = pd.concat([q, tot[q.columns]], ignore_index=True)
            continue
        tot = q[q[mc] == idn.total]
        if not len(tot):
            continue
        cmp_ = tot[gcols + vcols].merge(agg[gcols + vcols], on=gcols,
                                        how="left", suffixes=("", "_sum"))
        vc = "base_quota" if "base_quota" in vcols else vcols[0]
        cmp_["gap"] = (cmp_[vc] - cmp_[vc + "_sum"].fillna(0.0)).round(nd)
        bad = cmp_[cmp_["gap"].abs() > idn.tolerance + 1e-9]
        for r in bad.to_dict("records"):
            identity_report.append({
                **{c: r[c] for c in cell}, "identity": idn.total,
                "node_id": r["node_id"], "kind": "node",
                "expected": r[vc], "actual": r[vc + "_sum"],
                "gap": r["gap"],
                "status": ("gap" if idn.mode == "check"
                           else "pushed_to_residual")})
        if idn.mode == "check":
            if len(bad):
                warnings.warn(
                    f"Identity '{idn.total}': {len(bad)} node(s) do not "
                    f"equal the sum of their components (see "
                    f"attrs['identity_report']).", IdentityBreakWarning,
                    stacklevel=2)
            continue
        res = idn.residual_to or idn.components[0]
        lut = {tuple(r[c] for c in gcols): r["gap"]
               for r in cmp_.to_dict("records") if r["gap"] != 0}
        if lut:
            rm = q[mc] == res
            for ix in q.index[rm]:
                gkey = tuple(q.at[ix, c] for c in gcols)
                gp = lut.get(gkey)
                if gp:
                    for col in vcols:
                        q.at[ix, col] = round(float(q.at[ix, col]) + gp, nd)

    q.attrs.update(stamped)
    q.attrs["identity_report"] = _cents.Records(identity_report)
    q.attrs["floor_report"] = _cents.Records(floor_report)
    q.attrs["blocked_targets"] = _cents.Records(
        blocked.to_dict("records"))
    q.attrs["excluded"] = {k: list(v) for k, v in (excluded or {}).items()}
    q.attrs["dropped_targets"] = dropped.to_dict("records")
    alloc_units = 0
    if len(q):
        roots = q[q["parent"].isna()]
        for idn in identities:
            if idn.mode == "derive_total":
                roots = roots[roots[idn.measure_col] != idn.total]
        alloc_units = int(sum(_cents.to_units(v, u)
                              for v in roots[target_col]))
    blk_units = int(sum(_cents.to_units(v, u) for v in blocked[target_col])) \
        if len(blocked) else 0
    drp_units = int(sum(_cents.to_units(v, u) for v in dropped[target_col])) \
        if len(dropped) else 0
    q.attrs["routing_summary"] = {
        "input": _cents.from_units(input_units, u),
        "allocated": _cents.from_units(alloc_units, u),
        "blocked": _cents.from_units(blk_units, u),
        "dropped": _cents.from_units(drp_units, u),
        "balanced": input_units == alloc_units + blk_units + drp_units}
    if return_dropped:
        return q, w, dropped
    return q, w



def _hedge_map(hedge_multiplier, graph) -> Dict[str, float]:
    if isinstance(hedge_multiplier, HedgeByDepth):
        return {k: float(v) for k, v in
                hedge_multiplier.resolve(graph).items()}
    if isinstance(hedge_multiplier, dict):
        return {k: float(v) for k, v in hedge_multiplier.items()}
    h = float(hedge_multiplier)
    return {n: h for n in graph.nodes if graph.out_degree(n) > 0}


def _finalize_layers(qdf, cascader, quotas, root, target, hedge_multiplier,
                     unit, rounding, tie_break, overrides, reference,
                     leaf_flat) -> None:
    """Replace the independently rounded layers of one cascade frame
    with exact-unit values (BFR-02) and attach the un-rounded shares
    (BFR-23). Mutates ``qdf`` in place."""
    g = cascader.graph
    base_raw = {n: float(cascader.base_quotas.get(n, 0.0)) for n in quotas}
    hedged_raw = {n: float(v) for n, v in quotas.items()}
    par = {}
    for n in quotas:
        ps = list(g.predecessors(n))
        par[n] = ps[0] if ps and ps[0] in quotas else None
    tgt = float(target)
    qdf["share_of_pool"] = [
        (base_raw[n] / tgt) if tgt != 0 else float("nan")
        for n in qdf["node_id"]]
    qdf["share_of_parent"] = [
        1.0 if par[n] is None else (
            base_raw[n] / base_raw[par[n]] if base_raw[par[n]] != 0
            else float("nan")) for n in qdf["node_id"]]
    qdf["_raw_base"] = [base_raw[n] for n in qdf["node_id"]]
    if rounding == "none":
        qdf["cascaded_quota"] = [hedged_raw[n] for n in qdf["node_id"]]
        qdf["base_quota"] = [base_raw[n] for n in qdf["node_id"]]
        qdf["hedge_buffer"] = qdf["cascaded_quota"] - qdf["base_quota"]
        return
    if unit is None or rounding == "independent":
        return
    order = [n for n in nx.topological_sort(g) if n in quotas]
    fixed = {k for k in overrides if k in quotas}
    ref_b = ref_c = None
    if reference:
        ref_b = {n: reference[n][0] for n in quotas if n in reference}
        ref_c = {n: reference[n][1] for n in quotas if n in reference}
    root_u = {root: _cents.to_units(tgt, unit)}
    if leaf_flat:
        leaves = [n for n in order if g.out_degree(n) == 0]
        raw = np.array([base_raw[n] for n in leaves]) / unit
        ref = ([None if ref_b is None or n not in ref_b
                else _cents.to_units(ref_b[n], unit) for n in leaves]
               if ref_b else None)
        al = _cents.allocate_units(
            raw, root_u[root], keys=leaves, tie_break=tie_break,
            reference=ref, fixed=[n in fixed for n in leaves])
        b_units = dict(zip(leaves, (int(a) for a in al)))
        for n in reversed(order):
            if g.out_degree(n) > 0:
                b_units[n] = sum(b_units.get(c, 0)
                                 for c in g.successors(n) if c in quotas)
    else:
        b_units = _cents.round_tree(order, par, base_raw, unit=unit,
                                    tie_break=tie_break, fixed=fixed,
                                    reference=ref_b, root_units=root_u)
    same = all(abs(hedged_raw[n] - base_raw[n]) < 1e-12 for n in quotas)
    if same:
        c_units = b_units
    else:
        hm = _hedge_map(hedge_multiplier, g)
        c_units = _cents.round_tree(order, par, hedged_raw, unit=unit,
                                    tie_break=tie_break, hedge_at=hm,
                                    fixed=fixed, reference=ref_c,
                                    root_units=root_u)
    qdf["base_quota"] = [_cents.from_units(b_units[n], unit)
                         for n in qdf["node_id"]]
    qdf["cascaded_quota"] = [_cents.from_units(c_units[n], unit)
                             for n in qdf["node_id"]]
    nd = _cents.decimals(unit)
    qdf["hedge_buffer"] = (qdf["cascaded_quota"]
                           - qdf["base_quota"]).round(nd)


def _leaf_allocate(cascader, root, target, metrics, gates, hedge_multiplier,
                   call_kwargs) -> Dict[str, float]:
    """allocate_at="leaf" (BFR-21): one flat split across every leaf of
    the pool, ancestors derived as exact sums. No level-by-level
    renormalisation, so nothing can drift between depths."""
    hm = hedge_multiplier
    if not (isinstance(hm, (int, float)) and float(hm) == 1.0):
        raise ValueError(
            "allocate_at='leaf' allocates the base layer once; pass "
            "hedge_multiplier=1.0 and add overassignment afterwards with "
            "apply_uplift().")
    g = cascader.graph
    order = [n for n in nx.topological_sort(g)
             if n == root or nx.has_path(g, root, n)]
    leaves = [n for n in order if g.out_degree(n) == 0]
    ov = {k: float(v) for k, v in
          (call_kwargs.get("new_ic_overrides") or {}).items() if k in leaves}
    cascader.gated_nodes = cascader._compute_gated_set(gates or [])
    live = [n for n in leaves if n not in cascader.gated_nodes
            and n not in ov]
    sign = -1.0 if target < 0 else 1.0
    if target < 0 and call_kwargs.get("sign_policy") != "signed":
        raise NegativeTargetError(
            f"negative target {target:,.2f} needs sign_policy='signed'.",
            rows=[{"root": root, "target": target}], total=target)
    reasons: Dict[str, str] = {k: "override" for k in ov}
    prov: Dict[str, Dict[str, Any]] = {}
    events: List[Dict[str, Any]] = []
    shares: Dict[str, float] = {}
    if not live and leaves and not ov:
        live = list(leaves)                 # everything gated: relax
        cascader.gate_relaxed_nodes = set(leaves)
    else:
        cascader.gate_relaxed_nodes = set()
    if live:
        if metrics:
            shares = cascader._compute_composite_shares(live, metrics)
            src, tier = "primary", 0
        else:
            caps = {c: cascader._calculate_node_historical_capacity(c)
                    for c in live}
            tot = sum(caps.values())
            shares = ({c: v / tot for c, v in caps.items()}
                      if tot > 0 else {})
            src, tier = "primary", 0
        if not shares:
            policy = call_kwargs.get("on_zero_metric", "equal")
            ladder = call_kwargs.get("metric_fallback") or []
            if policy == "error":
                raise ValueError(
                    f"No metric signal among the leaves of '{root}'.")
            for t_i, ent in enumerate(ladder, start=1):
                if isinstance(ent, str) and ent == "equal":
                    break
                slate = ([ent] if isinstance(ent, MetricSpec) else
                         list(ent) if isinstance(ent, (list, tuple)) else
                         [MetricSpec(ent, direction="proportional",
                                     weight=1.0, columns=[ent])])
                got = cascader._compute_composite_shares(live, slate)
                if got:
                    shares, tier = got, t_i
                    src = "+".join(m.name for m in slate)
                    break
            if not shares:
                shares = {c: 1.0 / len(live) for c in live}
                src, tier = "equal", max(len(ladder), 1)
            events.append({"parent": root, "fallback_used": src,
                           "tier": tier})
            for c in live:
                reasons[c] = ("equal_fallback" if src == "equal"
                              else "metric_fallback")
        for c in live:
            prov[c] = {"weight_tier": tier, "weight_source": src,
                       "weight_value": shares[c]}
    pool = abs(target) - sum(abs(v) for v in ov.values())
    quotas: Dict[str, float] = {}
    for n in leaves:
        if n in ov:
            quotas[n] = ov[n]
        elif n in shares:
            quotas[n] = sign * pool * shares[n]
        else:
            quotas[n] = 0.0
    for n in reversed(order):
        if g.out_degree(n) > 0:
            quotas[n] = sum(quotas.get(c, 0.0) for c in g.successors(n))
    quotas = {n: quotas[n] for n in order}
    quotas[root] = float(target)
    cascader.base_quotas = dict(quotas)
    cascader.unallocated = 0.0
    cascader.unallocated_nodes = {}
    cascader.overpinned = 0.0
    cascader.overpinned_nodes = {}
    cascader.zero_metric_events = events
    cascader.carveout_nodes = set()
    cascader.allocation_reasons = reasons
    cascader.share_provenance = prov
    cascader.weights_report = (MetricSpec.normalized_weights(metrics)
                               if metrics else None)
    cascader.last_target = float(target)
    cascader.last_quotas = dict(quotas)
    return quotas


def cascade_levels(
    hierarchy_df: pd.DataFrame,
    root_targets: pd.DataFrame,
    taxonomy: List[str],
    target_col: str,
    level_kwargs: Optional[List[Dict[str, Any]]] = None,
    on_error: str = "skip",
    return_dropped: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Multi-level cascade driver (issue #30): cascade ONE LEVEL AT A TIME,
    threading level N's output into level N+1's targets, with different
    kwargs per transition — different metric blends, gates, hedges,
    pins, even suggest_config, at every level.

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

    Diagnostics parity (issue #56, v0.34.0): the output's .attrs carry
    the per-transition weights_long, combo_report (#20) and id_map
    (#18) as records, each tagged with `transition` and `level` —
    ``pd.DataFrame(result.attrs['weights_long'])`` is the authoritative
    all-transitions weights table (per-row #51 provenance included).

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
    """
    if len(taxonomy) < 2:
        raise ValueError("taxonomy must have at least 2 levels.")
    missing = [c for c in taxonomy if c not in hierarchy_df.columns]
    if missing:
        raise ValueError(f"taxonomy columns {missing} not in hierarchy_df.")
    if taxonomy[0] not in root_targets.columns:
        raise ValueError(f"root_targets must contain the root column "
                         f"'{taxonomy[0]}'.")
    if target_col not in root_targets.columns:
        raise ValueError(f"target_col '{target_col}' not in root_targets.")
    n_transitions = len(taxonomy) - 1
    if level_kwargs is None:
        level_kwargs = [{} for _ in range(n_transitions)]
    if len(level_kwargs) != n_transitions:
        raise ValueError(
            f"level_kwargs must have one dict per transition "
            f"({n_transitions} for this taxonomy), got {len(level_kwargs)}."
        )

    # Child ids must belong to exactly one parent (qualified naming)
    for parent_col, child_col in zip(taxonomy, taxonomy[1:]):
        pairs = hierarchy_df[[parent_col, child_col]].dropna()
        amb = (pairs.groupby(child_col)[parent_col].nunique())
        amb = amb[amb > 1]
        if len(amb):
            raise ValueError(
                f"'{child_col}' values appear under multiple "
                f"'{parent_col}' parents (e.g. {list(amb.index[:3])}) — "
                f"level chaining needs globally unique child ids. Qualify "
                f"the names or use the full-tree cascade_many."
            )

    key_cols = [c for c in root_targets.columns
                if c != taxonomy[0] and c != target_col]
    metric_cols = [c for c in hierarchy_df.columns if c not in taxonomy]

    pieces: List[pd.DataFrame] = []
    dropped_pieces: List[pd.DataFrame] = []
    weights_records: List[Dict[str, Any]] = []      # issue #56
    combo_records_all: List[Dict[str, Any]] = []    # issue #56
    id_map_records_all: List[Dict[str, Any]] = []   # issue #56
    targets = root_targets.copy()

    for i, (parent_col, child_col) in enumerate(zip(taxonomy, taxonomy[1:])):
        # Two-level slice with metrics aggregated per (parent, child) —
        # SUM matches the cascader's leaf-rollup semantics.
        pair_df = hierarchy_df[[parent_col, child_col] + metric_cols]
        n_missing = int(pair_df[[parent_col, child_col]].isna().any(axis=1).sum())
        if n_missing:
            warnings.warn(
                f"cascade_levels: {n_missing} row(s) with a missing "
                f"'{parent_col}'/'{child_col}' value are excluded from "
                f"transition {i} — jagged hierarchies need the full-tree "
                f"cascade_many.",
                UserWarning, stacklevel=2,
            )
            pair_df = pair_df.dropna(subset=[parent_col, child_col])
        agg = (pair_df.groupby([parent_col, child_col], sort=False)
               .sum(numeric_only=True).reset_index())

        # issue #66: the brand-new-IC carve-out is an IC concept. In a
        # level transition the "leaves" are TEAMS/DIRECTORS — a team
        # with zero metric for a slice is not a new hire, and the
        # carve-out was silently granting it a full equal share. Non-
        # final transitions default the rule OFF (level_kwargs can
        # still opt back in per transition).
        _kw_i = dict(level_kwargs[i])
        if i < n_transitions - 1 and "new_ic_rule" not in _kw_i:
            _kw_i["new_ic_rule"] = "none"
        step = cascade_many(
            agg, targets,
            group_keys=[parent_col],
            target_col=target_col,
            taxonomy=[parent_col, child_col],
            on_error=on_error,
            return_dropped=True,
            **_kw_i,
        )
        quotas_i, weights_i, dropped_i = step
        # Diagnostics parity (issue #56): every artifact cascade_many
        # produces per transition is KEPT and tagged, not discarded —
        # weights_long (incl. v0.33.0 per-row provenance), combo_report
        # (#20) and id_map (#18).
        _tag = {"transition": i, "level": parent_col}
        if len(weights_i):
            weights_records.extend(
                {**r, **_tag} for r in weights_i.to_dict("records"))
        combo_records_all.extend(
            {**r, **_tag}
            for r in quotas_i.attrs.get("combo_report", []))
        id_map_records_all.extend(
            {**r, **_tag} for r in quotas_i.attrs.get("id_map", []))
        if len(dropped_i):
            dropped_pieces.append(dropped_i.assign(level=parent_col))

        if quotas_i.empty:
            break

        if i == 0:
            roots = quotas_i[quotas_i["depth"] == 0].copy()
            roots["level"] = taxonomy[0]
            roots["depth"] = 0
            roots["is_leaf"] = False
            pieces.append(roots)

        children = quotas_i[quotas_i["depth"] == 1].copy()
        children["level"] = child_col
        children["depth"] = i + 1
        children["is_leaf"] = (child_col == taxonomy[-1])
        pieces.append(children)

        # Thread the BASE layer forward as the next level's targets
        if i < n_transitions - 1:
            # Thread the ROOT taxonomy key too (issue #51): with per-row
            # callable identity, deeper transitions then see
            # {parent_col, root key, sub-target columns} — the full
            # cascade identity.
            carry = [c for c in ([taxonomy[0]] + key_cols)
                     if c in children.columns and c != child_col]
            targets = (children[["node_id"] + carry + ["base_quota"]]
                       .rename(columns={"node_id": child_col,
                                        "base_quota": target_col})
                       .reset_index(drop=True))

    if pieces:
        result = pd.concat(pieces, ignore_index=True)
        lead = ["level", "depth", "node_id", "parent", "is_leaf"]
        lead = [c for c in lead if c in result.columns]
        rest = [c for c in result.columns if c not in lead]
        result = result[lead + rest]
    else:
        result = pd.DataFrame()

    dropped = (pd.concat(dropped_pieces, ignore_index=True)
               if dropped_pieces else pd.DataFrame())
    result.attrs["dropped_targets"] = (dropped.to_dict("records")
                                       if len(dropped) else [])
    # Diagnostics parity with cascade_many (issue #56) — records,
    # tagged with `transition` (index) and `level` (parent column);
    # reconstruct with pd.DataFrame(result.attrs['weights_long']) etc.
    result.attrs["weights_long"] = weights_records
    result.attrs["combo_report"] = combo_records_all
    result.attrs["id_map"] = id_map_records_all
    # Tag EVERY row with the root-target key columns (issues #17/#49):
    # deeper transitions only knew their immediate parent, so columns
    # like the region key were NaN below the first transition. Inherit
    # them down the parent chain (child-uniqueness is already
    # validated, so node_id -> value is unambiguous), which makes the
    # cascade-identity stamp below valid at every depth.
    root_keys = [c for c in root_targets.columns
                 if c != target_col and c in result.columns]
    if len(result):
        for c in root_keys:
            for _ in range(max(1, result["depth"].nunique())):
                missing = result[c].isna()
                if not missing.any():
                    break
                val_of = (result.loc[~result[c].isna()]
                          .set_index("node_id")[c].to_dict())
                result.loc[missing, c] = result.loc[missing,
                                                    "parent"].map(val_of)
    # Cascade-identity stamp (issues #40/#17): one cascade per original
    # root-target row; per-node parent columns (e.g. the intermediate
    # level columns) must never enter the key.
    result.attrs["cascade_row_keys"] = root_keys
    if return_dropped:
        return result, dropped
    return result


def route_targets(
    targets: pd.DataFrame,
    quotas_long: pd.DataFrame,
    recipients: List[str],
    target_col: str,
    recipient_keys: Optional[Dict[str, Any]] = None,
    split: str = "base_quota",
    rollup: bool = True,
    merge: bool = False,
    row_keys: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Route target rows onto named recipient nodes in a DIFFERENT part of
    the tree (issues #25 / #32) — e.g. carry Government+EMEA targets on
    six named Enterprise_EMEA reps, split by capacity, added on top of
    their normal quota, tagged with the original segment.

    Composes with cascade_many: run the batch, take the dropped-targets
    frame (issue #26), route it::

        quotas, weights, dropped = cascade_many(..., return_dropped=True)
        gov = dropped[dropped.reason.str.contains('no rows')]
        routed = route_targets(
            gov, quotas,
            recipients=['NORTH_T2', 'NORTH_T4', 'SOUTH_T3'],
            target_col='nn_acv_target',
            recipient_keys={'regional': 'Enterprise_EMEA'},
        )
        full = pd.concat([quotas, routed], ignore_index=True)

    Mechanics (all on the BASE layer, per issue #21's contract):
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

        True (issue #61) — return the FULL quotas frame with the routed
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
    """
    if target_col not in targets.columns:
        raise ValueError(f"target_col '{target_col}' not found in targets "
                         f"columns: {list(targets.columns)}")
    if not recipients:
        raise ValueError("recipients must be a non-empty list of leaf "
                         "node_ids.")
    if merge and not rollup:
        raise ValueError(
            "route_targets: merge=True requires rollup=True — folding "
            "leaf rows alone would break the parent/child identities "
            "the fold exists to protect.")
    required = {"node_id", "parent", "depth", "base_quota",
                "cascaded_quota"}
    missing = required - set(quotas_long.columns)
    if missing:
        raise ValueError(f"quotas_long is missing required columns "
                         f"{sorted(missing)} — pass the frame produced by "
                         f"cascade_many.")

    slice_df = quotas_long
    if recipient_keys:
        for col, val in recipient_keys.items():
            if col not in slice_df.columns:
                raise ValueError(f"recipient_keys column '{col}' not in "
                                 f"quotas_long.")
            slice_df = slice_df[slice_df[col] == val]

    node_rows = slice_df.set_index("node_id", drop=False)
    dup = node_rows.index[node_rows.index.duplicated()].unique().tolist()
    if any(r in dup for r in recipients) or (
            rollup and len(dup) > 0 and not node_rows.empty):
        raise ValueError(
            f"Nodes appear in multiple rows after filtering "
            f"(e.g. {dup[:5]}) — weights/ratios would be ambiguous. "
            f"Narrow recipient_keys to exactly one cascade (include the "
            f"group keys AND any sub-target column like fiscal_quarter)."
        )
    unknown = [r for r in recipients if r not in node_rows.index]
    if unknown:
        raise ValueError(f"recipients not found in quotas_long (after "
                         f"recipient_keys filter): {unknown}")

    # ---- Split weights from the recipients' existing rows --------------
    if split == "equal":
        weights = {r: 1.0 / len(recipients) for r in recipients}
    else:
        if split not in node_rows.columns:
            raise ValueError(f"split column '{split}' not in quotas_long.")
        vals = {}
        for r in recipients:
            v = node_rows.at[r, split]
            vals[r] = 0.0 if pd.isna(v) else float(v)
        total = sum(vals.values())
        if total <= 0:
            warnings.warn(
                f"route_targets: split column '{split}' sums to 0 across "
                f"the recipients — falling back to an equal split.",
                UserWarning, stacklevel=2,
            )
            weights = {r: 1.0 / len(recipients) for r in recipients}
        else:
            weights = {r: v / total for r, v in vals.items()}

    def _ratio(node_id: str) -> float:
        base = node_rows.at[node_id, "base_quota"]
        if pd.isna(base) or float(base) == 0.0:
            return 1.0
        return float(node_rows.at[node_id, "cascaded_quota"]) / float(base)

    def _ancestors(node_id: str) -> List[str]:
        chain, seen = [], set()
        current = node_rows.at[node_id, "parent"]
        while (current is not None and pd.notna(current)
               and current in node_rows.index and current not in seen):
            chain.append(current)
            seen.add(current)
            current = node_rows.at[current, "parent"]
        return chain

    structural = [c for c in ("depth", "level", "parent", "is_leaf")
                  if c in node_rows.columns]

    routed_rows = []
    for _, trow in targets.iterrows():
        amount = float(trow[target_col])
        base_add: Dict[str, float] = {}
        for r in recipients:
            base_add[r] = amount * weights[r]
        if rollup:
            for r in recipients:
                for anc in _ancestors(r):
                    base_add[anc] = base_add.get(anc, 0.0) + amount * weights[r]

        for node_id, badd in base_add.items():
            row = {c: trow[c] for c in targets.columns}
            row["node_id"] = node_id
            for c in structural:
                row[c] = node_rows.at[node_id, c]
            row["base_quota"] = round(badd, 2)
            row["cascaded_quota"] = round(badd * _ratio(node_id), 2)
            row["routed"] = True
            routed_rows.append(row)

    routed = pd.DataFrame(routed_rows)
    if not routed.empty and "depth" in routed.columns:
        routed = routed.sort_values(["depth", "node_id"],
                                    kind="stable").reset_index(drop=True)
    if not merge:
        return routed

    # ---- merge=True (issue #61): fold routed dollars into the tree ----
    out = quotas_long.copy()
    out.attrs = dict(quotas_long.attrs)
    if routed.empty:
        out.attrs["route_report"] = []
        return out

    # 1. Identity adoption: overwrite the recipient_keys columns with
    #    the recipient-side values so the rows become matchable; keep
    #    the orphan identity in routed_from.
    adopted = routed.copy()
    frm = []
    for i in adopted.index:
        diffs = []
        for col, val in (recipient_keys or {}).items():
            if col not in adopted.columns:
                adopted[col] = val
                continue
            old = adopted.at[i, col]
            if not (old == val or (pd.isna(old) and pd.isna(val))):
                diffs.append(f"{col}={old}")
            adopted.at[i, col] = val
        frm.append("; ".join(diffs) if diffs else None)
    adopted["routed_from"] = frm

    # 2. Resolve the fold keys on the tree frame (same machinery as
    #    rollup_metrics / reconcile: row_keys -> stamp -> inference).
    keys, _, row_ix, _ = _cascade_key_context(
        quotas_long, row_keys, exclude_cols=["routed"],
        caller="route_targets")
    lacking = [c for c in keys if c not in adopted.columns]
    if lacking:
        warnings.warn(
            f"route_targets(merge=True): targets lack cascade key "
            f"column(s) {lacking} — routed rows can only match tree "
            f"rows whose values there are NaN. Cover them via "
            f"recipient_keys or pass row_keys=.",
            UserWarning, stacklevel=2)

    for col, default in (("routed", False), ("routed_base_quota", 0.0),
                         ("routed_from", None)):
        if col not in out.columns:
            out[col] = default
    out["routed"] = out["routed"].fillna(False).astype(bool)
    out["routed_base_quota"] = pd.to_numeric(
        out["routed_base_quota"], errors="coerce").fillna(0.0)

    # 3. Fold matched rows; collect the rest for appending.
    records, appended, touched = [], [], set()
    for i in adopted.index:
        node = adopted.at[i, "node_id"]
        k = tuple(None if (c in lacking or pd.isna(adopted.at[i, c]))
                  else adopted.at[i, c] for c in keys)
        badd = float(adopted.at[i, "base_quota"])
        cadd = float(adopted.at[i, "cascaded_quota"])
        idx = row_ix.get((k, node))
        rec = {"node_id": node, "base_added": round(badd, 2),
               "cascaded_added": round(cadd, 2),
               "matched": idx is not None,
               "routed_from": adopted.at[i, "routed_from"]}
        rec.update({c: v for c, v in zip(keys, k)})
        records.append(rec)
        if idx is None:
            appended.append(i)
            continue
        out.at[idx, "base_quota"] = round(
            float(out.at[idx, "base_quota"]) + badd, 2)
        out.at[idx, "cascaded_quota"] = round(
            float(out.at[idx, "cascaded_quota"]) + cadd, 2)
        out.at[idx, "routed"] = True
        out.at[idx, "routed_base_quota"] = round(
            float(out.at[idx, "routed_base_quota"]) + badd, 2)
        tag = adopted.at[i, "routed_from"]
        if tag:
            prev = out.at[idx, "routed_from"]
            if prev is None or (not isinstance(prev, str) and pd.isna(prev)):
                out.at[idx, "routed_from"] = tag
            elif tag not in str(prev):
                out.at[idx, "routed_from"] = f"{prev}; {tag}"
        touched.add(idx)

    if appended:
        extra = adopted.loc[appended].copy()
        extra["routed"] = True
        extra["routed_base_quota"] = extra["base_quota"]
        sample = sorted({str(adopted.at[i, "node_id"])
                         for i in appended})[:5]
        warnings.warn(
            f"route_targets(merge=True): {len(appended)} routed row(s) "
            f"had no matching (node_id, cascade-key) row in quotas_long "
            f"(e.g. {sample}) and were APPENDED instead of folded — "
            f"check recipient_keys / row_keys cover the tree's cascade "
            f"identity.", UserWarning, stacklevel=2)
        attrs_keep = out.attrs
        out = pd.concat([out, extra], ignore_index=True)
        out.attrs = attrs_keep
        touched.update(out.index[len(out) - len(extra):])

    # 4. Recompute derived columns on touched rows / whole frame.
    for idx in touched:
        b = float(out.at[idx, "base_quota"])
        c = float(out.at[idx, "cascaded_quota"])
        if "hedge_buffer" in out.columns:
            out.at[idx, "hedge_buffer"] = round(c - b, 2)
        if "overassignment_pct" in out.columns:
            out.at[idx, "overassignment_pct"] = (round((c - b) / b, 4)
                                                 if b != 0 else 0.0)
    if "share_of_parent" in out.columns and touched:
        _, key_of2, row_ix2, _ = _cascade_key_context(
            out, keys, exclude_cols=["routed"], caller="route_targets")
        for idx in out.index:
            k = key_of2.at[idx]
            p_ = out.at[idx, "parent"]
            if pd.isna(p_) or (k, p_) not in row_ix2:
                out.at[idx, "share_of_parent"] = 1.0
                continue
            pb = float(out.at[row_ix2[(k, p_)], "base_quota"])
            nb = float(out.at[idx, "base_quota"])
            out.at[idx, "share_of_parent"] = (round(nb / pb, 6)
                                              if pb != 0
                                              else float("nan"))
    out.attrs["route_report"] = records
    return out


_ROLLUP_AGGS = ("sum", "mean", "max", "min")


def _cascade_key_context(df, row_keys, exclude_cols, caller):
    """Shared cascade-identity machinery for frame-level tools
    (rollup_metrics / reconcile): key resolution (explicit ->
    attrs['cascade_row_keys'] -> inference) + the #40 orphan guard.
    Returns (keys, key_of, row_ix, child_ix)."""
    from b2b_revenue_forecasting.pins import _STRUCTURAL_COLS

    if row_keys is not None:
        keys = list(row_keys)
    else:
        stamped = df.attrs.get("cascade_row_keys")
        if (isinstance(stamped, (list, tuple))
                and all(isinstance(c, str) and c in df.columns
                        for c in stamped)):
            keys = list(stamped)
        else:
            keys = [c for c in df.columns
                    if c not in _STRUCTURAL_COLS
                    and c not in (exclude_cols or [])
                    and not c.endswith("_subtree")]
    key_of = (pd.Series(
                  [tuple(None if pd.isna(v) else v for v in row)
                   for row in zip(*(df[c].tolist() for c in keys))],
                  index=df.index) if keys
              else pd.Series([()] * len(df), index=df.index))

    row_ix, child_ix = {}, {}
    for idx in df.index:
        k = key_of.at[idx]
        row_ix[(k, df.at[idx, "node_id"])] = idx
        child_ix.setdefault((k, df.at[idx, "parent"]), []).append(idx)

    all_node_ids = set(df["node_id"])
    orphans = [idx for idx in df.index
               if pd.notna(df.at[idx, "parent"])
               and df.at[idx, "parent"] in all_node_ids
               and (key_of.at[idx], df.at[idx, "parent"]) not in row_ix]
    if orphans:
        poison = set()
        for idx in orphans[:20]:
            parent_rows = df.index[df["node_id"] == df.at[idx, "parent"]]
            for col in keys:
                v = df.at[idx, col]
                if all(not (df.at[p, col] == v
                            or (pd.isna(df.at[p, col]) and pd.isna(v)))
                       for p in parent_rows):
                    poison.add(col)
        raise ValueError(
            f"{caller}: {len(orphans)} row(s) have a parent that exists "
            f"in the frame but NOT under the same cascade key — the "
            f"row_keys are wrong. Keys in use: {keys}. Per-node columns "
            f"poisoning the identity: {sorted(poison)}. Pass row_keys= "
            f"(group keys + sub-target columns only).")
    return keys, key_of, row_ix, child_ix


def rollup_metrics(
    quotas_long: pd.DataFrame,
    metrics: Union[str, List[str]],
    agg: str = "sum",
    row_keys: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Roll leaf-grain metric columns UP the tree on a cascade output
    (issues #17 / #49): one new ``<metric>_subtree`` column per metric,
    holding each node's subtree aggregate for that cascade.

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
      else inference — and, as in apply_pins (#40), a broken key set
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
    """
    from b2b_revenue_forecasting.pins import _STRUCTURAL_COLS

    if isinstance(metrics, str):
        metrics = [metrics]
    if not metrics:
        raise ValueError("rollup_metrics: pass at least one metric "
                         "column.")
    if agg not in _ROLLUP_AGGS:
        raise ValueError(f"agg must be one of {_ROLLUP_AGGS}, "
                         f"got '{agg}'.")
    required = {"node_id", "parent"}
    missing = required - set(quotas_long.columns)
    if missing:
        raise ValueError(f"quotas_long is missing required columns "
                         f"{sorted(missing)}.")
    absent = [m for m in metrics if m not in quotas_long.columns]
    if absent:
        raise ValueError(
            f"rollup_metrics: {absent} not in quotas_long. Carry metric "
            f"columns onto leaf rows with cascade_many(metadata_cols="
            f"[...]) (v0.8.0; despite the name it carries metric "
            f"values too — issue #16).")
    non_num = [m for m in metrics
               if not pd.api.types.is_numeric_dtype(quotas_long[m])]
    if non_num:
        raise ValueError(f"rollup_metrics: {non_num} are not numeric.")

    df = quotas_long.copy()
    keys, key_of, row_ix, child_ix = _cascade_key_context(
        df, row_keys, exclude_cols=list(metrics), caller="rollup_metrics")

    # Descendant-leaf row indices per row, memoized per key group
    memo: Dict[Any, List[Any]] = {}

    def _leaf_rows(idx) -> List[Any]:
        if idx in memo:
            return memo[idx]
        k = key_of.at[idx]
        kids = child_ix.get((k, df.at[idx, "node_id"]), [])
        out = ([idx] if not kids
               else [li for c in kids for li in _leaf_rows(c)])
        memo[idx] = out
        return out

    for m in metrics:
        col = f"{m}_subtree"
        df[col] = [getattr(df.loc[_leaf_rows(idx), m], agg)()
                   for idx in df.index]
    return df


def reconcile(
    quotas_long: pd.DataFrame,
    hedge: Any = None,
    tolerance: float = 0.05,
    ratio_tolerance: float = 1e-4,
    row_keys: Optional[List[str]] = None,
    targets: Optional[pd.DataFrame] = None,
    target_col: Optional[str] = None,
    target_total: Optional[float] = None,
    on_fail: str = "warn",
) -> pd.DataFrame:
    """
    (v0.47.0: rows with a NEGATIVE base are checked like any other; pass
    ``tolerance=0.0`` for an exact gate, or use ``bfr.verify`` — the
    zero-tolerance, integer-unit gate covering grain totals, marginals,
    pins, locks, floors, identities and person targets in one call.)

    One-call validator for cascade outputs (issue #46): per-parent
    BASE-layer conservation and, when `hedge` is given, per-node hedge
    identities — the checks everyone hand-writes after a run
    (d0==d1 sums, d2==base x 1.05, d3==base x 1.155, ...).

        frame = reconcile(quotas_long,
                          hedge=HedgeByDepth(from_leaves={1: 1.10,
                                                          2: 1.05}))
        assert frame.ok.all()

    NOTE on tolerances (issue #60): `tolerance` is ABSOLUTE DOLLARS —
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
      depth_conservation (v0.39.0, issue #60) — per cascade, the depth
        AGGREGATE view auditors hand-write ("d0 == d1 == d2"): the sum
        of base_quota at depth d vs the sum at depth d-1 over nodes
        that HAVE children (so jagged trees — leaves at shallow depths
        — never false-alarm). Implied by per-parent conservation, but
        first-class so the audit reads like the ledger. Emitted when
        the frame has a depth column; node_id is None on these rows.
      target_total (v0.39.0, issue #60) — "the total plan must never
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
    concentrate preserve each row's original hedge ratio (the #21
    contract) and conserve parents, so a clean edit stays clean here.

    `on_fail` (v0.39.0): 'warn' (default) — ONE summary warning when
    any ok=False, silent otherwise; 'raise' — ValueError naming the
    offending (check, node, combo) rows, for pipelines that must fail
    loudly without a hand-written assert.

    Returns a tidy DataFrame: cascade key columns, node_id, parent,
    depth, check, expected, actual, delta, ok.
    """
    from b2b_revenue_forecasting.quota_cascader import HedgeByDepth

    required = {"node_id", "parent", "base_quota"}
    missing = required - set(quotas_long.columns)
    if missing:
        raise ValueError(f"quotas_long is missing required columns "
                         f"{sorted(missing)}.")
    if hedge is not None and "cascaded_quota" not in quotas_long.columns:
        raise ValueError("hedge checks need a cascaded_quota column.")
    if hedge is not None and not isinstance(hedge, (int, float, dict,
                                                    HedgeByDepth)):
        raise ValueError("hedge must be a float, a {depth: cum_ratio} "
                         "dict, or a HedgeByDepth spec.")
    if on_fail not in ("warn", "raise"):
        raise ValueError("on_fail must be 'warn' or 'raise'.")
    if targets is not None and target_total is not None:
        raise ValueError("pass targets= OR target_total=, not both.")
    if targets is not None:
        if target_col is None or target_col not in targets.columns:
            raise ValueError(
                f"targets= needs target_col= naming a column of the "
                f"targets frame (got {target_col!r}; columns: "
                f"{list(targets.columns)}).")

    df = quotas_long
    keys, key_of, row_ix, child_ix = _cascade_key_context(
        df, row_keys, exclude_cols=[], caller="reconcile")

    groups: Dict[Any, List[Any]] = {}
    for idx in df.index:
        groups.setdefault(key_of.at[idx], []).append(idx)

    rows: List[Dict[str, Any]] = []
    for k, idxs in groups.items():
        kd = dict(zip(keys, k)) if keys else {}

        # ---- conservation: parent base == sum(children base) --------
        for idx in idxs:
            node = df.at[idx, "node_id"]
            kids = child_ix.get((k, node), [])
            if not kids:
                continue
            expected = float(df.at[idx, "base_quota"])
            actual = float(sum(df.at[c, "base_quota"] for c in kids))
            rows.append({**kd, "node_id": node,
                         "parent": df.at[idx, "parent"],
                         "depth": df.at[idx, "depth"]
                         if "depth" in df.columns else None,
                         "check": "conservation",
                         "expected": round(expected, 2),
                         "actual": round(actual, 2),
                         "delta": round(actual - expected, 2),
                         "ok": abs(actual - expected) <= tolerance})

        # ---- depth_conservation: the aggregate ledger view (#60) ----
        if "depth" in df.columns:
            by_depth: Dict[int, float] = {}
            by_depth_parents: Dict[int, float] = {}
            for idx in idxs:
                d_ = int(df.at[idx, "depth"])
                b_ = float(df.at[idx, "base_quota"])
                by_depth[d_] = by_depth.get(d_, 0.0) + b_
                if child_ix.get((k, df.at[idx, "node_id"])):
                    by_depth_parents[d_] = (by_depth_parents.get(d_, 0.0)
                                            + b_)
            for d_ in sorted(by_depth):
                if d_ - 1 not in by_depth:
                    continue
                expected = by_depth_parents.get(d_ - 1, 0.0)
                actual = by_depth[d_]
                rows.append({**kd, "node_id": None, "parent": None,
                             "depth": d_, "check": "depth_conservation",
                             "expected": round(expected, 2),
                             "actual": round(actual, 2),
                             "delta": round(actual - expected, 2),
                             "ok": abs(actual - expected) <= tolerance})

        # ---- hedge identities ----------------------------------------
        if hedge is None:
            continue
        if isinstance(hedge, HedgeByDepth):
            import networkx as nx
            g = nx.DiGraph()
            for idx in idxs:
                g.add_node(df.at[idx, "node_id"])
            for idx in idxs:
                p_ = df.at[idx, "parent"]
                if pd.notna(p_) and (k, p_) in row_ix:
                    g.add_edge(p_, df.at[idx, "node_id"])
            mult = hedge.resolve(g)
            cum: Dict[str, float] = {}

            def _cum(node):
                if node in cum:
                    return cum[node]
                preds = [df.at[row_ix[(k, node)], "parent"]]
                p_ = preds[0]
                if pd.isna(p_) or (k, p_) not in row_ix:
                    cum[node] = 1.0
                else:
                    cum[node] = _cum(p_) * float(mult.get(p_, 1.0))
                return cum[node]

        for idx in idxs:
            node = df.at[idx, "node_id"]
            base = float(df.at[idx, "base_quota"])
            if base == 0:
                continue                      # gated/zero: no ratio
            # v0.47.0 (BFR-14): NEGATIVE rows are checked too — a signed
            # plan's hedge identity is as binding as a positive one.
            depth = (int(df.at[idx, "depth"])
                     if "depth" in df.columns else None)
            if isinstance(hedge, HedgeByDepth):
                expected = _cum(node)
            elif isinstance(hedge, dict):
                expected = float(hedge.get(depth, 1.0))
            else:
                expected = float(hedge) ** (depth or 0)
            actual = float(df.at[idx, "cascaded_quota"]) / base
            ok = (abs(actual / expected - 1.0) <= ratio_tolerance
                  if expected != 0 else actual == 0)
            rows.append({**kd, "node_id": node,
                         "parent": df.at[idx, "parent"],
                         "depth": depth, "check": "hedge_ratio",
                         "expected": round(expected, 6),
                         "actual": round(actual, 6),
                         "delta": round(actual - expected, 6),
                         "ok": ok})

    # ---- target_total: depth-0 vs the input plan (#60) ----------------
    def _root_sum(idxs_) -> float:
        tot = 0.0
        for idx in idxs_:
            p_ = df.at[idx, "parent"]
            if pd.isna(p_) or (key_of.at[idx], p_) not in row_ix:
                tot += float(df.at[idx, "base_quota"])
        return tot

    if targets is not None:
        tkeys = [c for c in keys if c in targets.columns]
        # per-combo rows: every TARGET combo appears (missing quota
        # rows -> actual=0, the dropped-target drift made visible)
        tsums: Dict[Any, float] = {}
        for _, trow in targets.iterrows():
            tk = tuple(None if (c not in targets.columns
                                or pd.isna(trow[c])) else trow[c]
                       for c in keys)
            tsums[tk] = tsums.get(tk, 0.0) + float(trow[target_col])
        seen_keys = set(groups)
        for tk, amt in tsums.items():
            # match on the key columns the targets frame actually has
            match = [k for k in seen_keys
                     if all(k[i] == tk[i] or (k[i] is None
                                              and tk[i] is None)
                            for i, c in enumerate(keys) if c in tkeys)]
            actual = sum(_root_sum(groups[k]) for k in match)
            kd = dict(zip(keys, tk)) if keys else {}
            rows.append({**kd, "node_id": None, "parent": None,
                         "depth": 0, "check": "target_total",
                         "expected": round(amt, 2),
                         "actual": round(actual, 2),
                         "delta": round(actual - amt, 2),
                         "ok": abs(actual - amt) <= tolerance})
        target_total = float(
            pd.to_numeric(targets[target_col], errors="coerce")
            .fillna(0.0).sum())
    if target_total is not None:
        expected = float(target_total)
        actual = _root_sum(df.index)
        kd = {c: None for c in keys}
        rows.append({**kd, "node_id": None, "parent": None,
                     "depth": 0, "check": "target_total",
                     "expected": round(expected, 2),
                     "actual": round(actual, 2),
                     "delta": round(actual - expected, 2),
                     "ok": abs(actual - expected) <= tolerance})

    frame = pd.DataFrame(rows)
    n_bad = int((~frame["ok"]).sum()) if len(frame) else 0
    if n_bad:
        bad = frame[~frame["ok"]]
        offenders = []
        for _, r in bad.head(10).iterrows():
            kbits = ", ".join(f"{c}={r[c]}" for c in keys
                              if c in bad.columns and pd.notna(r[c]))
            who = r["node_id"] if pd.notna(r["node_id"]) else "<total>"
            offenders.append(f"{r['check']} {who}"
                             + (f" [{kbits}]" if kbits else "")
                             + f": delta {r['delta']:+,.2f}")
        if on_fail == "raise":
            raise ValueError(
                f"reconcile: {n_bad} check(s) failed (of {len(frame)}):\n"
                + "\n".join(offenders)
                + ("\n..." if n_bad > 10 else ""))
        warnings.warn(
            f"reconcile: {n_bad} check(s) failed (of {len(frame)}) — "
            f"filter the returned frame with ~frame.ok for the "
            f"violations.",
            UserWarning, stacklevel=2)
    return frame


_ADJUST_MODES = ("flag_only", "redistribute")


def adjust_many(
    quotas_long: pd.DataFrame,
    pipeline_cols: Union[str, List[str]],
    mode: str = "flag_only",
    coverage_thresholds: Optional[Dict[str, Any]] = None,
    max_adjustment_pct: float = 0.20,
    locked_nodes: Any = None,
    row_keys: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    PipelineAdjuster for batch outputs (issue #15): pipeline-coverage
    diagnosis (and optional zero-sum redistribution) on a cascade_many
    / cascade_levels long frame — per cascade, with the REAL
    PipelineAdjuster driving every number.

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
        despite the name it carries metric values — issue #16).
    pipeline_cols : str | list[str]
        Column(s) summed into each IC's pipeline (same contract as
        PipelineAdjuster's pipeline_attr — same-unit dollars).
    mode : str
        'flag_only' (default) — diagnosis columns only, quotas
        untouched. 'redistribute' — IC quotas rebalanced zero-sum
        within each manager on the CASCADED layer (PipelineAdjuster's
        contract); base_quota re-derives from each row's own hedge
        ratio (#21), which keeps the base layer exactly conservative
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
    """
    import networkx as nx
    from types import SimpleNamespace
    from b2b_revenue_forecasting.pipeline_adjuster import PipelineAdjuster

    if isinstance(pipeline_cols, str):
        pipeline_cols = [pipeline_cols]
    if not pipeline_cols:
        raise ValueError("adjust_many: pass at least one pipeline "
                         "column.")
    if mode not in _ADJUST_MODES:
        raise ValueError(f"mode must be one of {_ADJUST_MODES}, "
                         f"got '{mode}'.")
    required = {"node_id", "parent", "base_quota", "cascaded_quota"}
    missing = required - set(quotas_long.columns)
    if missing:
        raise ValueError(f"quotas_long is missing required columns "
                         f"{sorted(missing)}.")
    absent = [c for c in pipeline_cols if c not in quotas_long.columns]
    if absent:
        raise ValueError(
            f"adjust_many: {absent} not in quotas_long. Carry pipeline "
            f"columns onto leaf rows with cascade_many(metadata_cols="
            f"[...]) (v0.8.0; it carries metric values too — issue "
            f"#16).")

    df = quotas_long.copy()
    keys, key_of, row_ix, child_ix = _cascade_key_context(
        df, row_keys, exclude_cols=list(pipeline_cols),
        caller="adjust_many")

    for col in ("pipeline", "coverage_ratio", "healthy_threshold",
                "at_risk_threshold", "risk_status"):
        df[col] = None
    if mode == "redistribute":
        df["quota_delta"] = 0.0

    groups: Dict[Any, List[Any]] = {}
    for idx in df.index:
        groups.setdefault(key_of.at[idx], []).append(idx)

    for k, idxs in groups.items():
        # Rebuild what PipelineAdjuster expects, from the frame
        g = nx.DiGraph()
        for idx in idxs:
            g.add_node(df.at[idx, "node_id"])
        for idx in idxs:
            p_ = df.at[idx, "parent"]
            if pd.notna(p_) and (k, p_) in row_ix:
                g.add_edge(p_, df.at[idx, "node_id"])
        for idx in idxs:                       # leaf pipeline attrs
            node = df.at[idx, "node_id"]
            if g.out_degree(node) == 0:
                for col in pipeline_cols:
                    v = df.at[idx, col]
                    g.nodes[node][col] = (float(v) if pd.notna(v)
                                          else 0.0)
        quotas = {df.at[idx, "node_id"]:
                  float(df.at[idx, "cascaded_quota"]) for idx in idxs}
        pa = PipelineAdjuster(SimpleNamespace(graph=g), quotas,
                              pipeline_attr=list(pipeline_cols))
        thresholds = (dict(coverage_thresholds)
                      if coverage_thresholds else None)
        diag = pa.diagnose(thresholds).set_index("Node")
        for idx in idxs:
            node = df.at[idx, "node_id"]
            df.at[idx, "pipeline"] = diag.at[node, "Pipeline"]
            df.at[idx, "coverage_ratio"] = diag.at[node,
                                                   "Coverage_Ratio"]
            df.at[idx, "healthy_threshold"] = diag.at[
                node, "Healthy_Threshold"]
            df.at[idx, "at_risk_threshold"] = diag.at[
                node, "At_Risk_Threshold"]
            df.at[idx, "risk_status"] = diag.at[node, "Risk_Status"]

        if mode == "redistribute":
            thresholds = (dict(coverage_thresholds)
                          if coverage_thresholds else None)
            adjusted = pa.adjust("redistribute", thresholds,
                                 max_adjustment_pct, locked_nodes)
            for idx in idxs:
                node = df.at[idx, "node_id"]
                old_c = float(df.at[idx, "cascaded_quota"])
                new_c = float(adjusted.get(node, old_c))
                if abs(new_c - old_c) < 0.005:
                    continue
                old_b = float(df.at[idx, "base_quota"])
                ratio = (old_c / old_b) if old_b != 0 else 1.0
                df.at[idx, "cascaded_quota"] = round(new_c, 2)
                df.at[idx, "base_quota"] = round(new_c / ratio, 2)
                df.at[idx, "quota_delta"] = round(new_c - old_c, 2)

    # Recompute share_of_parent on the (possibly) edited base layer
    if mode == "redistribute" and "share_of_parent" in df.columns:
        for idx in df.index:
            k = key_of.at[idx]
            p_ = df.at[idx, "parent"]
            if pd.isna(p_) or (k, p_) not in row_ix:
                df.at[idx, "share_of_parent"] = 1.0
                continue
            pb = float(df.at[row_ix[(k, p_)], "base_quota"])
            nb = float(df.at[idx, "base_quota"])
            df.at[idx, "share_of_parent"] = (round(nb / pb, 6)
                                             if pb != 0
                                             else float("nan"))
    return df
