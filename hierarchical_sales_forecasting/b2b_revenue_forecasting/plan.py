"""
`TargetPlan` — the end-to-end workflow in one object (BFR-29):

    plan targets -> territory targets -> pins / locks / floors / uplift
        -> sub-period phasing -> person targets -> verify -> publish

Every arrow is integer-unit conserving, leaves a ledger entry where money
moves, and can be gated with ``plan.verify()``.
"""
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting.batch import cascade_many
from b2b_revenue_forecasting.leaves import to_leaves


class TargetPlan:
    """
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
    """

    def __init__(self, hierarchy: pd.DataFrame, targets: pd.DataFrame,
                 taxonomy: List[str], hard_keys: List[str],
                 unit: float = 0.01, target_col: str = "target",
                 group_keys: Optional[List[str]] = None):
        self.hierarchy = hierarchy
        self.targets = targets
        self.taxonomy = list(taxonomy)
        self.hard_keys = list(hard_keys)
        self.unit = unit
        self.target_col = target_col
        if group_keys is None:
            group_keys = [c for c in targets.columns
                          if c != target_col and c in hierarchy.columns]
            if not group_keys:
                group_keys = [self.taxonomy[0]] \
                    if self.taxonomy[0] in targets.columns else []
        self.group_keys = list(group_keys)
        self.territory_col = self.taxonomy[-1]
        self.quotas: Optional[pd.DataFrame] = None
        self.leaves: Optional[pd.DataFrame] = None
        self.base_leaves: Optional[pd.DataFrame] = None
        self.ledger = pd.DataFrame()
        self.pins: List[Any] = []
        self.locks: List[Any] = []
        self.floors_col: Optional[str] = None
        self.sub_period_col: Optional[str] = None
        self.steps: List[str] = []
        self.reports: Dict[str, Any] = {}

    # -- 1. territory targets ------------------------------------------------
    def cascade(self, metrics=None, **kwargs) -> "TargetPlan":
        """Run ``cascade_many`` (all its keywords pass through:
        ``weight_fallback=``, ``sign_policy=``, ``floor_col=`` ...)."""
        tdf = self.targets
        gk = list(self.group_keys)
        if not gk:
            root = self.hierarchy[self.taxonomy[0]].iloc[0]
            tdf = tdf.assign(**{self.taxonomy[0]: root})
            gk = [self.taxonomy[0]]
        q, w = cascade_many(self.hierarchy, tdf, gk, self.target_col,
                            self.taxonomy, metrics=metrics, unit=self.unit,
                            **kwargs)
        self.quotas, self.reports["weights"] = q, w
        lv = to_leaves(q, value_col="base_quota",
                       leaf_col=self.territory_col, amount_col="amount")
        if self.target_col in lv.columns:
            lv = lv.drop(columns=[self.target_col])
        self.leaves = lv
        self.base_leaves = lv.copy()
        self.cascade_keys = [k for k in q.attrs.get("cascade_row_keys", [])
                             if k in lv.columns]
        miss = [k for k in self.hard_keys if k not in lv.columns]
        if miss:
            raise ValueError(f"hard_keys {miss} are not columns of the leaf "
                             f"frame ({list(lv.columns)}).")
        self.steps.append("cascade")
        return self

    # -- 2. constraints ------------------------------------------------------
    def apply(self, pins: Sequence[Any] = (), locks: Sequence[Any] = (),
              floors: Optional[Any] = None, uplift: Any = None,
              **kwargs) -> "TargetPlan":
        """Solve pins / locks / floors jointly on the leaf frame
        (``solve_pins``; fails closed by default) and optionally add the
        uplift layer. ``floors`` is a leaf column name or a frame keyed
        by the territory column (+ cascade keys) with a ``floor``
        column."""
        self._need("cascade")
        lv = self.leaves
        floors_col = None
        if floors is not None:
            if isinstance(floors, str):
                floors_col = floors
            else:
                fc = [c for c in floors.columns if c not in lv.columns]
                if len(fc) != 1:
                    raise ValueError("floors frame needs exactly one new "
                                     "column (the floor amount).")
                on = [c for c in floors.columns if c in lv.columns]
                lv = lv.merge(floors, on=on, how="left")
                floors_col = fc[0]
                lv[floors_col] = lv[floors_col].fillna(0.0)
        if pins or locks or floors_col:
            from b2b_revenue_forecasting.solve import solve_pins
            kwargs.setdefault("fallback", "global")
            kwargs.setdefault("node_cols", [c for c in self.taxonomy
                                            if c in lv.columns])
            out, rep = solve_pins(lv, self.hard_keys, list(pins),
                                  list(locks), floors_col=floors_col,
                                  unit=self.unit, value_col="amount",
                                  **kwargs)
            self.reports["solve"] = rep
            if len(rep.ledger):
                self.ledger = pd.concat([self.ledger, rep.ledger],
                                        ignore_index=True)
            lv = out
            self.pins += list(pins)
            self.locks += list(locks)
            self.floors_col = floors_col
        self.leaves = lv
        self.base_leaves = lv.copy()
        if uplift is not None:
            from b2b_revenue_forecasting.uplift import apply_uplift
            up, urep = apply_uplift(lv, uplift, unit=self.unit,
                                    group_keys=self.hard_keys,
                                    value_col="amount")
            self.leaves = up
            self.reports["uplift"] = urep
        self.steps.append("apply")
        return self

    # -- 3. phasing ------------------------------------------------------------
    def phase(self, curves: pd.DataFrame, period_col: str = "period",
              sub_period_col: str = "month", **kwargs) -> "TargetPlan":
        self._need("cascade")
        from b2b_revenue_forecasting.phasing import phase as _phase
        vc = ["amount"] + (["uplifted"] if "uplifted" in self.leaves.columns
                           else [])
        self.leaves = _phase(self.leaves, curves, period_col=period_col,
                             sub_period_col=sub_period_col, unit=self.unit,
                             value_cols=vc, **kwargs)
        self.sub_period_col = sub_period_col
        self.steps.append("phase")
        return self

    # -- 4. people -------------------------------------------------------------
    def to_people(self, assignments: Any, roles: Optional[Sequence[Any]] = None,
                  policies: Any = None, events: Optional[pd.DataFrame] = None,
                  as_of: Any = None, leads: Optional[pd.DataFrame] = None,
                  reference: Any = None, value_col: str = "amount",
                  **kwargs) -> Any:
        """Territory -> person targets. ``assignments`` is an
        ``Assignments`` (or a raw frame + ``period=`` in kwargs);
        ``policies`` adds personal targets; ``leads`` adds manager
        targets (``people.managers``)."""
        self._need("cascade")
        from b2b_revenue_forecasting import people as _pp
        if not isinstance(assignments, _pp.Assignments):
            assignments = _pp.Assignments.from_frame(
                assignments, as_of=as_of,
                **{k: kwargs.pop(k) for k in list(kwargs)
                   if k in ("period", "territory_col", "position_col",
                            "person_col", "start_col", "end_col",
                            "split_col", "role_col", "recorded_col",
                            "on_invalid", "allow_open_end")})
        drop = [c for c in ("uplifted", "uplift_rate", "uplift_source",
                            "curve_id", "curve_version", "curve_scope",
                            "curve_norm_deviation", self.floors_col)
                if c and c in self.leaves.columns and c != value_col]
        lt = self.leaves.drop(columns=drop)
        if value_col != "amount":
            lt = lt.drop(columns=["amount"]).rename(
                columns={value_col: "amount"})
        ppl = _pp.assign_targets(
            lt, assignments, sub_period_col=self.sub_period_col,
            roles=roles, territory_col=self.territory_col,
            value_col="amount", unit=self.unit, reference=reference,
            **kwargs)
        if policies is not None:
            from b2b_revenue_forecasting.policies import apply_policies
            ppl = apply_policies(ppl, policies, events=events)
        if leads is not None:
            ppl.managers = _pp.manager_targets(
                lt, leads, node_cols=[c for c in self.taxonomy
                                      if c in lt.columns],
                sub_period_col=self.sub_period_col, value_col="amount",
                period=assignments.period, territory_col=self.territory_col,
                unit=self.unit)
        self.steps.append("to_people")
        return ppl

    # -- gates -----------------------------------------------------------------
    def verify(self, people: Any = None, **kwargs) -> pd.DataFrame:
        """Territory-stage and (with ``people``) person-stage gate in one
        call: plan targets at the cascade grain, every hard-key marginal,
        pins, locks, floors, and the person checks."""
        self._need("cascade")
        from b2b_revenue_forecasting.verify import verify as _verify
        grain = [c for c in self.targets.columns
                 if c != self.target_col and c in self.base_leaves.columns]
        tg = self.targets
        if self.quotas is not None:
            blocked = self.quotas.attrs.get("blocked_targets") or []
            dropped = self.quotas.attrs.get("dropped_targets") or []
            skip = pd.DataFrame(list(blocked) + list(dropped))
            if len(skip) and grain:
                key = pd.Series(_cents.row_keys(tg[grain]), index=tg.index)
                tg = tg[~key.isin(set(_cents.row_keys(skip[grain])))]
        chk = _verify(self.base_leaves, tg, grain=grain,
                      marginals=[g for g in grain if len(grain) > 1],
                      unit=self.unit, value_col="amount",
                      target_col=self.target_col, pins=self.pins,
                      locks=self.locks, floors=self.floors_col,
                      node_cols=[c for c in self.taxonomy
                                 if c in self.base_leaves.columns],
                      **kwargs)
        if people is not None:
            from b2b_revenue_forecasting.verify import _Acc, _verify_people
            acc = _Acc(self.unit, 0)
            # the phased payload must still tie to the territory leaves
            lt = people.leaf_targets
            gcols = [c for c in self.cascade_keys + [self.territory_col]
                     if c in lt.columns and c in self.leaves.columns]
            src_col = people.meta["value_col"]
            a = pd.Series(_cents.units_array(lt[src_col].to_numpy(),
                                             self.unit)).sum()
            b = pd.Series(_cents.units_array(
                self.leaves["amount"].to_numpy(), self.unit)).sum()
            acc.add("people:payload_total_eq_territory",
                    {"grain": gcols}, int(b), int(a), tol=0)
            _verify_people(acc, people, None, kwargs.get("downstream"),
                           self.unit)
            extra = pd.DataFrame(acc.rows)
            chk = pd.concat([chk, extra], ignore_index=True)
        chk.attrs["ok"] = not bool((chk["status"] == "FAIL").any())
        self.reports["verify"] = chk
        return chk

    def publish(self, path: str, people: Any = None, **kwargs) -> Dict[str, Any]:
        from b2b_revenue_forecasting.publish import publish as _publish
        return _publish(path, plan=self, people=people, **kwargs)

    # -- helpers ---------------------------------------------------------------
    def _need(self, step: str) -> None:
        if step not in self.steps:
            raise RuntimeError(f"TargetPlan: call .{step}() first.")

    def fingerprint(self) -> Dict[str, Any]:
        from b2b_revenue_forecasting.people import frame_checksum
        return {"targets": frame_checksum(self.targets),
                "taxonomy": self.taxonomy, "hard_keys": self.hard_keys,
                "steps": list(self.steps),
                "pins": sorted(str(getattr(p, "ref", None) or p.node)
                               for p in self.pins),
                "locks": sorted(l.ref for l in self.locks)}
