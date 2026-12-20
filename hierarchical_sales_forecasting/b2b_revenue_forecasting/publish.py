"""
Publication bundle (BFR-36): deterministic files, a manifest with
checksums, fail-closed on verification, ids only.
"""
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from b2b_revenue_forecasting import _cents
from b2b_revenue_forecasting.errors import VerificationError

_INCLUDE = ("territory", "person", "person_detail", "bridge", "ledger",
            "verify")
_PERSON_SCHEMA = {
    "person_id", "position_id", "role_type", "credit_mode", "split_pct",
    "seat_start", "seat_end", "seat_days", "sub_period_days",
    "time_fraction", "is_placeholder", "territory_amount", "full_seat",
    "proration_factor", "ramp_factor", "ramp_month", "policy_id",
    "event_id", "prorated", "personal", "policy_missing", "basis",
    "nodes_led", "target", "personal_uplifted", "n_cells", "n_territories",
    "share_adj", "proration_adj", "ramp_adj", "uplift_adj", "ties",
    "reason", "fraction", "amount"}
_MONEY = ("amount", "full_seat", "prorated", "personal", "territory_amount",
          "target", "base_quota", "cascaded_quota", "uplifted", "before",
          "after", "delta", "expected", "actual", "gap", "share_adj",
          "proration_adj", "ramp_adj", "uplift_adj", "personal_uplifted",
          "hedge_buffer", "node_delta", "baseline", "final")


def _canonical(df: pd.DataFrame, unit: float) -> pd.DataFrame:
    """Stable column order, stable row order, fixed number formats."""
    nd = _cents.decimals(unit)
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            out[c] = s.dt.strftime("%Y-%m-%d").where(s.notna(), "")
        elif pd.api.types.is_bool_dtype(s):
            out[c] = s.map(lambda v: "true" if v else "false")
        elif pd.api.types.is_float_dtype(s) or (
                c in _MONEY and pd.api.types.is_numeric_dtype(s)):
            if c in _MONEY:
                out[c] = s.map(lambda v: "" if v != v else f"{v:.{nd}f}")
            else:
                out[c] = s.map(lambda v: "" if v != v else repr(
                    round(float(v), 10)))
        else:
            out[c] = s.map(lambda v: "" if (v is None or (isinstance(
                v, float) and v != v)) else (
                json.dumps(v, sort_keys=True, default=str)
                if isinstance(v, (dict, list, tuple)) else str(v)))
    out = out.sort_values(list(out.columns), kind="stable") \
        .reset_index(drop=True)
    return out


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def publish(
    path: str,
    plan: Any = None,
    people: Any = None,
    formats: Sequence[str] = ("csv",),
    include: Sequence[str] = _INCLUDE,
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
) -> Dict[str, Any]:
    """
    Write the plan as a reproducible bundle in directory ``path``.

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
    """
    from b2b_revenue_forecasting import __version__
    bad = [f for f in formats if f not in ("csv", "parquet")]
    if bad:
        raise ValueError(f"formats must be 'csv' / 'parquet', got {bad}.")
    bad = [i for i in include if i not in _INCLUDE]
    if bad:
        raise ValueError(f"include entries {bad} are not in {_INCLUDE}.")
    if "parquet" in formats:
        try:
            import pyarrow  # noqa: F401
        except Exception as exc:
            raise ImportError(
                "formats=('parquet',) needs pyarrow: pip install "
                "'b2b-revenue-forecasting[parquet]'.") from exc
    if territory is None and plan is not None:
        territory = plan.leaves
    if unit is None:
        unit = (plan.unit if plan is not None else
                people.meta["unit"] if people is not None else 0.01)
    if checks is None:
        if plan is not None:
            checks = plan.verify(people=people)
        elif people is not None or territory is not None:
            from b2b_revenue_forecasting.verify import verify as _verify
            checks = _verify(territory if territory is not None
                             else people.leaf_targets, people=people,
                             unit=unit)
    ok = True if checks is None else not bool(
        (checks["status"] == "FAIL").any())
    if not ok and not override_reason:
        failed = checks[checks["status"] == "FAIL"]
        raise VerificationError(
            f"publish: {len(failed)} verification check(s) failed — "
            f"nothing was written. First: "
            f"{failed.head(5)[['check', 'scope', 'gap']].to_dict('records')}"
            f". Pass override_reason='...' to publish anyway (recorded in "
            f"the manifest).", checks=checks)
    if not fail_on_verify and not ok and not override_reason:
        raise VerificationError("fail_on_verify=False still needs an "
                                "override_reason on record.", checks=checks)
    tables: Dict[str, pd.DataFrame] = {}
    dropped: Dict[str, List[str]] = {}

    def person_safe(name, df):
        if not id_only or people is None:
            return df
        allowed = _PERSON_SCHEMA | set(people.cell_cols) | \
            set(people.meta["dims"]) | {"period"}
        drop = [c for c in df.columns if c not in allowed]
        if drop:
            dropped[name] = sorted(drop)
        return df[[c for c in df.columns if c in allowed]]

    if "territory" in include and territory is not None:
        tables["territory"] = territory
    if people is not None:
        a = people.assigned
        if "person_detail" in include:
            tables["person_detail"] = person_safe("person_detail", a)
            tables["withheld"] = people.withheld
        if "person" in include:
            by = ["person_id", "role_type"] + (
                ["period"] if "period" in a.columns else [])
            vals = [c for c in ("full_seat", "prorated", "personal")
                    if c in a.columns]
            u = people.meta["unit"]
            g = a.groupby(by, sort=False, dropna=False)
            per = g.size().rename("n_rows").reset_index()
            for c in vals:
                tot = pd.Series(_cents.units_array(a[c].to_numpy(), u),
                                index=a.index).groupby(
                    [a[b] for b in by], sort=False, dropna=False).sum()
                per[c] = _cents.from_units(tot.to_numpy(), u)
            tables["person"] = per
        if "bridge" in include:
            from b2b_revenue_forecasting.people import person_bridge
            tables["bridge"] = person_bridge(people)
        if getattr(people, "managers", None) is not None and \
                "person" in include:
            tables["managers"] = person_safe("managers", people.managers)
    if "ledger" in include:
        if ledger is None and plan is not None:
            ledger = plan.ledger
        if ledger is not None and len(ledger):
            tables["ledger"] = ledger
    if "verify" in include and checks is not None:
        tables["verify"] = checks
    os.makedirs(path, exist_ok=True)
    files: Dict[str, Any] = {}
    for name in sorted(tables):
        df = tables[name]
        can = _canonical(df, unit)
        totals = {}
        for c in df.columns:
            if c in _MONEY and pd.api.types.is_numeric_dtype(df[c]):
                totals[c] = int(_cents.units_array(
                    pd.to_numeric(df[c], errors="coerce").fillna(0.0)
                    .to_numpy(), unit).sum())
        if "csv" in formats:
            fn = f"{name}.csv"
            with open(os.path.join(path, fn), "w", encoding="utf-8",
                      newline="") as fh:
                fh.write(_cents.csv_text(can))
            files[fn] = {"sha256": _sha(os.path.join(path, fn)),
                         "rows": int(len(can)),
                         "columns": list(can.columns),
                         "totals_in_units": totals}
        if "parquet" in formats:
            fn = f"{name}.parquet"
            can.to_parquet(os.path.join(path, fn), index=False,
                           engine="pyarrow", compression="snappy")
            files[fn] = {"sha256": _sha(os.path.join(path, fn)),
                         "rows": int(len(can)),
                         "columns": list(can.columns),
                         "totals_in_units": totals}
    inputs: Dict[str, Any] = {}
    if people is not None:
        m = people.meta
        inputs.update(
            territory_checksum=m["source_checksum"],
            assignments_snapshot=m["assignments_snapshot"],
            policy_id=m.get("policy_id"),
            as_of=None if m.get("as_of") is None else str(
                pd.Timestamp(m["as_of"]).date()),
            period=[str(pd.Timestamp(d).date()) for d in m["period"]])
    elif territory is not None:
        from b2b_revenue_forecasting.people import frame_checksum
        inputs["territory_checksum"] = frame_checksum(territory)
    if plan is not None:
        inputs["plan"] = plan.fingerprint()
    manifest: Dict[str, Any] = {
        "package": "b2b-revenue-forecasting",
        "package_version": __version__,
        "unit": unit, "formats": sorted(formats), "id_only": bool(id_only),
        "dropped_columns": dropped, "files": files, "inputs": inputs,
        "verify": {"ok": bool(ok),
                   "n_checks": 0 if checks is None else int(len(checks)),
                   "n_failed": 0 if checks is None else int(
                       (checks["status"] == "FAIL").sum())},
        "verify_overridden": bool(not ok),
        "override_reason": override_reason if not ok else None,
    }
    if extra_manifest:
        manifest["extra"] = extra_manifest
    blob = json.dumps({k: v for k, v in manifest.items()}, sort_keys=True,
                      default=str)
    manifest["run_id"] = run_id or ("run-" + hashlib.sha256(
        blob.encode("utf-8")).hexdigest()[:16])
    with open(os.path.join(path, "manifest.json"), "w", encoding="utf-8",
              newline="") as fh:
        fh.write(json.dumps(manifest, sort_keys=True, indent=2,
                            default=str) + "\n")
    manifest["path"] = path
    return manifest
