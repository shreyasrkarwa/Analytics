"""
Hierarchy migration (BFR-17): re-key pins, locks, floors and published
references through an old -> new crosswalk, loudly.
"""
from typing import Any, Collection, Dict, Iterator, List, Optional, Sequence, Tuple

import pandas as pd

from b2b_revenue_forecasting.errors import CrosswalkError
from b2b_revenue_forecasting.pin_api import Lock
from b2b_revenue_forecasting.pins import Pin


def build_crosswalk(
    old_assignments: pd.DataFrame,
    new_assignments: pd.DataFrame,
    key: str = "entity_id",
    by: str = "majority",
    require_one_to_one: bool = True,
    *,
    old_col: str = "leaf_id",
    new_col: str = "leaf_id",
    weight_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build an old-leaf -> new-leaf crosswalk from the entities (accounts)
    each leaf holds: an old leaf maps to the new leaf that received the
    MAJORITY of its entities (or of ``weight_col``).

    Returns ``(crosswalk, report)``. ``crosswalk`` has ``old_id``,
    ``new_id``, ``share`` (of the old leaf's entities that moved there)
    and ``n_entities``. ``report`` lists EVERY old id with a status:
    ``mapped``, ``unmapped`` (no entity found in the new assignment),
    ``ambiguous`` (no strict majority) or ``many_to_one`` (several old
    ids land on one new id). With ``require_one_to_one=True`` anything
    but ``mapped`` raises CrosswalkError carrying the problem rows.
    """
    if by != "majority":
        raise ValueError("Only by='majority' is supported.")
    for nm, df, col in (("old", old_assignments, old_col),
                        ("new", new_assignments, new_col)):
        miss = [c for c in (key, col) if c not in df.columns]
        if miss:
            raise ValueError(f"{nm}_assignments is missing columns {miss}.")
    o = old_assignments[[key, old_col]
                        + ([weight_col] if weight_col else [])].copy()
    o.columns = ["_k", "old_id"] + (["_w"] if weight_col else [])
    if not weight_col:
        o["_w"] = 1.0
    n = new_assignments[[key, new_col]].drop_duplicates(key).copy()
    n.columns = ["_k", "new_id"]
    j = o.merge(n, on="_k", how="left")
    tot = j.groupby("old_id", sort=False)["_w"].sum()
    cnt = (j.dropna(subset=["new_id"])
           .groupby(["old_id", "new_id"], sort=False)["_w"].sum()
           .reset_index())
    rows = []
    for old, t in tot.items():
        c = cnt[cnt["old_id"] == old].sort_values(
            ["_w", "new_id"], ascending=[False, True], kind="stable")
        if not len(c):
            rows.append({"old_id": old, "new_id": None, "share": 0.0,
                         "n_entities": float(t), "status": "unmapped"})
            continue
        top = c.iloc[0]
        share = float(top["_w"]) / float(t) if t else 0.0
        tie = len(c) > 1 and float(c.iloc[1]["_w"]) == float(top["_w"])
        rows.append({"old_id": old, "new_id": top["new_id"], "share": share,
                     "n_entities": float(t),
                     "status": "ambiguous" if (tie or share <= 0.5)
                     else "mapped"})
    report = pd.DataFrame(rows, columns=["old_id", "new_id", "share",
                                         "n_entities", "status"])
    ok = report["status"] == "mapped"
    dup = report[ok].duplicated("new_id", keep=False)
    report.loc[report[ok].index[dup.to_numpy()], "status"] = "many_to_one"
    bad = report[report["status"] != "mapped"]
    if require_one_to_one and len(bad):
        raise CrosswalkError(
            f"Crosswalk is not one-to-one: "
            f"{bad['status'].value_counts().to_dict()}. First: "
            f"{bad.head(5).to_dict('records')}", problems=bad)
    cw = report[report["status"] == "mapped"][
        ["old_id", "new_id", "share", "n_entities"]].reset_index(drop=True)
    return cw, report


class Remapped:
    """Result of :func:`remap`. Unpacks as ``pins, locks, floors,
    reference``; ``.report`` lists every id that was re-keyed, passed
    through or orphaned."""

    def __init__(self, pins, locks, floors, reference, report):
        self.pins, self.locks = pins, locks
        self.floors, self.reference = floors, reference
        self.report = report

    def __iter__(self) -> Iterator[Any]:
        return iter((self.pins, self.locks, self.floors, self.reference))


def remap(
    crosswalk: pd.DataFrame,
    pins: Optional[Sequence[Pin]] = None,
    locks: Optional[Sequence[Lock]] = None,
    floors: Optional[pd.DataFrame] = None,
    reference: Optional[pd.DataFrame] = None,
    strict: bool = True,
    *,
    id_cols: Sequence[str] = ("leaf_id", "node_id", "parent", "territory_id"),
    valid_ids: Optional[Collection[Any]] = None,
) -> Remapped:
    """
    Re-key saved constraints onto a new hierarchy.

    Every node id referenced by a pin (``node``, ``exclude``), a lock, or
    the ``id_cols`` of the ``floors`` / ``reference`` frames is looked up
    in ``crosswalk`` (``old_id`` -> ``new_id``). An id missing from the
    crosswalk is kept only if it is listed in ``valid_ids`` (ids that
    exist unchanged in the new hierarchy — regions, unchanged teams);
    otherwise it is an ORPHAN: strict mode raises CrosswalkError listing
    them, non-strict mode drops the constraint / rows and reports it.
    A crosswalk that is not one-to-one raises in strict mode.
    """
    cw = crosswalk
    if not {"old_id", "new_id"} <= set(cw.columns):
        raise ValueError("crosswalk needs 'old_id' and 'new_id' columns.")
    problems = []
    if cw["old_id"].duplicated().any():
        problems += [{"id": v, "problem": "one_to_many"} for v in
                     cw.loc[cw["old_id"].duplicated(keep=False), "old_id"]
                     .unique()]
    if cw["new_id"].duplicated().any():
        problems += [{"id": v, "problem": "many_to_one"} for v in
                     cw.loc[cw["new_id"].duplicated(keep=False), "new_id"]
                     .unique()]
    if cw["new_id"].isna().any():
        problems += [{"id": v, "problem": "unmapped"} for v in
                     cw.loc[cw["new_id"].isna(), "old_id"]]
    if problems and strict:
        raise CrosswalkError(
            f"remap(strict=True): the crosswalk is not one-to-one — "
            f"{problems[:10]}", problems=pd.DataFrame(problems))
    mp = {str(o): n for o, n in zip(cw["old_id"], cw["new_id"])
          if n is not None and n == n}
    valid = {str(v) for v in (valid_ids or [])}
    rows: List[Dict[str, Any]] = []

    def look(kind, ref, old):
        s = str(old)
        if s in mp:
            rows.append({"kind": kind, "ref": ref, "old_id": old,
                         "new_id": mp[s], "status": "remapped"})
            return mp[s]
        if s in valid:
            rows.append({"kind": kind, "ref": ref, "old_id": old,
                         "new_id": old, "status": "unchanged"})
            return old
        rows.append({"kind": kind, "ref": ref, "old_id": old,
                     "new_id": None, "status": "orphaned"})
        return None

    new_pins = None
    if pins is not None:
        new_pins = []
        for i, p in enumerate(pins):
            ref = p.ref or f"pin[{i}]:{p.node}"
            node = look("pin", ref, p.node)
            excl = [look("pin.exclude", ref, e) for e in p.exclude]
            if node is None or any(e is None for e in excl):
                continue
            new_pins.append(p.replace(node=str(node),
                                      exclude=[str(e) for e in excl]))
    new_locks = None
    if locks is not None:
        new_locks = []
        for lk in locks:
            node = look("lock", lk.ref, lk.node)
            if node is not None:
                new_locks.append(lk.replace(node=str(node)))

    def frame(kind, df):
        if df is None:
            return None
        out = df.copy()
        keep = pd.Series(True, index=out.index)
        cols = [c for c in id_cols if c in out.columns]
        if not cols:
            raise ValueError(f"{kind}: none of id_cols={list(id_cols)} are "
                             f"columns of the frame.")
        for c in cols:
            cache: Dict[Any, Any] = {}
            vals = []
            for v in out[c]:
                if v is None or (isinstance(v, float) and v != v):
                    vals.append(v)
                    continue
                if v not in cache:
                    cache[v] = look(f"{kind}.{c}", None, v)
                vals.append(cache[v])
            out[c] = vals
            keep &= pd.Series([(v is not None) or (o is None) or
                               (isinstance(o, float) and o != o)
                               for v, o in zip(vals, df[c])],
                              index=out.index)
        return out[keep].reset_index(drop=True)
    new_floors = frame("floors", floors)
    new_ref = frame("reference", reference)
    report = pd.DataFrame(rows, columns=["kind", "ref", "old_id", "new_id",
                                         "status"])
    orph = report[report["status"] == "orphaned"]
    if strict and len(orph):
        raise CrosswalkError(
            f"remap(strict=True): {len(orph)} constraint id(s) are not in "
            f"the crosswalk: {orph.head(10).to_dict('records')}",
            problems=orph)
    return Remapped(new_pins, new_locks, new_floors, new_ref, report)
