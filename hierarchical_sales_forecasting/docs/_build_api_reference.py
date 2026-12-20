"""
Regenerate docs/api.md from the package's docstrings.

    python docs/_build_api_reference.py

Run it after adding or changing a public function. tests/test_docs_examples.py
fails if a name in ``b2b_revenue_forecasting.__all__`` is missing from api.md.
"""
import inspect
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import b2b_revenue_forecasting as bfr  # noqa: E402

GROUPS = [
    ("Build a plan", "Describe the hierarchy and split targets down it.", [
        "cascade_many", "MetricSpec", "HedgeByDepth", "Identity",
        "SalesHierarchy", "QuotaCascader", "cascade_levels", "from_leaves",
        "to_leaves", "build_leaf_metrics", "route_targets", "rollup_metrics"]),
    ("Adjust a plan", "Hold numbers, move money, and record what changed.", [
        "Pin", "Lock", "apply_pins", "validate_pins", "solve_pins",
        "suggest_tie_out", "transfer", "redistribute", "concentrate",
        "reallocate", "resplit_by_metric", "enforce_identities",
        "fit_constraints", "ledger", "explain", "carry_forward",
        "build_crosswalk", "remap"]),
    ("Layers: uplift and phasing", "Derive published layers from the base plan.", [
        "apply_uplift", "UpliftRule", "pins_to_base", "phase"]),
    ("People", "Turn territory targets into person and manager targets.", [
        "Assignments", "RoleAdapter", "register_role", "assign_targets",
        "PersonTargets", "TargetPolicy", "StartCutoff", "Proration",
        "apply_policies", "manager_targets", "apply_roster_changes",
        "person_bridge"]),
    ("Check and publish", "Prove the plan ties out and hand it over.", [
        "verify", "reconcile", "publish", "TargetPlan"]),
    ("Pipeline and forecast", "Compare targets with pipeline; correct forecast bias.", [
        "PipelineAdjuster", "adjust_many", "CommitReconciler"]),
    ("Errors, warnings and version", "Everything the library raises or warns with.", [
        "BFRError", "NegativeTargetError", "PinConflictError", "EmptyScopeError",
        "FloorError", "PolicyError", "VerificationError", "CrosswalkError",
        "GateAllocationError", "HierarchyValidationError",
        "VersionRequirementError", "BFRWarning", "ZeroMetricAllocationWarning",
        "NegativeTargetWarning", "IdentityBreakWarning", "ZeroBaselineWarning",
        "require", "__version__"]),
]

# Development-tracker references inside docstrings mean nothing to a reader.
_TRACKER = [
    (re.compile(r"\s*\((?:GitHub )?issues?\s+#\d+(?:\s*[/,&]\s*#?\d+)*\)", re.I), ""),
    (re.compile(r"\s*\(BFR-\d+(?:\s*[/,]\s*BFR-\d+)*\)"), ""),
    (re.compile(r"\s*\(#\d+(?:\s*[/,]\s*#\d+)*\)"), ""),
    (re.compile(r"\((?:GitHub )?issues?\s+#\d+(?:\s*[/,&]\s*#?\d+)*,\s*", re.I), "("),
    (re.compile(r",\s*(?:GitHub )?issues?\s+#\d+(?:\s*[/,&]\s*#?\d+)*\)", re.I), ")"),
    (re.compile(r"\s*[\u2014-]\s*issues?\s+#\d+(?:\s*[/,]\s*#?\d+)*", re.I), ""),
    (re.compile(r"\bper issue #\d+'s contract", re.I), "by contract"),
    (re.compile(r"\s*\bissues?\s+#\d+(?:\s*[/,&]\s*#?\d+)*(?:'s)?", re.I), ""),
    (re.compile(r"\bBFR-\d+\b\s*[\u2014:-]?\s*"), ""),
    (re.compile(r"(?<=[\s(])#\d+\s+(?=[a-z])"), ""),
]


def clean(text):
    for rx, repl in _TRACKER:
        text = rx.sub(repl, text)
    return text


def signature(obj):
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        return ""
    sig = re.sub(r"\b(?:pandas\.core\.frame\.|pandas\.core\.series\.|pandas\.)", "pd.", sig)
    sig = re.sub(r"\bb2b_revenue_forecasting\.[a-z_]+\.", "", sig)
    sig = re.sub(r"ForwardRef\('([^']+)'\)", r"\1", sig)
    sig = sig.replace("typing.", "").replace("NoneType", "None")
    sig = re.sub(r"<factory>", "...", sig)
    return sig


def wrap_signature(name, sig, width=88):
    line = f"{name}{sig}"
    if len(line) <= width or not sig.startswith("("):
        return line
    depth, parts, cur = 0, [], ""
    body, tail = sig[1:], ""
    close = body.rfind(")")
    body, tail = body[:close], body[close:]
    for ch in body:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return f"{name}(\n" + "".join(f"    {p},\n" for p in parts) + tail


def summary(doc):
    first = doc.strip().split("\n\n")[0]
    return " ".join(line.strip() for line in first.splitlines())


def entry(name):
    obj = getattr(bfr, name)
    out = [f"### {name}", ""]
    if isinstance(obj, str):
        out += [f"The installed version string, for example `\"{obj}\"`.", ""]
        return out
    doc = clean(inspect.getdoc(obj) or "")
    is_exc = inspect.isclass(obj) and issubclass(obj, (Exception, Warning))
    kind = "class " if inspect.isclass(obj) else ""
    sig = "" if is_exc else signature(obj)
    out += ["```text", wrap_signature(kind + name, sig), "```", ""]
    if is_exc:
        bases = ", ".join(b.__name__ for b in obj.__mro__[1:3])
        out += [f"{summary(doc) or 'Exception.'} Subclass of `{bases}`.", ""]
        return out
    looks_like_params = bool(re.match(r"\s*\w+\s*:", doc)) or doc.startswith("Parameters")
    if doc and not looks_like_params:
        out += [summary(doc), ""]
    rest = doc if looks_like_params else "\n\n".join(doc.strip().split("\n\n")[1:])
    if rest.strip():
        out += ["<details><summary>Full description and parameters</summary>", "",
                "```text", rest.strip(), "```", "", "</details>", ""]
    if inspect.isclass(obj):
        rows = []
        for mname, m in sorted(vars(obj).items()):
            if mname.startswith("_"):
                continue
            fn = m.__func__ if isinstance(m, (classmethod, staticmethod)) else m
            if isinstance(m, property):
                rows.append((mname, "property", summary(clean(inspect.getdoc(m) or ""))))
            elif callable(fn):
                msig = signature(fn)
                msig = re.sub(r"^\((self|cls)(, )?", "(", msig)
                rows.append((f"{mname}{msig}", "method", summary(clean(inspect.getdoc(fn) or ""))))
        if rows:
            out += ["| Member | Description |", "|---|---|"]
            for label, _, desc in rows:
                label = label if len(label) <= 110 else label[:107] + "..."
                desc = (desc[:260] + "…") if len(desc) > 260 else desc
                out.append(f"| `{label.replace('|', chr(92) + '|')}` | {desc.replace('|', chr(92) + '|')} |")
            out.append("")
    return out


def build():
    listed = [n for _, _, names in GROUPS for n in names]
    public = [n for n in bfr.__all__ if not inspect.ismodule(getattr(bfr, n))]
    missing = sorted(set(public) - set(listed))
    if missing:
        raise SystemExit(f"Add these public names to a group in {__file__}: {missing}")
    lines = [
        "# API reference", "",
        f"Generated from the docstrings of version {bfr.__version__} by "
        "`docs/_build_api_reference.py`. Do not edit by hand.", "",
        "Everything here is importable from the top level:", "",
        "```python", "import b2b_revenue_forecasting as bfr", "```", "",
        "For a guided introduction see [Getting started](getting-started.md); "
        "for the vocabulary see [Concepts](concepts.md).", "",
        "## Contents", ""]
    for title, blurb, names in GROUPS:
        anchor = re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-")
        links = " · ".join(f"[`{n}`](#{n.lower()})" for n in names)
        lines += [f"**[{title}](#{anchor})** — {blurb}  ", links, ""]
    for title, blurb, names in GROUPS:
        lines += [f"## {title}", "", blurb, ""]
        for n in names:
            lines += entry(n)
    text = "\n".join(lines).rstrip() + "\n"
    (ROOT / "docs" / "api.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    out = build()
    print(f"wrote docs/api.md ({len(out):,} characters)")
