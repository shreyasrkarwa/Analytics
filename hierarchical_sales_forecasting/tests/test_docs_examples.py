"""
The documentation is executable.

Every ```python block in README.md and docs/*.md runs here, top to bottom
within its file (blocks in one file share a namespace, like cells in a
notebook). A block that is illustration only is fenced as
```python no-run and is skipped.

If this test fails, a code sample in the docs no longer matches the code.
"""
import os
import pathlib
import re
import warnings

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md"] + sorted(
    p for p in (ROOT / "docs").glob("*.md")
    # generated / archival pages hold signatures and historical snippets
    if p.name not in ("api.md", "feature-notes-by-release.md"))

FENCE = re.compile(r"^```python[ \t]*(?P<flag>[\w-]*)[ \t]*\n(?P<body>.*?)^```",
                   re.S | re.M)


def blocks(path):
    text = path.read_text(encoding="utf-8")
    return [m.group("body") for m in FENCE.finditer(text)
            if m.group("flag") != "no-run"]


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_doc_examples_run(path, tmp_path, monkeypatch):
    code = blocks(path)
    if not code:
        pytest.skip("no runnable python blocks")
    needs_scipy = any("solve_pins" in b or "suggest_tie_out" in b
                      or ".apply(" in b for b in code)
    if needs_scipy:
        pytest.importorskip("scipy")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BFR_DOCS_REPO_ROOT", str(ROOT))
    ns = {"__name__": "__docs__"}
    for i, body in enumerate(code, 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                exec(compile(body, f"{path.name}[block {i}]", "exec"), ns)
            except Exception as exc:      # pragma: no cover - failure path
                raise AssertionError(
                    f"{path.name}: python block {i} failed: "
                    f"{type(exc).__name__}: {exc}\n---\n{body}") from exc


def test_docs_have_no_broken_relative_links():
    link = re.compile(r"\]\((?!https?://|#|mailto:)([^)#\s]+)(#[^)]*)?\)")
    missing = []
    for path in [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md")):
        for target, _ in link.findall(path.read_text(encoding="utf-8")):
            if not (path.parent / target).exists():
                missing.append(f"{path.name} -> {target}")
    assert not missing, missing


def test_api_reference_lists_every_public_name():
    import inspect

    import b2b_revenue_forecasting as bfr

    text = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    headings = set(re.findall(r"^### (\S+)$", text, re.M))
    public = {n for n in bfr.__all__
              if not inspect.ismodule(getattr(bfr, n))}
    missing = sorted(public - headings)
    assert not missing, (
        f"docs/api.md is missing {missing}; run "
        f"python docs/_build_api_reference.py")
