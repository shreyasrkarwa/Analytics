# Contributing

Bug reports, questions and pull requests are welcome.

## Reporting a problem

Open an issue at <https://github.com/shreyasrkarwa/Analytics/issues> with:

- the package version (`python -c "import b2b_revenue_forecasting as b; print(b.__version__)"`),
  and your Python and pandas versions;
- the smallest input that shows the problem, **built from made-up data**;
- what you expected and what you got.

Please do not paste real company data into an issue: no real account,
product, territory or people names, and no real revenue figures. Rename
columns to generic ones (`region`, `team`, `rep`, `product`, `metric_a`)
and scale the numbers. A ten-row synthetic frame that reproduces the
behaviour is more useful than a real extract, and issues are public.

## Development setup

```bash
git clone https://github.com/shreyasrkarwa/Analytics.git
cd Analytics/hierarchical_sales_forecasting
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
python -m pytest tests -q
```

SciPy is optional at runtime. The solver tests are skipped without it.

## Before opening a pull request

1. **Tests pass**: `python -m pytest tests -q`.
2. **New behaviour has a test.** Money results are asserted in whole
   cents, not with a tolerance.
3. **Docs are updated.** The Python blocks in `README.md` and `docs/*.md`
   are executed by `tests/test_docs_examples.py`, so an example that no
   longer runs fails the suite. Mark an illustration-only block with
   ` ```python no-run `.
4. **API reference regenerated** if a public function or docstring
   changed: `python docs/_build_api_reference.py`.
5. **Changelog entry** under the next version in `CHANGELOG.md`. If a
   default changes, add it to `docs/upgrading.md` as well.

## Conventions

- Example and test data is synthetic and generic. Use names such as
  `AMER`/`EMEA`, `East`/`West`, `rep_01`, `T01`, `Cloud`/`OnPrem`,
  `ProductA`. Do not use the names of real companies or their products.
- Public functions return new frames; they do not modify their inputs.
- A failure that would produce a plan that does not add up raises a
  subclass of `BFRError`. Recoverable oddities warn with a subclass of
  `BFRWarning`.
- Docstrings open with one sentence saying what the function does, in
  words a planner would use, before any parameter detail.

## Releasing (maintainers)

1. Set the version in `b2b_revenue_forecasting/_version.py`.
2. Move the changelog entries under that version and date them.
3. `python docs/_build_api_reference.py`, then run the tests.
4. `python -m build` and `twine check dist/*`.
5. Tag the commit and upload with `twine upload dist/*`.
