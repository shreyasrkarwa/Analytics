# Documentation

`b2b-revenue-forecasting` turns top-level revenue targets into territory
and person targets that add up exactly. These pages are ordered the way a
planning cycle runs.

## Start here

| Page | Read it when |
|---|---|
| [Getting started](getting-started.md) | You are new. Covers the two input tables, a first cascade, and how to read the output. About ten minutes. |
| [Concepts](concepts.md) | A term in another page is unfamiliar: taxonomy, group key, metric, gate, hedge, pin, lock, floor, unit. |

## The planning cycle

| Step | Page | What you get |
|---|---|---|
| 1 | [Cascading targets](cascading.md) | A target for every node of the hierarchy, split by the metrics you choose |
| 2 | [Adjusting a plan](adjusting.md) | Agreed numbers held in place, money moved between nodes, and a record of every change |
| 3 | [People, phasing and policies](people.md) | Monthly targets, and a target for each person from a dated roster |
| 4 | [Verify and publish](verify-and-publish.md) | Proof that everything ties out, and a reproducible bundle to hand over |
| — | [Pipeline and forecast checks](pipeline-and-forecast.md) | Targets compared with open pipeline; manager forecasts corrected for bias |

## Reference

| Page | Contents |
|---|---|
| [API reference](api.md) | Every public function and class with its signature |
| [Upgrading](upgrading.md) | Defaults that changed between versions and how to keep the old behaviour |
| [Feature notes by release](feature-notes-by-release.md) | Long-form notes on individual features, in the order they shipped |
| [Changelog](../CHANGELOG.md) | Every release |

## Worked examples

| File | Shows |
|---|---|
| [`examples/end_to_end_people.py`](../examples/end_to_end_people.py) | The whole cycle on a toy region: cascade, pins and locks, phasing, person targets, verify, publish |
| [`examples/walkthrough.py`](../examples/walkthrough.py) | A long tour of the cascade and adjustment features on generated data |
| [`demo_full_pipeline.py`](../demo_full_pipeline.py) | A single-tree cascade with pipeline diagnosis and an HTML dashboard |
