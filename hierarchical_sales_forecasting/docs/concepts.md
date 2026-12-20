# Concepts

The vocabulary used across the library, in plain words. Each entry says
what the thing is, why it exists, and which argument controls it.

## Hierarchy, taxonomy, node, leaf

The **hierarchy** is the org tree targets flow down: company → region →
team → rep, or any other depth from two levels up. The list of level
column names, top first, is the **taxonomy**. Every distinct value in the
tree is a **node**. The lowest level is the **leaf** level — usually a
rep or a territory. Only leaves carry metrics; everything above is a
roll-up.

## Target, group key, sub-target

A **target** is a number you were handed: "Cloud, Q1, 1,000,000". The
targets table usually has several label columns. They play two different
roles:

- A **group key** is a label that also exists in the hierarchy table,
  because it changes *who* is eligible or *how* to split. Product is the
  usual one. Each combination of group keys is cascaded with its own
  weights.
- A **sub-target** column exists only in the targets table — typically
  the quarter. Each sub-target is cascaded with the same weights as its
  group and labelled in the output.

A **cascade** is one target row flowing down one tree.

## Metric, weight, direction

A **metric** is a leaf-level number that decides shares: prior bookings,
account count, installed seats, headcount. `MetricSpec` declares one:

| Field | Meaning |
|---|---|
| `name`, `columns` | The metric's label and the column(s) that hold it. Several columns (for example four quarters) are combined by `aggregation`, sum by default. |
| `weight` | Relative importance when several metrics are blended. Weights are normalised, so `0.7` and `0.3` mean 70/30. |
| `direction` | `"proportional"` — more of the metric means a bigger share. `"inverse"` — more means a smaller share (for example, accounts that have already bought a lot). |

You always choose the direction. The library can report correlations and
suggest weights (`MetricSpec.suggest_weights`, or `suggest_config=` on
`cascade_many`), but it does not override your call.

## Gate

A **gate** decides who is *eligible* for a cascade at all, as opposed to
how big a share they get. A rep with no on-prem customers should get zero
of an on-prem renewal target, however large their other numbers are.
`gate_metrics=[MetricSpec("onprem_seats", columns=["onprem_seats"])]`
means: a leaf with `onprem_seats` of zero gets nothing from this cascade,
and its share goes to eligible siblings. `gate_threshold` and `gate_mode`
set the cut-off.

## Hedge, base and cascaded amounts

Many organisations assign managers slightly more than the sum they owe
upward, so the plan survives a missed territory. That buffer is the
**hedge**, also called over-assignment. `hedge_multiplier=1.05` means
each manager's reports are given 5% more than the manager owes.

Because of the hedge, every row has two amounts:

| Column | What it is | Adds up? |
|---|---|---|
| `base_quota` | The un-hedged plan. | Yes — every parent equals the sum of its children, and the top equals the target. |
| `cascaded_quota` | What is actually assigned, hedge included. | Children sum to parent × hedge. |

With no hedge the two columns are equal. Checks and adjustments work on
`base_quota` unless you ask for the cascaded basis. A hedge can be one
number, a per-node mapping, or per level with `HedgeByDepth`.

An **uplift** (`apply_uplift`) is a different thing: a separate published
layer, `base × (1 + rate)`, rounded per leaf, for organisations that
communicate a stretch number alongside the plan number.

## Unit and exactness

Money is held as whole **units** — cents by default (`unit=0.01`). A
parent's units are divided among its children by the largest-remainder
method, so nothing is lost or created by rounding and every level ties
out exactly. Ties are broken in a fixed order, so the same inputs always
give the same output, byte for byte.

## Pin, lock, floor

Three ways to say "this number is not negotiable":

| | Fixes | Typical request |
|---|---|---|
| **Pin** | One node's total, optionally inside a scope such as one product and quarter | "Rep 3 carries exactly 300,000 of Cloud in Q1." |
| **Lock** | A node's whole envelope — its amount in every cell — while its children stay editable | "The East team's totals are signed off; rebalance inside it only." |
| **Floor** | A minimum for a leaf | "No territory below 50,000." |

When a pin changes a node, the difference has to go somewhere, or the
totals above it break. The nodes that take the difference are the
**absorbers**. By default they are the node's unpinned siblings; `absorb=`
widens that to the nearest ancestor with room, the whole pool, or a named
level. If nobody can absorb it, the library raises `PinConflictError` with
the cell, the pins involved and the shortfall, instead of guessing.

## Ledger

Every adjustment appends rows to the **ledger**: which node changed, from
what to what, whether the change was asked for (`user`) or a consequence
(`absorb`, `auto_parent`), and the reference of the request that caused
it. `bfr.ledger(frame)` returns it; `bfr.explain(before, after)` turns it
into one row per node and cause.

## Layer

A plan is built in **layers**, each derived from the one before:

```
targets → base (cascade) → adjusted (pins, locks) → uplifted → phased (months) → person
```

`verify` can check each layer against the one it came from.

## Roster, full-seat target, personal target

The **roster** (`Assignments`) says which person sits in which seat on
which territory between which dates, at what split. From it:

- A **full-seat target** is what a person would carry if they held the
  seat for the whole period at full productivity.
- A **personal target** is the full-seat target after **proration** (time
  actually in seat) and **ramp** (reduced expectation in the first months
  after a hire or transfer).

Territory money that no person carries — a vacant seat, a gap before a
start date — is not dropped. It is reported as **withheld**, with a
reason, so `territory total = assigned + withheld` always holds.
