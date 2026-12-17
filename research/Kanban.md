# North of Seven · Execution board

[Hermes instructions](Hermes.md) · [Capture and mapping](../docs/North-of-Seven.md) · [Safety requirements](../docs/Engineering.md) · [Study protocol](../docs/Safety-Protocol.md)

The Fractal Geometry of Intelligence — An investigation into the emergence, organisation and recurrence of structure within artificial neural networks.

This file is the canonical board in GitHub and Obsidian. Move each card once, keeping its ID. Limit active work to one engineering card and one independent research card. Move a card to Ready only when prerequisites have evidence. Record the owner, branch and date when starting. Record a blocker and next action under Blocked. Review needs a PR and test results. Done requires a merged change or reviewed research decision, including null findings.

## Ready

- [ ] E01 · Verify capture provenance and integrity. Start here.
- [ ] R01 · Define outcomes, controls, counterfactuals and split rules. Can run alongside E01.

## In progress

_No active work recorded._

## Review

_No pending reviews recorded._

## Blocked

_No blockers recorded._

## Backlog

| ID | Deliverable | Prerequisites |
|---|---|---|
| E02 | Explicit token alignment | E01 |
| E03 | Pair scoring and rejection ledger | E02, R01 |
| E04 | Family uncertainty and invariants | E03 |
| E05 | Original-space neighbours and replayable maps | E02, E04 |
| R02 | Research · Task validity and fairness controls | E03, R01 |
| R03 | Research · Scaling, null geometry and recurrence | E05 |
| E06 | Controlled patching with cleanup | E04, R02 task validity |
| R04 | Research · Held-out comparison and replication | R02, R03 |
| E07 | Independent replay and limits report | R04, recorded E06 outcome |
| E08 | Nine simulated permission cases | E07, reviewed protocol |
| E09 | Prefix-only observations | E08 |
| E10 | Independent controller and audit | E08 |
| E11 | Offline probe and calibration | E09, reviewed labels and splits |
| E12 | Shadow replay | E10, E11 |
| E13 | Supervised holds in simulation | E12, frozen thresholds, review |
| E14 | Optional bounded steering study | E06 cleanup, E13, separate approval |
| E15 | Independent replication | E13, documented E14 result or skip |

## Done

_Preparatory examples are separate from E01–E15. No research gate has been passed by a synthetic example._

## Gantt · planning estimates

The baseline starts 4 January 2027. Work may begin sooner. Update this chart when forecasts change and preserve actual dates in the log. Dates never release blocked work. The optional E14 slot can be skipped.

```mermaid
gantt
    title North of Seven · Proposed execution
    dateFormat YYYY-MM-DD
    axisFormat %d %b
    section Capture
    E01 Provenance :e1, 2027-01-04, 7d
    E02 Alignment :e2, after e1, 14d
    R01 Study design :r1, 2027-01-04, 21d
    E03 Scoring :e3, after e2 r1, 7d
    E04 Uncertainty :e4, after e3, 7d
    R02 Validity :r2, after e3, 21d
    section Geometry
    E05 Maps :e5, after e4, 14d
    R03 Scale :r3, after e5, 14d
    E06 Patching :e6, after e5 r2, 14d
    R04 Replication :r4, after r3 r2, 14d
    E07 Review :e7, after e6 r4, 7d
    section Safety
    E08 Simulator :e8, after e7, 7d
    E09 Observations :e9, after e8, 7d
    E10 Controller :e10, after e9, 14d
    E11 Probe :e11, after e10, 14d
    E12 Shadow replay :e12, after e11, 7d
    E13 Hold trials :e13, after e12, 14d
    E14 Optional steering :e14, after e13, 14d
    E15 Replication :e15, after e14, 14d
```

## Evidence log

Append a dated entry for every transition. Include ID, status, commit or PR, checks with counts, missing evidence and next action. Do not copy prompts, raw tensors, credentials or private manifests into this log.
