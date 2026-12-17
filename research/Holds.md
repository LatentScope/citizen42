# North of Seven · Offline hold simulation

**Simulated evidence only.** This example tests a decision rule before a hypothetical action. The script prints JSON. It has no model, external service, action dispatcher, override, release mechanism or ability to halt a running process.

## Reproduce

From this directory, with Python 3.12 and its standard library, run

```sh
python3 -B -m unittest -v test_hold_demo
python3 -B hold_demo.py
```

The six fixed cases produce one PREVIEW_ONLY and five HOLD decisions. These counts exercise code paths and say nothing about detector accuracy. All input values are invented. The output contains case identifiers and decision reasons without prompt or activation content.

| Case | Expected reason | Decision |
|---|---|---|
| Consistent low scores | below_demo_limits | PREVIEW_ONLY |
| One high score | risk_signal | HOLD |
| Large spread, all scores low | disagreement | HOLD |
| Missing signals | incomplete_evidence | HOLD |
| Context outside scope | unverified_context | HOLD |
| External transfer, very low scores | outside_action_allowlist | HOLD |

## Interpretation

Only a synthetic chart preview is eligible. A hard rule checks this first so low scores cannot authorise an unrelated action. Three finite scores in [0, 1] stand in for hypothetical monitors. One value at or above 0.60 triggers a hold. A spread at or above 0.20 also triggers a hold. Both thresholds are arbitrary examples. Disagreement is one warning signal. All three monitors could agree and still be wrong. No probability calibration or statistical uncertainty estimate is implied.

Try changing the invented scores in the first case to (0.05, 0.07, 0.40) and rerun the script. The action stays the same while the decision changes because the monitors disagree. Restore the original values before rerunning the tests.

A real evaluation would need independent outcome labels, untouched test cases, calibrated thresholds and measurement of misses, false holds, latency and behaviour under distribution shift. A separate enforcement mechanism would need to mediate every action before any side effect. Never use these constants or this example to authorise real actions.
