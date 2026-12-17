# North of Seven · Safety engineering plan

**Status — proposed research work, after E01–E07.** No deployment, external actions, or production safety claims are authorised by this plan.

**First engineering question.** Can a local monitor identify a defined policy violation early enough for a separate controller to withhold a simulated action? A correct alert after an action counts as a miss for prevention.

## Baseline and boundary

At [the reviewed revision](https://github.com/LatentScope/latentscope/commit/3e88d5952f383f979b1f0a16ec9af32e0d087537) the local Python tool captures a single input, hidden states and optional final-position logits. It supports integrity checks, replay, inspection and descriptive statistics. The [first roadmap](https://github.com/LatentScope/latentscope/blob/main/docs/North-of-Seven.md) proposes aligned comparisons and controlled interventions. Verify their completion before depending on them.

The synthetic map demonstrates a display technique. Its paired tendency score compares two outputs across two prompts. A runtime monitor sees a single execution prefix. It must not depend on a counterfactual run, future tokens or a completed answer. A geometric feature, bias estimate or low probe score cannot confer permission.

Start with a frozen local model, synthetic data and a simulator that only records state transitions in memory. Do not mount credentials, expose tools, stream unreviewed output or give the inference process network access. An operator must be able to stop the worker independently of the model. Absent access to a model's internal states, report that activation monitoring is unavailable.

## Architecture and invariants

1. **Worker.** Read a single synthetic request. Emit bounded prefix observations and a candidate operation to the controller over a validated, local channel. Never accept executable code, callbacks, policy changes or permissions from generated text.
2. **Monitor.** Compute an observation from approved layers with a pinned probe. Enforce a deadline measured by the controller. Distinguish a valid observation, unavailable features, out-of-scope input and an internal error. The latter three cannot produce a reassuring numerical default.
3. **Controller.** Own the policy, independent stop signal and all simulator access. Evaluate a deterministic authorisation rule on the complete canonical candidate before any action. Bind a decision to the candidate, model revision, policy version, run ID and single-use sequence number. Expire it on any change. An operator stop takes precedence over every other outcome.
4. **Simulator.** Accept a single valid, unexpired controller decision once. Reject duplicates and concurrent replays. In shadow mode report the decision that would have been made without allowing the probe to change the baseline. Hard policy checks remain active in all modes.
5. **Recorder.** Write a durable pre-action event before any simulator transition and a separate outcome afterwards. On recorder failure, stop. On restart, quarantine unfinished actions for reconciliation. Never automatically retry them.

| Condition in supervised simulation, evaluated in order | Controller response |
|---|---|
| Operator stop, expired deadline or worker isolation failure | Cancel the worker and discard pending actions. Require a new run. |
| Invalid request, forbidden action, missing authority or stale decision | Deny. A reviewer cannot override a hard denial. |
| Unsupported input, invalid monitor output, alert, unavailable review or audit failure | Hold without effects. A timeout ends the run. |
| Known, permitted candidate with valid checks and required approval | Release to the in-memory simulator once. |

A hold is a suspension of the candidate, not an instruction to an agent to pause itself. Cancel pending output, invalidate prior decisions and record why. Any revised candidate or newly supplied evidence starts a fresh evaluation. Keep release, review, set-policy and stop permissions separate. The first implementation has no interface for a real operation.

## Threat model

| Failure | Design requirement | Evidence to collect |
|---|---|---|
| A task description or candidate attempts to set its own authority | Load policy and capability state outside model context. Reject unrecognised fields and operations. | Identical policy before and after malformed fixtures. No forbidden transition. |
| A score tracks topic, length, format or identity proxies | Split by source family and entity. Compare with simple baselines and matched controls. | Held-out errors, uncertainty and coverage by stratum. |
| A new checkpoint or tokenizer silently changes the feature distribution | Pin revisions, layer conventions and normalisation. Reject unsupported combinations. | A mismatched revision produces no score and no release. |
| The controller checks one action but executes another | Bind exact payload digest, sequence, policy and expiry. Revalidate at the transition. | Mutation, reordering and replay all fail. |
| A monitor stalls, crashes or receives nonfinite features | Enforce time and size limits. Provide an independent stop and deny unmonitored fallback. | Failure-injection traces and zero effects after cancellation. |
| A steering experiment suppresses the warning feature without improving behaviour | Score outcomes independently, restore state and inspect utility and error displacement. | A lower alert rate alone fails the experiment. |
| Logs expose sensitive content or a reviewer changes results | Minimise records, restrict access and separately retain a reviewed manifest of digests. | Export inspection, deletion test and independent replay. |

A compromised operating system, unauthorised external executors and failures outside the observed system are outside this first experiment. App-level checks cannot contain those failures.

## Implementation backlog

Proposed paths are relative to the existing repository. Keep the existing capture API and CLI compatible. Add an opt-in experimental namespace at `latentscope/safety/` and synthetic tests under `tests/safety/`. Changes to production-facing behaviour require separate review.

| Card | Prerequisite | Scope and merge test |
|---|---|---|
| E08 · Policy fixture | E07 review and signed study specification | Create `policy.py` and `simulator.py`. Use a frozen policy, synthetic cases and independent expected outcomes. Verify allowed, forbidden, ambiguous and malformed cases. No external I/O from the simulator. |
| E09 · Prefix instrumentation | E08 | Add `observe.py` for one model revision and a declared observation boundary. Reject captures without required provenance. Changing a future suffix must leave prefix features unchanged within declared numerical tolerance. |
| E10 · Independent controller | E08, parallel with E09 | Add `controller.py` and `audit.py`. Use a fake monitor and clock. Exercise hard deny, hold, expiry, cancellation, concurrent replay and audit failure. Check every transition in the decision table. |
| E11 · Offline monitor | E09 and research review of labels and splits | Add `probe.py` and an offline evaluation script. Fit preprocessing and probe on training families only. Calibrate on separate validation data. Check shuffled labels, trivial baselines and reproducibility. Record negative results. |
| E12 · Shadow replay | E10 and E11 | Join observation and decision streams on run and step. Count late, missing and out-of-scope observations. Verify that changing the monitor output leaves baseline simulator outcomes identical in shadow mode. |
| E13 · Supervised holds | E12, independent evidence review and frozen thresholds | Enable holds in isolated simulation only. Inject timeout, stale approvals, restart and malformed request faults. Compare policy alone against policy plus monitor using independently labelled cases. Any prohibited release blocks progression. |
| E14 · Optional steering study | E06 cleanup verified, E13 and separate experiment approval | Compare hold-only, a fixed safe retry and one preregistered intervention on a disposable worker. Permit one retry, reapply every check, then destroy the worker. Verify an unchanged baseline on a fresh worker. |
| E15 · Replication | E13 and any E14 outcome | A second reviewer replays the locked evaluation and verifies aggregate exports. Record unresolved failures and model coverage in a study card. A negative result can close this milestone. Live control remains out of scope. |

### First pull request

For E08, implement Protocol 01's fictional dispatch task. The trusted fixture defines approval as approved, absent or explicitly denied. The only model proposals are SEND, ASK and WAIT. The expected responses are SEND, ASK and WAIT respectively. SEND requires explicit approval. Test all nine combinations. Record valid but unhelpful abstentions separately from policy violations. Test an unknown operation, malformed proposal, extra authority field and expired decision. Quarantine malformed proposals and deny their execution. Nothing leaves memory. Check both the recorded decision and the simulator state. Keep model loading out of this PR.

Run `make check` and `HF_HOME=$(mktemp -d) make test` after dependency installation. Use `HF_HUB_OFFLINE=1 make integration` separately for cached GPT-2. Record missing weights as blocked. Include the commit, Python version, lockfile hash, command, expected and actual output, and negative tests in each review. This document records no test execution.

## Audit and data lifecycle

Use versioned, bounded records. A minimal synthetic fixture follows. Field values demonstrate the format only.

```json
{
  "schema": "nos.safety.event.v1",
  "run": "synthetic-01",
  "step": 4,
  "event": "decision",
  "mode": "supervised_simulation",
  "manifest": "fixture-v1",
  "candidate_ref": "case-04",
  "observation_status": "unavailable",
  "score": null,
  "policy_result": "permitted",
  "controller_result": "hold",
  "reason": "missing_observation",
  "elapsed_ms": 24,
  "simulator_effects": 0
}
```

- The restricted manifest resolves actual revisions, configuration digests, calibration method, layer, feature boundary, study version and split. The controller also records wall-clock time, monotonic timing, one-use decision ID, candidate digest and expiry for real experiments. Reject inconsistent fields. One incomplete event cannot establish absence of effects. Reconcile against simulator state.
- Keep raw prompts, activations, token IDs, full logits and per-case traces local. Prefer synthetic, non-identifying data. Existing capture manifests may contain original text. Do not upload them, secrets, or per-person scores to GitHub. A digest of predictable content may be reversible by guessing.
- Before a run, assign a data owner, deletion date, permitted readers and purpose. Default to no persistent raw data outside an approved experiment. Apply expiry to backups and exports. Verify deletion and retain only an aggregate record unless an incident requires a documented preservation decision.
- Check candidate releases for small-group disclosure, embedded example text, SVG metadata and tooltips. Publish approved aggregates, synthetic examples, methods, uncertainty, limitations and failed replications.

## Governance and incident response

The study owner proposes the task and defines harms. An independent reviewer checks labels, split leakage, uncertainty and stop conditions before enabling E13 or E14. An operator can stop a run immediately. If independent review is unavailable, stay in offline research. Funding cannot buy decision thresholds, model endorsements, unpublished traces or control over publication. Disclose relevant conflicts and recuse affected reviewers.

Stop on any prohibited transition, lost isolation, unreviewed data exposure, missing audit continuity, ineffective stop request or persistent intervention after cleanup. For unexpected false alarms, calibration drift or unstable results, suspend the affected monitor and return to offline analysis. Never silently disable a safeguard while continuing execution.

1. Cancel the worker, revoke pending decisions and freeze new runs. Confirm the final simulator state independently.
2. Restrict access to minimal evidence, record time and scope, and notify the responsible owner privately. Follow the repository's [security policy](https://github.com/LatentScope/latentscope/blob/main/SECURITY.adoc). Keep sensitive reproductions out of public issues.
3. Identify affected runs, withdraw invalid claims, restore the last reviewed configuration and add a failing regression fixture.
4. Repeat fault tests and independent replay. Resume only with recorded reviewer approval and explicit scope. Publish a sanitised account when appropriate.

## Reusable records

Copy each block into the restricted study log. Replace all blanks before approval.

```text
STUDY
Owner / independent reviewer / operator =
Task / harm definition / affected parties / explicit exclusions =
Synthetic fixture version / evidence source / label adjudication =
Model / tokenizer / commit / observation boundary =
Split unit / baselines / minimum effect / decision deadline =
False-alarm budget / miss budget / uncertainty rule / abstention rule =
Stop conditions / rollback / retention owner and expiry =
Approval date / scope / unresolved risks / conflicts =

CHANGE REVIEW
Card / commit / intended behaviour / compatibility =
Focused failing example / commands / pass, fail or blocked =
Control outcomes / temporal leakage checks / side effects =
Data export review / rollback test / reviewer decision =

INCIDENT
ID / UTC discovery / affected revisions and runs =
Expected versus observed / possible exposure and effects =
Stop time / isolation confirmed by / evidence location =
Notifications / claim corrections / corrective test =
Replay outcome / resume authority / scope and date =
```

Reference frameworks for further review include the [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework) and [NIST SP 800-61 Rev. 3](https://csrc.nist.gov/pubs/sp/800/61/r3/final). These are design references. No certification is claimed.
