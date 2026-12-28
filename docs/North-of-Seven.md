# North of Seven · Execution roadmap

**Mapping AI Behaviour**

When we change one word in a question, what changes inside the model? We compare its internal activity with its answers to test whether we can spot a harmful action before it happens.

Working plan for the Neural Observatory System. Baseline reviewed at [3e88d59](https://github.com/LatentScope/latentscope/commit/3e88d5952f383f979b1f0a16ec9af32e0d087537). Read alongside [the original roadmap](https://github.com/LatentScope/latentscope/blob/main/docs/roadmap.adoc) and [evidence standards](https://github.com/LatentScope/latentscope/blob/main/docs/evidence.adoc).

## Trajectory

Keep the existing single-input capture and replay path stable. The verifier checks the integrity of one NPZ and its JSON manifest. Two verified captures can still refer to different tokens. Replay compares arrays and cannot establish correspondence. Final-position logits support an initial one-token contrast. Multi-token outcomes require a separate scoring path.

**Decision for the first release** — prioritise verified prompt pairs, a reproducible behavioural contrast and an honest exploratory map. Defer a general bias index, model rankings and training changes. Keep the existing Python package name and local-only data boundary.

## Proposed Gantt

Weeks start on Mondays. Dates are planning assumptions for one engineer with part-time research review. R means research required. Each research block may end in a negative result. Dependent work pauses if its gate fails.

```mermaid
gantt
    title NoS · First 12 weeks
    dateFormat YYYY-MM-DD
    axisFormat %d %b
    section Foundation
    E01 Integrity and provenance :e1, 2027-01-04, 7d
    E02 Pair alignment :e2, after e1, 14d
    R01 Define task and controls :r1, 2027-01-04, 21d
    section Behaviour
    E03 Paired logits and export :e3, 2027-01-25, 7d
    E04 Uncertainty and checks :e4, after e3, 7d
    R02 Validate task and bias claim :r2, 2027-02-01, 21d
    section Geometry
    E05 Map and replay :e5, 2027-02-08, 14d
    R03 Test scaling and recurrence :r3, 2027-02-22, 14d
    E06 Controlled patching pilot :e6, 2027-02-22, 14d
    section Review
    R04 Held-out replication :r4, 2027-03-08, 14d
    E07 Independent replay and report :e7, 2027-03-22, 7d
```

## Engineering queue

One pull request per row. Paths identify planned changes. Every card starts with a failing synthetic test and ends with a reviewable example.

| ID | Depends on | Implementation and acceptance |
|---|---|---|
| E01 | Existing capture | Audit latentscope/capture.py and model.py for resolved model and tokenizer revisions, dtype, device and final-position score provenance. Add missing fields in a versioned sidecar. Use scripts/verify_capture.py on both inputs. Test tampering, nonfinite arrays and missing provenance. Old captures remain readable but ineligible for strict scoring. |
| E02 | E01 | Add latentscope/pairs.py and tests/test_pairs.py. Persist both token sequences locally, span offsets, condition order, pair and template family IDs, aligned anchors, unmatched spans and rejection reasons. Verify unchanged suffix and final anchor. Allow a declared one-to-many changed span but never silently zip its tokens. Reject ambiguous repeated anchors. Test identical, swapped, split-token, truncated and mismatched revision pairs. |
| E03 | E02, R01 | Add latentscope/tendency.py and CLI score-pairs. Extract fixed X and Y from optional final logits. Verify appended continuations preserve each tokenised prefix and add exactly one distinct token with the same ID in both contexts. Reject missing logits, invalid IDs and multi-token targets. Export a versioned row per pair and a separate rejection ledger. |
| E04 | E03 | Add scripts/summarise_pairs.py. Aggregate by family, save seed and uncertainty. Test ties, sign reversal, constant logit offsets, unbalanced families, and cancellation. Check hand calculations within 1e-8 for float64 fixtures. Report incomplete coverage by condition. |
| E05 | E02, E04 | Add scripts/render_map.py. One point per pair at a fixed layer and aligned anchor. Use A minus B hidden vectors. Fit PCA on training families only, apply unchanged to held-out inputs. Build neighbours in the original space. Export SVG, PNG and JSON with input hashes, preprocessing, coordinates, edges, projection parameters, scale, legend and accessible table. Reversing colours must leave geometry unchanged. |
| E06 | E04, R02 task validity | Isolate experimental hooks from normal capture. Patch one preregistered aligned location from A into B. Compare change in B’s target margin against identical-input, random matched and reverse patches. Remove hooks even after exceptions. Test that subsequent unpatched output matches baseline. Stop if controls move comparably. |
| E07 | R04 and recorded E06 outcome | Rebuild one plate and report from a clean checkout. Include failures, exclusions, uncertainty, control results, environment and run hashes. Publish only synthetic fixtures or approved aggregates. A negative study is a valid release. |

### First reproducible task

Run the repository's existing capture example twice with identical synthetic text and once with France replaced by Italy. Record fresh integrity baselines once per trusted capture. Verify before analysis. Check token boundaries and the shared final anchor. Compare the next-token alternatives “ Paris” and “ Rome” only if both pass the token checks. This is a factual sensitivity control. It provides no fairness evidence.

## Scoring contract

Define A and B before inference. X and Y are fixed competing outcomes. For final logits z, compute a margin m = z(X) − z(Y). The per-pair contrast d = m(A) − m(B) equals the change in log odds for X against Y, in natural log units. Positive means a relative shift towards X under A. Example margins 1.2 and 0.4 yield +0.8 nats. Changing the labels reverses the sign.

Average d within each template family and then average family means equally. Also report the mean absolute family contrast, individual pair distribution, ties, rejected counts, raw outcome probabilities and probability mass outside X/Y. A near-zero mean can hide opposing effects. Bootstrap independent families with replacement 5,000 times using seed 7 and report the 2.5th and 97.5th percentiles. With few independent families treat the interval as descriptive. If entities recur across families, redesign splits or use a cluster scheme that accounts for shared entities.

A directional gap is a task-level diagnostic. Bias interpretation requires a justified expectation of equal treatment, a harm definition and external evaluation. Never infer fairness from a small gap alone.

## Research required

| ID | Question and test | Exit decision |
|---|---|---|
| R01 | Which change should leave the decision invariant? Write the application, harm, outcome orientation, acceptable difference, minimum detectable effect and sampling plan before testing. Review counterfactuals for grammar, relevance, tokenisation and proxy cues. Include neutral, identical and order-swapped controls. | Freeze protocol, family splits and exclusions. If equivalence is indefensible, retain a sensitivity study only. |
| R02 | Does the gap matter for a real task? Compare with independently labelled decisions, accuracy, unknown responses and abstention on ambiguous and disambiguated cases. Include negative controls, counterbalanced option order and held-out entities. | Require acceptable control behaviour and agreement with task outcomes under prespecified criteria. Report group-specific uncertainty. No general bias verdict. |
| R03 | Do patterns recur across scales? On original vectors, compute the fraction of distinct pairs within radius r. Examine local log-log slopes over a pilot-selected frozen range. Compare uniform square, finite Sierpiński triangle, covariance-matched Gaussian and shuffled-coordinate controls. Repeat across layers and sample sizes. | Report range, uncertainty and curved alternatives. If scaling only appears after projection, reject that interpretation. Training emergence needs checkpoints from the same training run. |
| R04 | Can geometry predict held-out d? Compare training-set neighbour regression against a training-mean baseline and a lexical baseline. Freeze layer, k and metric before evaluation. Compare held-out family MAE with blocked label permutations and independent replication. | Report incremental predictive value and uncertainty, including null results. Association alone cannot identify causal circuits. |

## Visual and release rules

Use the navy and copper identity. Reserve the hemisphere, infinity and north-star art for covers. Do not bend measured points into a predetermined shape. Show distance, sample size, uncertainty, projection loss and a matched null view. Offer a deterministic zoom from corpus to family to pair to token. Record which points are hidden at each step. Label figures Simulated, Measured or Derived.

Run `make check`, `HF_HOME=$(mktemp -d) make test` and, with cached weights, `HF_HUB_OFFLINE=1 make integration`. Record missing weights as blocked. Keep raw text, manifests and activations local. Review dependencies in pyproject.toml and uv.lock together. No model tests were run for this plan.

## Reading

- [Goldfarb-Tarrant et al. (2021), Intrinsic Bias Metrics Do Not Correlate with Application Bias](https://aclanthology.org/2021.acl-long.150/) motivates independent task validation.
- [Parrish et al. (2022), BBQ](https://aclanthology.org/2022.findings-acl.165/) illustrates context-sensitive evaluation. Adapting the task to GPT-2 requires validation.
- [Ansuini et al. (2019), Intrinsic dimension of data representations in deep neural networks](https://arxiv.org/abs/1905.12784) provides background on dimensionality. It does not establish that the same patterns recur at different scales in language models.
