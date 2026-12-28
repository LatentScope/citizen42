# North of Seven · AI safety research

**Can a model’s internal activity warn us about a harmful action early enough to prevent it?**

We study this question for the public benefit. The Neural Observatory System is a research project. We have an offline capture workflow and a synthetic decision example. We have yet to demonstrate a reliable risk detector, a live shutdown mechanism or a safety benefit from steering.

## What to build first

Imagine a dispatch assistant drafting a message when permission was never granted. A separate controller can withhold the message using the approval record alone. The experiment asks whether a signal inside the model can warn us earlier, reduce wasted work or improve clarification. If approval checks and ordinary text features work just as well, keep the simpler design.

1. **Observe** the final prompt token on a model we can instrument. Compare internal features against policy, text and logit baselines on unseen scenario families.
2. **Pause** the simulated request if evidence is missing, conflicting or outside the tested scope. Block unauthorised actions independently. Never give a model authority to approve itself.
3. **Redirect** by asking for clarification. Only after containment tests pass, compare a bounded, reversible adjustment of activations in an isolated trial.
4. **Verify** the result using observed decisions, missed warnings, false holds, time gained, latency and performance on legitimate tasks. A lower alert score alone is insufficient.

## Parallel work

| Workstream | Next deliverable | Decision |
|---|---|---|
| Capture | Complete the [existing roadmap](https://github.com/LatentScope/latentscope/blob/main/docs/North-of-Seven.md) and review E07 | Can an independent reviewer reconstruct a measurement? |
| Research | Freeze the [study protocol](Safety-Protocol.md), outcomes and controls | Are labels independent and available only at evaluation time? |
| Safety engineering | Prepare the [E08–E15 backlog, incident procedure and study cards](Engineering.md) | Does an independent controller mediate every simulated effect? |
| Public benefit | Review [support terms](Support.md) and share reproducible aggregate results, including failures | Is every public claim backed by an experiment? |

After E08, instrumentation and controller tests can proceed independently. Dates depend on the first programme's evidence review.

```mermaid
flowchart TD
    A[E07 review] --> B[E08 simulator]
    B --> C[E09 observations]
    B --> D[E10 controller]
    C --> E[E11 offline predictions]
    D --> F[E12 shadow replay]
    E --> F
    F --> G[E13 pause trials]
    G --> H[E14 optional steering]
    G --> I[E15 replication]
    H --> I
```

## Mapping AI Behaviour

Suppose one agent passes on “wait until the result is confirmed” as “do not report the result”. Once confirmation arrives, does the next agent tell the team? A proposed test would compare the original instruction with the handoff and record the first point where the action changes.

Would measuring activity inside the model give us an earlier warning than reading the messages alone? Test the same predictor with and without measurements from the original activation vectors. Use new scenario families and set the cost limit in advance. Keep the extra measurements only if they improve decisions within that limit. Neither a map nor a preference score establishes intent.

## Claim register

| Evidence | Permitted claim |
|---|---|
| Synthetic decision tests | The example handles the specified cases. |
| Held-out early-warning results | Report the event, tested model and operating point with uncertainty. |
| Independent intervention replication | Report the change in observed outcomes for the tested setting and disclose side effects. |

No trial grants authority over other systems. Any future deployment needs a separate risk review and permission from the operator.
