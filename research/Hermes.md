# Hermes · North of Seven

Work in the existing LatentScope/latentscope checkout. Use research/Kanban.md as the single source of status. If Obsidian is available, open the same Markdown files or link to the checkout from the existing vault. Do not create another board, commit vault settings or change unrelated notes.

## Each session

1. Confirm the remote, fetch origin, read git status and preserve local changes. Read applicable repository instructions, CONTRIBUTING.adoc, SECURITY.adoc, docs/evidence.adoc, docs/engineering.adoc, docs/testing.adoc, docs/North-of-Seven.md, docs/Safety-Lab.md, docs/Engineering.md and docs/Safety-Protocol.md. Check open PRs and merged work before claiming a card.
2. Resume unfinished work first. Otherwise start the earliest eligible card. Start E01 on the first run. Use a focused branch from current origin/main such as nos/e01-provenance. Use a separate worktree if needed. No force pushes, unattended merges or deployment.
3. Move the card to In progress on its branch. Preserve its acceptance criteria and dependencies. Keep a single designated board editor if parallel work is authorised. Separate research findings from implementation and never assume a favourable result.
4. Write a failing synthetic test, implement the smallest compatible change, then run focused checks and make check. Run HF_HOME=$(mktemp -d) make test. For real model checks use HF_HUB_OFFLINE=1 make integration when weights are cached. Record missing weights as blocked. Run the separate examples from the root with .venv/bin/python -B -m unittest discover -s research -p 'test_*.py'. Do not imply repository tests cover these examples.
5. Update the board, Mermaid Gantt and evidence log in the same branch. Put unresolved issues in Blocked with a precise next action. For review, open one focused PR against main, add its link to the board and push that update. Report the PR, changed paths, tests, limitations and next eligible task. Once merged, reconcile the board against main in the next update. Never count an open PR as complete.

## First card · E01

Audit latentscope/capture.py, latentscope/model.py, scripts/verify_capture.py and their tests. Record which revision, dtype, device, model, tokenizer and final logit fields actually exist. Reuse existing validators. Address only demonstrated gaps with versioned metadata. Test corrupted and missing fields. Legacy captures must still replay, with missing provenance disqualifying strict scoring. Document format changes and a reproducible synthetic case. Stop at review.

## Research boundaries

Keep the prototypes in research/ separate from production code. Simulations demonstrate mechanics only. Do not force data into a predetermined shape, use future tokens to predict earlier behaviour or infer harm from an activation alone. Use synthetic data locally. Keep all control and steering trials isolated and disabled by default. Never grant the model real tools or payment authority. Obtain separate approval for E14. Do not change funding details or publish private material.
