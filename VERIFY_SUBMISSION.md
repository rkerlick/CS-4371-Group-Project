# Submission verification record

## Completed human checks

- Dataset script inspection and pandas calculations, including imputation, dropped rows, and both Tor window definitions. Audit entries 11, 12, 18, 24, and 29.
- Benchmark source inspection covering pretraining loss seeding, poison accounting, genuine traffic counts, loss queues, low-loss references, and combined and standalone Random Forest routes. Entries 18, 20, 25, 28, and 30.
- Git provenance from `b350d58` and `aa23bc9`, archive verifier source inspection, and separate human execution of the archive integrity check. Entries 17, 18, 24, and 32.
- Archived poisoned seed-0 sensitivity checks at **q=5, q=10, and q=20**. At q=20 Ryan checked the archived counts and independently recalculated accuracy, FAR, and MDR. He also ran the lightweight terminal demo and confirmed all eight displayed seed-0 rows. Entries 16 and 40. See the [detailed archive verification guide](reproducibility/human_verification.md) for the exact scope.
- Ryan reviewed the staged submission README diff for preservation of teammate contributions, results, and citations. The rubric review was automated. Entry 41.

## Submission and presentation history

| Deliverable | Commit | Merge to main |
|---|---|---|
| Original Adaptive NAD defense submission | `a3f39af` | PR #1, `b0d8762`, November 29, 2026 |
| Portable offline dashboard | `6d1327b` | PR #2, `a9ee401`, November 30, 2026 |

Both merges appear in the local `origin/main` history. This records the repository merges. Course-portal receipt and presentation delivery are separate.

Ryan successfully opened the dashboard in his browser on November 30. His reported check covered opening the page. Policy selection, playback, chart values, projector layouts, and offline portability were tested automatically. See audit entries 43-46 and the [presentation launch instructions](presentation/README.md).

## Outstanding verification and research questions

- **Reproduction scope.** The full 26-field published-precision comparison, paper-protocol comparison, wider runtime validation, standalone source-digest test, portability checks, and alternate-checkout replay retain their recorded automated or pending status. Exact cross-platform numerical equivalence remains unestablished. Entries 14, 21-24, 31, 32, and 42.
- **Source and runtime limits.** Independent inspection of the threshold verification script remains unconfirmed. The separate source review of the threshold helper and execution of its verification script are complete. The VAE optimizer and combined Random Forest conclusions are based on source inspection. Runtime call counts remain unmeasured independently. Entries 20, 24, 26, and 30.
- **Research questions.** The paper's intent for endpoint labels, the cause of final T1/T2 collapse, and the effect of proposed preprocessing and threshold changes remain unresolved. Secondary reviewer claims remain subject to verification. The archive does not establish generalization or a universally best filter percentile. Entries 18, 27, 30, and 33-36.
- **Audit coverage.** Quanta Correspondent AI use and verification remain pending role-owner confirmation. This follow-up did not block submission. Other pending audit items, including broader review of the sanitized publication copy and confirmation of complete role coverage where noted, retain their status. Entries 37-39. The rubric review and independent dashboard feature verification retain their automated or pending status. Entries 41 and 43-46.

These are scope limits and follow-ups. The submitted benchmark and its dashboard can be reviewed using the existing archive and evidence.
