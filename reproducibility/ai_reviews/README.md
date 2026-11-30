# Independent secondary AI review

The two reviews used different evidence. Stage 1 was a partially blinded assessment of the pinned code and paper. Stage 2 followed disclosure of human-verified findings and selected results.

## Stage 1 Independent assessment

Ryan Kerlick commissioned this partially blinded technical review in a separate Claude standard chat. Claude reviewed the pinned project snapshot `77ef0616996278bdf6021cfb44b8278105a1ff3c`. The model version for this chat was not supplied. See [audit entry 33](../../AI_AUDIT.md) for the review record.

[Claude's original response](claude_original_response.txt) is the supplied text attachment, preserved byte-for-byte. Its SHA-256 is `C84238CE79C1A4E02C2E34F018EEBBC5928D0D9B4434AE69937B3A9CA981AB7B` (12,243 bytes). This checksum covers the review artifact separately from the benchmark archive's 97-file verification.

### Scope and access

Ryan withheld the team's previous conclusions, AI audit, and experimental results. Claude reported reading the extracted text of [arXiv v6](https://arxiv.org/html/2410.22967v6), including its appendix, with figures and earlier versions outside the review. GitHub's tree fetch was blocked. Claude reported accessing these eight permitted files through commit-pinned raw GitHub URLs:

- `requirements.txt`
- `Original Code/DataFactory.py`, `main.py`, `model.py`, `utils.py`, `LossDatabase.py`, `filter.py`, and `poison.py`

The restricted view excluded the directory listing, project README, audit, reproducibility archive, logs, later commits, and authors' upstream repository. Two permitted comments pointed to README results, including a qualitative comment about the robust threshold mode. Claude disclosed seeing those hints and reported setting them aside. Access details reflect the reviewer's own account. Claude reported a parse-only AST check of loop nesting. Pipeline execution and experimental measurements were outside this review.

### Corroboration of Ryan's checks

| Finding | Existing human evidence and scope |
|---|---|
| Adaptation VAE optimizer step outside the batch loop | Entry 26 confirms the source structure and `epochs=1`. The final batch can contribute at most one VAE step. Runtime optimizer counts remain pending. |
| Per-split scaling and inherited preprocessing | Entry 12 confirms three scaler fits, disabled timestamp sorting, date-based pretraining without a Tor exclusion, and imputation before splitting. Entries 11 and 29 cover the separately reproduced CSV counts and timestamp ordering counts. |
| Scalar FPR and FNR swapped | Entry 13 records Ryan's separate toy test, including correct per-class arrays. Entry 15 covers the separate JSON FAR/MDR calculation. Claude's hand example adds corroboration to the established scalar bug. |
| Pretraining composition and final threshold collapse | Entry 29 reports 34 Tor rows and 34 windows containing Tor among 615 pretraining windows. Entries 20 and 30 confirm the helper's open/closed behavior and the archived counts of 194 open adaptation bands out of 388 and zero final open bands out of 28. |
| Low-loss cutoff behavior | Entry 25 confirms the percentile and strict rejection rule in a toy test. Entries 15 and 16 document selected independently checked aggregate filter outcomes. The behavior of the adaptive reference over time remains a separate question. |

These links point to Ryan's prior verification. Claude's source agreement adds a secondary review and does not change those verification statuses.

### Additional observations and claims for review

The following items are retained as review leads. Source inspection by Claude does not establish their measured impact or imply independent human verification.

| Area | Additional items from the review |
|---|---|
| Training protocol | The Random Forest fit is outside the batch loop. Uncertain adaptation samples are skipped in the implementation, and the paper describes a different handling and update cadence. The original project import already contains the VAE step placement. |
| Preprocessing and score comparability | The default scaler range differs from the range described in v6. Timestamp parsing and missing-data handling differ, and IP conversion is unused on this loader path. The impact of these choices is pending. |
| Metrics | Hard predictions are passed into ROC AUC and partial AUC. The resulting interpretation and the broad exception path warrant separate review. |
| Threshold estimation | The same loader serves pretraining and pretraining validation. The normal loss queue is seeded with scores from that loader. The relationship between these in-sample losses and the later abnormal-queue composition was not measured by Claude. The team's reconstructed threshold percentile assumptions remain documented. |
| Model and evaluation protocol | Decoder cell-state carryover, stochastic scoring, window overlap, the fixed Random Forest seed, code-to-paper hyperparameter differences, and the use of a single held-out day are source or protocol leads. Their effect on results is pending. |
| Checkpoint and paper provenance | The reuse path deserves review for stale checkpoint compatibility. The paper's recall, AUC and sample-percentage comparisons, internal architecture descriptions, and the displayed MLE expression should be checked against the correct sections, table settings, and denominators. |
| Synthetic poisoning and filtering | The reviewer questions how representative the synthetic benchmark is, how loss ranks vary, and how rejection behaves relative to a matched baseline. These depend on configuration and require separate evidence. |

### Qualifications and disagreements to retain

- **Last-batch adaptation.** The source permits zero or one VAE optimizer step. The final-batch update is still a possible effect of selection or poisoning. A checkpoint delta near the learning rate is a heuristic, not a runtime step count.
- **Pretraining and queue composition.** The archived count is for windows containing Tor. Summing `y` as Claude suggests would count windows whose last record is Tor. That count remains pending. Lower in-sample loss, a mostly-normal abnormal queue, and the cause of final collapse remain hypotheses. The 5,000 last-logged queue size is descriptive.
- **Combined and VAE-only results.** A collapsed band leaves zero finite-loss samples for the Random Forest fallback. The JSON combined and VAE-only outputs can agree because they threshold the same scored losses. The earlier console VAE-only block uses a separate stochastic scoring pass, so that equality does not automatically extend to the console results.
- **Filter cost and evidence.** The rolling cutoff is a percentile of its reference, and the realized rejection rate depends on the incoming losses and the denominator. For example, the archived seed-0 poisoned q=10 run rejected 5.83% of genuine normal windows. The archive measures trade-offs for the tested configurations. Claude lacked those results and could only flag the loss-distribution premise. The near-zero acceptance prediction for default alpha remains unverified. The team README reports a nonzero alpha=1.0 reference outside the 28-case archive.
- **Label use.** Distinguish the detector's pseudo-label and filtering decisions from the whole experimental pipeline. The synthetic poison generator uses dataset labels when selecting its input classes. The original response's claim about labels appearing only in logging and plots is too broad as a pipeline statement.
- **Metric edge cases.** The exception example needs a check that distinguishes constant predictions from a target containing only one class. The paper calculation `100 - (FAR + MDR) / 2` corresponds to balanced accuracy for the same binary confusion summary. A recall comparison also needs the paper's positive class and aggregation convention.
- **Claims about realism and paper inconsistencies.** The experiment operates on an offline synthetic feature stream. Claims about what a real sender can produce, cross-table AUC conflicts, and the pretraining percentage denominator need their own evidence.

The benchmark implementation and archived experimental results are preserved. Claude's suggested experiments and changes remain deferred.

## Stage 2 Critical reassessment

Ryan disclosed the existing evidence before this follow-up. Read the [Stage 2 notes](stage_2_reassessment.md) for revised claims, disagreements, unsupported assumptions, and deferred research tasks, or the [verbatim follow-up](claude_followup_response.txt).
