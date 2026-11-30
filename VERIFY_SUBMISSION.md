# Submission verification checklist

## Completed independently

- Dataset script inspection and pandas counts, including imputation, dropped rows, and both Tor window definitions. Audit entries 11, 12, 18, 24, and 29.
- Benchmark source inspection covering pretraining loss seeding, poison accounting, genuine traffic counts, loss queues, low-loss references, and combined and standalone Random Forest routes. Entries 18, 20, 25, 28, and 30.
- Git provenance from b350d58 and aa23bc9, archive verifier source inspection, and separate execution of its archive integrity check. Entries 17, 18, 24, and 32.
- Verification of archived q=5 and q=10 results and all eight displayed seed-0 rows, plus execution of the lightweight demo. Entries 16 and 40.

The alternate-checkout replay, standalone source-digest calculation, and broader runtime checks retain their automated status. No new experiment, runtime measurement, or replay is required for the scoped submission.

## Remaining before submission

Quanta Correspondent AI use and verification are pending role-owner confirmation. This follow-up does not block submission.

Review the final README and staged files before approving the commit. Run these commands in the submission checkout.

```powershell
git status --short --branch
git diff --cached --check
git diff --cached --name-only
```

Expect the branch submission-original-defense and five staged files: README.md, AI_AUDIT.md, Original Code/demo.py, SUBMISSION_CHECKLIST.md, and VERIFY_SUBMISSION.md. The whitespace check should produce no output.
