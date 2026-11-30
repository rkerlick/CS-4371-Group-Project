# Adaptive NAD benchmark reproduction

This directory preserves 28 clean and poisoned comparisons from the Windows CPU benchmark at commit `77ef0616996278bdf6021cfb44b8278105a1ff3c`, plus three checkpoint preparation runs. The comparisons cover the seed-0 percentile and defense sweeps, adaptation seeds 1 and 2 on the seed-0 checkpoint, and fresh seed-1 and seed-2 pretraining followed by paired adaptation.

| File | Contents |
|---|---|
| [summary.csv](summary.csv) | The 28 comparisons, including counts, rates, test outcomes, and artifact paths |
| [paired_effects.csv](paired_effects.csv) | Poisoned minus clean differences within each matched pair |
| [manifest.json](manifest.json) | Replay arguments, benchmark and dataset hashes, dependency versions, and checkpoint hashes |
| [raw](raw) and [run_logs](run_logs) | Original JSON bytes and console log text, including checkpoint preparation |
| [figures](figures) and [hypotheses.md](hypotheses.md) | Seed-0 sensitivity figure and the researcher-authored hypotheses |
| [provenance](provenance) and [scripts/historical](scripts/historical) | Sanitized historical manifests and receipts, environment freeze, and historical scripts |
| [ai_reviews](ai_reviews/README.md) | Two stages of secondary AI review, verbatim responses, and evidence boundaries |

## Sanitized publication copy

The distributed console logs and historical provenance JSON replace absolute checkout and user-profile prefixes with `<REPO_ROOT>` and `<USER_HOME>`. This affects 31 logs and 28 provenance files. Historical command arguments and recorded environments remain evidence of the run. Use the replay instructions below for executable commands.

Five seed-0 PowerShell logs were transcoded from UTF-16 to UTF-8 in the archive. The active manifest hashes the distributed files. The `log_sha256` fields in the published receipts and the historical sensitivity manifest refer to the corresponding sanitized console logs. Exact original archive bytes, original console logs, and their SHA-256 values are held in a private local evidence backup. The raw experimental JSON, result values, seed assignments, academic attribution, and source, dataset, and checkpoint digests are preserved.

## Verify archived results

From the repository root, run the following in any shell with Python 3.11 or newer. This checks archive hashes and rederives the summary metrics from the raw results using the standard library.

```text
python -B reproducibility/scripts/reproduce.py verify
```

The [human verification checklist](human_verification.md) gives targeted commands, expected results, and source lines for the audit entries.

For a manual check, open the [poisoned q=20 result](raw/nad_seed0_s0_lowloss_q20_poisoned.json). Add the per-batch `poison_labeled_normal`, `real_attack_labeled_normal`, and `filter_rejected_real_normal` fields. The sums should be 5,526, 53, and 11,437. Divide 11,437 by 91,981 for the genuine normal rejection rate. From `test.combined`, FAR is `fp / (fp + tn)` and MDR is `fn / (fn + tp)` with Tor as the positive class.

## Replay on Windows

The recorded replay environment is Windows x64 with native CPython 3.11.9 and four CPU threads. Run these commands from the repository root in PowerShell. Point `python` at native CPython 3.11 before creating the virtual environment. Use a clean environment and install the recorded versions, including the pinned pip version. If the default `python` is MSYS2, use the path to the native interpreter for the first command.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\reproducibility\provenance\pip-freeze.txt
.\.venv\Scripts\python.exe .\reproducibility\scripts\reproduce.py run --case nad_seed0_s0_lowloss_q20_poisoned
```

Omit `--case` to run the full matrix. Repeat the option to select several cases. Case names appear in [manifest.json](manifest.json). Each invocation creates an ignored working directory under `Original Code/logs`, uses the repository dataset, and regenerates the selected checkpoint seeds. The optional `--checkpoint-dir` argument accepts locally retained files named `seed_0.pth`, `seed_1.pth`, and `seed_2.pth`. The script checks the expected hashes before using them. The original `Original Code/pretrained.pth` is outside the replay workspace.

The script checks the archived source and dataset hashes. An LF checkout and a CRLF checkout are both accepted when the only difference is line endings. If the benchmark code changes, use a checkout of the recorded commit as the replay source. The replay script can live in a separate checkout. From the repository root with the environment above, use a new worktree path.

```powershell
git worktree add --detach ..\adaptive-nad-archived 77ef0616996278bdf6021cfb44b8278105a1ff3c
.\.venv\Scripts\python.exe .\reproducibility\scripts\reproduce.py run --repo ..\adaptive-nad-archived --case nad_seed0_s0_lowloss_q20_poisoned
```

Allow a few gigabytes for the replay working directory and roughly 40 minutes for the full serial matrix on the benchmark machine. The script records checkpoint hash matches and any differences in raw JSON fields in `comparison.json`. Regeneration on different hardware or with different builds can change exact results. The archived results remain the reference for this study.

## Interpret the benchmark

The sweep holds seed 0 and its checkpoint fixed. The fixed-checkpoint series varies adaptation seeds only. The fresh-pretraining series varies both stages using a distinct pretrained checkpoint for each seed. Each clean/poisoned pair shares the same checkpoint and split. These are offline experiments on Tor and Non-Tor labels. The held-out set contains 66 Tor windows, and final T1 and T2 coincide in all 28 comparisons.
