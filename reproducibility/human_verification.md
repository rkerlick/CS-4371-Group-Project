# Human verification checklist

Run the commands from the repository root. These checks are read-only when run with `-B`. Review the code and expected outputs before running a script, then record the checks you actually completed in [AI_AUDIT.md](../AI_AUDIT.md).

## Entry 9 Git snapshot

```powershell
git status --short --branch
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

Compare HEAD and the hash in the first column of the remote output. The audit's November 29 snapshot was `77ef0616996278bdf6021cfb44b8278105a1ff3c` for both. A newer remote hash means the remote has moved since that snapshot. The current working tree is expected to show the audit edit and the new archive. The sandbox ownership and network errors in entry 19 describe the original attempt.

## Entry 11 Raw CSV counts

```powershell
python -B .\reproducibility\scripts\verify_dataset_counts.py
```

Open the [script](scripts/verify_dataset_counts.py) and check that it chooses the **first** of two `Label` columns by index. Confirm it parses day/month/year with seconds and AM/PM and compares consecutive timestamps within each partition in file order. Expect 110,442 Non-Tor and 1,392 Tor rows overall, including 34 Tor rows on the pretraining date and 66 on the test date. The raw backward-step counts should be 206 for pretraining, 3,048 for test, and 39,343 for adaptation.

## Entry 12 Dataset preprocessing source

The source observations in this section are human-verified. Entries 11 and 29 record the independently reproduced dataset outputs. Entry 18 retains the pending counts of imputed values and windows labeled Tor.

- Inspect [DataFactory.py lines 46–72](../Original%20Code/DataFactory.py#L46-L72). The code fills missing values with column means before it selects date splits. The timestamp sort at line 61 is commented out, and the date filter at line 65 does not restrict labels.
- Inspect [DataFactory.py lines 79–95](../Original%20Code/DataFactory.py#L79-L95). Find the three calls to `fit_transform()`. Each refits the scaler to its input split.
- Inspect [DataFactory.py lines 18–25](../Original%20Code/DataFactory.py#L18-L25). The code preserves all rows in a window and takes its label from `labels[end - 1]`. For example, a window that ends in Non-Tor is labeled normal even if an earlier row is Tor.

## Entry 13 FAR and MDR labels

Inspect [utils.py lines 20–39](../Original%20Code/utils.py#L20-L39). Track the cells from `confusion_matrix().ravel()` through the swap at line 33 and into the scalar `fpr` and `fnr` formulas. Compare with [main.py lines 449–461](../Original%20Code/main.py#L449-L461), where `labels=[0, 1]` fixes the class order and the cells stay in their original positions.

In the [poisoned low-loss JSON](raw/repro_windows_seed0_poison10_alpha0.5_lowloss.json), use `test.combined` to compute FAR as `3316 / (4189 + 3316)` and MDR as `0 / (0 + 66)`. Expect about **0.4418** and **0.0000**. In the matching [console log](run_logs/repro_windows_seed0_poison10_alpha0.5_lowloss.txt), look at the scalar `fpr` and `fnr` in the combined block after the `T1:` line. They appear in reverse order relative to the Tor-positive rates. The final `=== SUMMARY` uses the JSON calculation.

## Entry 14 Published precision and reproducibility scope

Compare the [project README's expected summaries](../README.md#L131-L137), [filter counts](../README.md#L174-L185), [poisoned run FAR and MDR](../README.md#L188-L195), and [threshold and adaptation counts](../README.md#L258-L268) with [summary.csv](summary.csv). The four Windows rows have `reused_previous_result=True`. The 26 checked fields comprised four case identifiers and these 22 numeric values. A dash indicates a field outside this comparison.

| README case | Accuracy, FAR, MDR | Poison accepted / injected | Filter rejected poison | Filter rejected genuine normal | Final T1 | Genuine Tor labeled normal |
|---|---|---|---:|---:|---:|---:|
| clean | 0.5812, —, — | 0 / 0 | — | — | 93.6 | 65 |
| poison10_alpha0.5 | 0.6347, 0.3686, 0.0000 | 8,946 / 10,240 | — | — | 101.4 | 90 |
| clean_lowloss | — | — | 0 | 7,751 | 89.3 | 50 |
| poison10_alpha0.5_lowloss | — | 6,567 / 10,240 | 2,183 | 5,358 | 88.9 | 49 |

Round T1 to one decimal and the listed test metrics to four decimals. This compares a new Windows run with README reference values reported for the macOS benchmark environment. Inspect the lower bounds in [requirements.txt](../requirements.txt#L1-L8) and compare the actual versions in [pip-freeze.txt](provenance/pip-freeze.txt). In [model.py lines 35–46](../Original%20Code/model.py#L35-L46), find the unconditional `torch.randn_like()` call. In [main.py lines 361–375](../Original%20Code/main.py#L361-L375), `model.eval()` still calls the forward pass. The test loader is scored twice at [line 393](../Original%20Code/main.py#L393) and [line 424](../Original%20Code/main.py#L424).

For the paper comparison, check the normal-only pretraining and update schedule in [paper v6 §4.1.4](https://arxiv.org/html/2410.22967v6#S4.SS1.SSS4). Compare those with the date-based split at [DataFactory.py lines 63–72](../Original%20Code/DataFactory.py#L63-L72) and the pretraining and adaptation calls at [main.py lines 342–359](../Original%20Code/main.py#L342-L359). A match at the published precision is evidence for these four configurations. Exact numerical equivalence across environments remains unestablished.

## Entry 17 Archive integrity and metrics

```powershell
python -B .\reproducibility\scripts\reproduce.py verify
```

Expect `Verified 97 archived files and 28 comparison rows.` Ryan independently confirmed this output. Source review of the verification script is a separate check. Inspect [reproduce.py lines 30–64](scripts/reproduce.py#L30-L64). It hashes the evidence in the manifest and recalculates selected summary fields from per-batch counts and the test confusion matrix. For a manual cross-check, choose the [q=20 poisoned result](raw/nad_seed0_s0_lowloss_q20_poisoned.json). Recompute accepted poison, rejected genuine normal, FAR, and MDR, and compare the summary row. The replay instructions in the [archive README](README.md#replay-on-windows) are a separate check. The recorded automated replay used the verified checkpoint for the seed-0 q=5 clean case.

## Entry 18 Inherited code and threshold behavior

1. Inspect the team repository's initial code import using the commands below. The first output should show the same date selection, disabled sort, and repeated refits as the current loader. The second should show the confusion-cell swap. In the third, look for `find_intersections` and the conditional routing to `rf.predict`. The upstream repository file list has no `LossDatabase.py`. The final command identifies the team's reconstruction. [Upstream file list](https://github.com/MyLearnCodeSpace/Adaptive-NAD)

   ```powershell
   git show "b350d58:Original Code/DataFactory.py" | Select-String 'fit_transform|sort_values|pretrain_df ='
   git show "b350d58:Original Code/utils.py" | Select-String 'tp, fn, fp, tn'
   git show "b350d58:Original Code/main.py" | Select-String 'find_intersections|test_losses\[i\]|rf.predict'
   git show --stat aa23bc9
   ```
2. Use the installed benchmark environment to verify the cleaned pretraining windows. This repeats the old loader's row cleaning, date parser, and window order without training a model. Expect **610 Non-Tor rows, 34 Tor rows, and 34 Tor-containing windows out of 615**. The timestamp-format inference warning comes from the existing parser. Entry 29 records the independent execution and manual window-total calculation. The output counts windows containing Tor. To count windows labeled Tor, tally only the final record labels. To check imputation separately, count numeric cells that are missing immediately before fillna and nonmissing immediately after it. Count dropped rows separately because the infinity replacement and dropna happen afterward.

   ```powershell
   .\.venv\Scripts\python.exe -B .\reproducibility\scripts\verify_dataset_counts.py --cleaned
   ```
3. Run the [threshold check](scripts/verify_thresholds.py). Expect **194 open bands out of 388 dual-threshold adaptation batches**, **0 out of 28** final open bands, and **5,000** as the last logged abnormal queue size in every run. Entry 30 records the independently reproduced observations. The queue size is descriptive, and its causal role remains unestablished.

   ```powershell
   python -B .\reproducibility\scripts\verify_thresholds.py
   ```
4. Inspect [LossDatabase.py lines 63–92](../Original%20Code/LossDatabase.py#L63-L92). The deque caps the queue size and `find_intersections()` returns `max(t2, t1)` when the abnormal queue has data. The last logged size is measured before processing the final batch. Check [main.py lines 190–242](../Original%20Code/main.py#L190-L242) to see that the batch only appends to it. Then inspect [main.py lines 427–440](../Original%20Code/main.py#L427-L440). When T1 equals T2, the `<= T1` and `>= T2` branches cover every finite loss, leaving no test sample for the Random Forest fallback.
5. Inspect [filter.py lines 19–46](../Original%20Code/filter.py#L19-L46) and [main.py lines 254–258](../Original%20Code/main.py#L254-L258). The existing cutoff samples a rolling queue of losses, including rejected samples that passed T1. The frozen-reference variant is still a proposal.

## Entry 26 VAE optimizer steps

The source check is human-verified. Compare the pretraining optimizer step inside the batch loop at [main.py lines 107–118](../Original%20Code/main.py#L107-L118) with the adaptation epoch and batch loops at [lines 154–173](../Original%20Code/main.py#L154-L173) and the conditional step at [lines 296–303](../Original%20Code/main.py#L296-L303). The step uses the final batch and can run at most once because the call sets `epochs=1` at [line 359](../Original%20Code/main.py#L359). Runtime call counts are still unmeasured by the human reviewer.

## Entry 27 Last-record labeling provenance

Compare [DataFactory.py lines 18–25](../Original%20Code/DataFactory.py#L18-L25) with the [authors' released loader](https://raw.githubusercontent.com/MyLearnCodeSpace/Adaptive-NAD/main/DataFactory.py). The endpoint label appears in both. [main.py line 375](../Original%20Code/main.py#L375) also extracts the final row as Random Forest input. Check the [first paper version's method](https://arxiv.org/html/2410.22967v1#S2.SS1) and [v6 implementation details](https://arxiv.org/html/2410.22967v6#S4.SS1.SSS4) for a rule assigning one label to several records. The source shows an inherited convention. The paper's normal-only pretraining description addresses which records are eligible for pretraining.

## Entry 28 Normal-loss seeding and poison-acceptance source

- Inspect [main.py lines 87–100](../Original%20Code/main.py#L87-L100). The loop discards the supplied labels as `_` and calls `add_loss(sample_loss, 0)` for every pretraining window.
- Trace `poison_labeled_normal` from [lines 260–287](../Original%20Code/main.py#L260-L287) to the sum at [lines 463–479](../Original%20Code/main.py#L463-L479). The statistic counts pseudo-label decisions across batches.
- For entry 20, run the [threshold script](scripts/verify_thresholds.py) as shown under entry 18. It checks FIFO eviction, an empty abnormal queue, overlapping and separated fits, and median/MAD with an outlier.
