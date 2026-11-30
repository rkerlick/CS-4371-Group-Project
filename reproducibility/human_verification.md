# Human verification checklist

This guide records the scope of human and automated verification in [AI_AUDIT.md](../AI_AUDIT.md). Human execution means Ryan personally ran a check. Human source inspection means he inspected the relevant implementation or Git history. Human archive verification means he checked existing outputs, without rerunning training. Commands below are retained as optional references. Run them from the repository root.

## Entry 9 Git snapshot

```powershell
git status --short --branch
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

Compare HEAD and the hash in the first column of the remote output. The audit's November 29 snapshot was `77ef0616996278bdf6021cfb44b8278105a1ff3c` for both. A newer remote hash means the remote has moved since that snapshot. The audit records the working-tree status observed at the time. This is a historical, human-verified snapshot. The sandbox ownership and network errors in entry 19 describe the original attempt.

## Entry 11 Raw CSV counts

```powershell
python -B .\reproducibility\scripts\verify_dataset_counts.py
```

Ryan independently ran the check and inspected the [script](scripts/verify_dataset_counts.py). He confirmed it chooses the **first** of two `Label` columns by position, parses day/month/year with seconds and AM/PM, and counts backward steps within each partition in file order. The run found 110,442 Non-Tor and 1,392 Tor rows overall, including 34 Tor rows on the pretraining date and 66 on the test date. Backward timestamp steps were 206 for pretraining, 3,048 for test, and 39,343 for adaptation.

## Entry 12 Dataset preprocessing source

Ryan independently inspected the source observations below. Entries 11 and 29 record his dataset-check executions. The separate pandas calculation in entry 18 confirmed **46 numeric values imputed**, **48 rows dropped**, and **615 pretraining windows**, of which **34 were labeled Tor** and **34 contained at least one Tor record**. These last two counts use different criteria and happen to agree here. The expected timestamp inference warning appeared.

- Inspect [DataFactory.py lines 46–72](../Original%20Code/DataFactory.py#L46-L72). The code fills missing values with column means before it selects date splits. The timestamp sort at line 61 is commented out, and the date filter at line 65 does not restrict labels.
- Inspect [DataFactory.py lines 79–95](../Original%20Code/DataFactory.py#L79-L95). Find the three calls to `fit_transform()`. Each refits the scaler to its input split.
- Inspect [DataFactory.py lines 18–25](../Original%20Code/DataFactory.py#L18-L25). The code preserves all rows in a window and takes its label from `labels[end - 1]`. For example, a window that ends in Non-Tor is labeled normal even if an earlier row is Tor.

## Entry 13 FAR and MDR labels

Ryan independently inspected the console helper and reproduced the scalar-label swap with a toy confusion matrix. He separately checked FAR and MDR from archived counts. See [utils.py lines 20–39](../Original%20Code/utils.py#L20-L39). Track the cells from `confusion_matrix().ravel()` through the swap at line 33 and into the scalar `fpr` and `fnr` formulas. Compare with [main.py lines 449–461](../Original%20Code/main.py#L449-L461), where `labels=[0, 1]` fixes the class order and the cells stay in their original positions.

In the [poisoned low-loss JSON](raw/repro_windows_seed0_poison10_alpha0.5_lowloss.json), use `test.combined` to compute FAR as `3316 / (4189 + 3316)` and MDR as `0 / (0 + 66)`. Expect about **0.4418** and **0.0000**. In the matching [console log](run_logs/repro_windows_seed0_poison10_alpha0.5_lowloss.txt), look at the scalar `fpr` and `fnr` in the combined block after the `T1:` line. They appear in reverse order relative to the Tor-positive rates. The final `=== SUMMARY` uses the JSON calculation.

## Entry 14 Published precision and reproducibility scope

The automated comparison matched 26 fields at the precision of the project README's [poisoning experiment summaries](../README.md#poisoning-experiments-step-2), [filter experiment summaries](../README.md#filter-experiments-step-3), and [historical benchmark results](../README.md#historical-benchmark-results). The representative human checks are listed in entries 15 and 16. Independent verification of the full 26-field comparison and the paper-protocol comparison remains pending. The results are in [summary.csv](summary.csv). The four Windows rows have `reused_previous_result=True`. The 26 checked fields comprised four case identifiers and these 22 numeric values. A dash indicates a field outside this comparison.

| README case | Accuracy, FAR, MDR | Poison accepted / injected | Filter rejected poison | Filter rejected genuine normal | Final T1 | Genuine Tor labeled normal |
|---|---|---|---:|---:|---:|---:|
| clean | 0.5812, —, — | 0 / 0 | — | — | 93.6 | 65 |
| poison10_alpha0.5 | 0.6347, 0.3686, 0.0000 | 8,946 / 10,240 | — | — | 101.4 | 90 |
| clean_lowloss | — | — | 0 | 7,751 | 89.3 | 50 |
| poison10_alpha0.5_lowloss | — | 6,567 / 10,240 | 2,183 | 5,358 | 88.9 | 49 |

Round T1 to one decimal and the listed test metrics to four decimals. This compares a new Windows run with README reference values reported for the macOS benchmark environment. Inspect the lower bounds in [requirements.txt](../requirements.txt#L1-L8) and compare the actual versions in [pip-freeze.txt](provenance/pip-freeze.txt). In [model.py lines 35–46](../Original%20Code/model.py#L35-L46), find the unconditional `torch.randn_like()` call. In [main.py lines 361–375](../Original%20Code/main.py#L361-L375), `model.eval()` still calls the forward pass. The test loader is scored twice at [line 393](../Original%20Code/main.py#L393) and [line 424](../Original%20Code/main.py#L424).

For the paper comparison, check the normal-only pretraining and update schedule in [paper v6 §4.1.4](https://arxiv.org/html/2410.22967v6#S4.SS1.SSS4). Compare those with the date-based split at [DataFactory.py lines 63–72](../Original%20Code/DataFactory.py#L63-L72) and the pretraining and adaptation calls at [main.py lines 342–359](../Original%20Code/main.py#L342-L359). A match at the published precision is evidence for these four configurations. Exact numerical equivalence across environments remains unestablished.

## Entries 15 and 16 Sensitivity and evidence checks

Ryan independently checked the four primary seed-0 summaries, the shared checkpoint hash, the poisoned low-loss JSON, and FAR/MDR arithmetic. He also checked the seed-0 sweep and original run settings, the dataset hash against both manifests, and the fixed and fresh seed-2 checkpoint hashes. For seed 2 he recalculated the genuine Tor poisoned-minus-clean differences as zero with the fixed checkpoint and -10 with fresh pretraining.

The following are representative human checks of the poisoned seed-0 sensitivity runs. They used archived results.

| Filter | Poison pseudo-labeled normal | Directly rejected poison | Genuine normal rejected | Genuine Tor pseudo-labeled normal |
|---|---:|---:|---:|---:|
| [q=5](raw/nad_seed0_s0_lowloss_q5_poisoned.json) | 7,209 / 10,240 | 1,360 | 2,615 / 91,981 | 57 |
| [q=10](raw/repro_windows_seed0_poison10_alpha0.5_lowloss.json) | 6,567 / 10,240 | 2,183 | 5,358 / 91,981 | 49 |
| [q=20](raw/nad_seed0_s0_lowloss_q20_poisoned.json) | 5,526 / 10,240 | Not separately confirmed | 11,437 / 91,981 | 53 |

Ryan confirmed final T1 of 89.77567086555274 at q=5 and 88.94358545476338 at q=10. At q=20 he independently recalculated accuracy (about 56.37%), FAR (about 44.01%), and MDR (0%). The broader 28-case checks remain automated under entry 23.

## Entry 17 Archive integrity and metrics

```powershell
python -B .\reproducibility\scripts\reproduce.py verify
```

Ryan independently executed the verifier and obtained `Verified 97 archived files and 28 comparison rows.` He separately inspected [reproduce.py's failure handling, SHA-256 checks, and metric recalculation](scripts/reproduce.py#L25-L64) and [checkout line-ending normalization](scripts/reproduce.py#L74-L95). Inspecting the implementation and checking existing outputs do not reproduce a training run. The alternate-checkout q=5 clean replay, source-digest checks, and broader portability tests remain automated under entries 31, 32, and 42. The [archive README](README.md#replay-on-windows) has the replay instructions.

## Entry 18 Inherited code and threshold behavior

1. Ryan independently inspected the initial import at `b350d58` and confirmed the disabled timestamp sort, date-based pretraining, separate scaler fits, confusion-cell swap, and dual-threshold routing. He confirmed `aa23bc9` introduced the team's reconstructed `LossDatabase.py`. The commands below show those Git sources. [Upstream file list](https://github.com/MyLearnCodeSpace/Adaptive-NAD)

   ```powershell
   git show "b350d58:Original Code/DataFactory.py" | Select-String 'fit_transform|sort_values|pretrain_df ='
   git show "b350d58:Original Code/utils.py" | Select-String 'tp, fn, fp, tn'
   git show "b350d58:Original Code/main.py" | Select-String 'find_intersections|test_losses\[i\]|rf.predict'
   git show --stat aa23bc9
   ```
2. Ryan independently ran the cleaned pretraining check and obtained **610 Non-Tor rows, 34 Tor rows, and 34 Tor-containing windows out of 615**. He checked the window total as `(644 - 30) / 1 + 1 = 615`. The separate pandas check in entry 18 confirmed the imputation, row-drop, and Tor-label counts above. The cleaned script reports Tor-containing windows.

   ```powershell
   .\.venv\Scripts\python.exe -B .\reproducibility\scripts\verify_dataset_counts.py --cleaned
   ```
3. Ryan independently ran the [threshold check](scripts/verify_thresholds.py). He confirmed the toy cases in entry 20 and the archive results in entry 30: **194 open bands out of 388 dual-threshold adaptation batches**, **0 out of 28** final open bands, and **5,000** as the last logged abnormal queue size. The queue size does not establish the cause of the final collapse. Independent source review of the verification script itself remains unconfirmed under entry 24.

   ```powershell
   python -B .\reproducibility\scripts\verify_thresholds.py
   ```
4. Ryan inspected [LossDatabase.py lines 63–92](../Original%20Code/LossDatabase.py#L63-L92) and confirmed bounded queues, the 95th and 5th percentile defaults, the empty-abnormal-queue fallback, and T2 clamping. In [main.py lines 427–440](../Original%20Code/main.py#L427-L440) he confirmed that equal T1 and T2 leave no combined Random Forest fallback for finite losses. [Standalone Random Forest evaluation](../Original%20Code/main.py#L393-L397) is a separate code path. This is source inspection, without runtime call counts.
5. Ryan's [low-loss source inspection](../Original%20Code/filter.py#L19-L46) confirmed that the rolling reference [includes blocked candidates that passed T1](../Original%20Code/main.py#L254-L258) and [is seeded from the normal-loss database](../Original%20Code/main.py#L352-L355). He separately ran the toy q=10 filter check. The cutoff was 10.9, loss 5 was rejected, and loss 50 was retained. The frozen-reference variant remains a proposal (entries 18 and 25).

## Entry 26 VAE optimizer steps

The source check is human-verified. Compare the pretraining optimizer step inside the batch loop at [main.py lines 107–118](../Original%20Code/main.py#L107-L118) with the adaptation epoch and batch loops at [lines 154–173](../Original%20Code/main.py#L154-L173) and the conditional step at [lines 296–303](../Original%20Code/main.py#L296-L303). The step uses the final batch and can run at most once because the call sets `epochs=1` at [line 359](../Original%20Code/main.py#L359). Runtime call counts are still unmeasured by the human reviewer.

## Entry 27 Last-record labeling provenance

Compare [DataFactory.py lines 18–25](../Original%20Code/DataFactory.py#L18-L25) with the [authors' released loader](https://raw.githubusercontent.com/MyLearnCodeSpace/Adaptive-NAD/main/DataFactory.py). The endpoint label appears in both. [main.py line 375](../Original%20Code/main.py#L375) also extracts the final row as Random Forest input. Check the [first paper version's method](https://arxiv.org/html/2410.22967v1#S2.SS1) and [v6 implementation details](https://arxiv.org/html/2410.22967v6#S4.SS1.SSS4) for a rule assigning one label to several records. Ryan verified endpoint labeling in the local loader (entry 12). The upstream and paper-intent comparison remains pending independently under entry 27. The paper's normal-only pretraining description addresses which records are eligible for pretraining.

## Entry 28 Normal-loss seeding and poison-acceptance source

- Ryan independently inspected [main.py lines 87–100](../Original%20Code/main.py#L87-L100). The loop discards the supplied labels as `_` and calls `add_loss(sample_loss, 0)` for every pretraining window.
- He also traced `poison_labeled_normal` from [lines 260–287](../Original%20Code/main.py#L260-L287) to the sum at [lines 463–479](../Original%20Code/main.py#L463-L479). The statistic counts pseudo-label decisions across batches. The genuine traffic masks exclude synthetic poison.
