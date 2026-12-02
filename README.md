# CS-4371-Group-Project
Class project for CS 4371 where we replicate and expand upon an academic journal's experiment.

**Paper:** [Adaptive NAD: Online and Self-adaptive Unsupervised Network Anomaly Detector](https://arxiv.org/abs/2410.22967)
**Our project:** *Evaluating Filtering as a Defense Against Data Poisoning in Adaptive NAD*

---

## What we're doing

Adaptive NAD keeps learning from live network traffic. It labels incoming samples itself (pseudo-labels)
and updates its models and thresholds from the samples it's confident about. No human checks those labels.
That creates a security risk: **if an attacker can get malicious traffic labeled "normal", the detector learns that attacks look normal.**

We test that risk, then try to defend against it:

| Step | What | Status |
|---|---|---|
| 1 | Get the original code running and reproduce a smaller experiment (DarkNet dataset) | ✅ Done |
| 2 | Inject controlled poisoned samples into the traffic used for updates and measure the effect | ✅ Done |
| 3 | Add a filter that checks samples before they're allowed to update the model | ✅ Done |
| 4 | Compare clean vs. poisoned vs. poisoned + filter | ✅ Done |
| 5 | Report accuracy, false alarm rate (FAR), missed detection rate (MDR) and change after updates | ✅ Done |

AI use is logged in [AI_AUDIT.md](AI_AUDIT.md). To check Steps 2 and 3 yourself, see **How to test Step 2 and Step 3** below.

---

## Repository layout

```
Original Code/
  main.py           pretraining, online adaptation, evaluation (+ our poisoning options)
  DataFactory.py    loads DarkNet and splits it by date into pretrain / adaptation / test
  model.py          LSTM-VAE (first detection layer)
  utils.py          metric printing
  LossDatabase.py   ADDED: was missing from the authors' code, rebuilt from the paper
  poison.py         ADDED: our Step 2 poisoning code
  filter.py         ADDED: our Step 3 filter (lowloss); the robust option lives in LossDatabase.py
  DataSet/DarkNet/Darknet.CSV   CIC-Darknet2020 dataset (included, ~73 MB)
run.sh              ADDED: macOS / Linux launcher (always uses the project's .venv)
run.bat             ADDED: Windows launcher (same job; independently smoke-tested)
requirements.txt    ADDED: Python packages needed
.gitignore          ADDED: keeps .venv, cached data, checkpoints, logs and results out of Git
AI_AUDIT.md         team AI verification log
```

### Changes we had to make so the original code runs (Step 1)
- `main.py`: the import named 7 data loaders that don't exist. Trimmed it to the 2 that do.
- `main.py`: the online training loop used undefined variables `supervised_data` / `supervised_labels` (crash).
  Replaced them with a pool of pseudo-labeled samples; the Random Forest is fit on it once per epoch.
- `DataFactory.py`: `df.mean()` crashes on newer pandas. Changed to `df.mean(numeric_only=True)`.
- `LossDatabase.py`: missing from the published repo. Rebuilt from paper Sec. 3.2–3.3 and Proposition 1.
  T1 = 95th percentile of normal losses, T2 = 5th percentile of abnormal losses.
  **The 95/5 values are our assumption; the paper doesn't give them.**

To see exactly what we changed, compare a file with the `main` branch (`git diff main -- "Original Code/main.py"`).

---

## Setup

Tested with Python 3.12, torch 2.15, numpy 2.5, pandas 3.1, scikit-learn 1.9 and matplotlib 3.11 on macOS (CPU only).

**1. Clone and set up the Python environment**

From PowerShell:

```powershell
git clone --branch submission-original-defense https://github.com/rkerlick/CS-4371-Group-Project.git
Set-Location .\CS-4371-Group-Project
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\reproducibility\provenance\pip-freeze.txt
.\.venv\Scripts\python.exe -B '.\Original Code\demo.py'
```

The demo verifies the benchmark archive, runs small examples using the original threshold, simulation, and filtering helpers, and displays the saved clean, poisoned, and defended results. Use the same command with --archive-only for a Python 3.11+ standard-library preview. [Human verification](VERIFY_SUBMISSION.md) and [submission checklist](SUBMISSION_CHECKLIST.md).

For the browser demo, open `presentation/index.html` from a local checkout. The dashboard can also be copied as a standalone HTML file for offline use. [Presentation launch and rebuild instructions](presentation/README.md)

The baseline launcher requires Python 3.9 or newer. Use native Windows CPython 3.11.9 to match the recorded Windows runs. The launchers `run.sh` (macOS / Linux) and `run.bat` (Windows)
always use the project's own environment in `.venv`, whatever Python or conda environment your terminal has active.
On the first run they create `.venv` and install `requirements.txt` (torch is over 1 GB, so the first run takes a while).
`run.sh` has been tested on macOS with conda `base` active. The Windows CLI smoke test was independently verified. The Windows launcher expects a native CPython virtual environment with a Scripts directory. MSYS2 uses a different layout.

If you run `python main.py` directly with a Python that doesn't have the packages (for example conda `base`),
`main.py` stops with a message telling you to use the launcher.

On macOS, make the launcher executable once:
```bash
chmod +x run.sh
```

**2. Get the dataset**

The dataset is **included in this repository**, so there is nothing to download:
```
Original Code/DataSet/DarkNet/Darknet.CSV   (about 73 MB)
```
It is **CIC-Darknet2020** from the Canadian Institute for Cybersecurity (https://www.unb.ca/cic/datasets/darknet2020.html),
included unmodified so the results can be reproduced. Source paper: A. Habibi Lashkari, G. Kaur, and A. Rahali,
"DIDarknet: A Contemporary Approach to Detect and Characterize the Darknet Traffic using Deep Image Learning,"
Int. Conf. on Communication and Network Security (ICCNS), 2020.

Labels used: `Non-Tor` = normal (0), `Tor` = abnormal (1). Rows with other labels are dropped.

The launchers create the `DataLoader/` cache folder and `logs/` for you.
(The original code saves into `DataLoader/` but never creates it. Without the launcher, run `mkdir DataLoader` in `Original Code/` first.)

`DataLoader/`, `*.pth`, `logs/`, `results/` and `.venv` are in `.gitignore`. Don't commit them.
Each run writes about **1 GB** of cached data into `DataLoader/` (overwritten each run), so make sure you have a few GB free.

---

## Running

Run these from the **repo root**. On Windows, use `run.bat` instead of `./run.sh`.
Every option after the launcher is passed to `main.py`.

### Baseline (Step 1)
The first run pretrains the model (a few minutes on CPU) and saves it as `pretrained.pth`:
```bash
./run.sh --seed 0 --run-name pretrain_clean
```

### Poisoning experiments (Step 2)
While the detector learns from new traffic, we swap part of that traffic for fake samples (poison):
- `--poison-rate 0.1`: 10% of each batch is replaced with poison.
- `--alpha`: how well the poison is disguised. `1.0` = raw attack traffic, `0.5` = attack mixed 50/50 with normal traffic.

`--reuse-pretrain` makes every run start from the **same** saved model (`pretrained.pth`), so the only
difference between runs is the poison. Each run takes about a minute.

```bash
# no attack (the reference)
./run.sh --seed 0 --reuse-pretrain --run-name clean

# raw attack traffic as poison
./run.sh --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 1.0 --run-name poison10_alpha1.0

# disguised attack traffic as poison
./run.sh --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 0.5 --run-name poison10_alpha0.5
```

Expected last line (`=== SUMMARY ...`) of each run. Same seed = same numbers:

| Run | Expected |
|---|---|
| `clean` | `acc=0.5812 ... poison accepted 0/0` |
| `poison10_alpha1.0` | `acc=0.9935 ... poison accepted 1102/10240` (raw attack mostly caught) |
| `poison10_alpha0.5` | `acc=0.6347 ... poison accepted 8946/10240` (disguised attack mostly trusted) |

To save logs too (macOS / Linux): add `> "Original Code/logs/<run-name>.log" 2>&1` to the end of each command.
Logs and `results/` end up in `Original Code/`.

| Option | Default | Meaning |
|---|---|---|
| `--poison-rate` | `0.0` | Fraction of each adaptation batch replaced by poison (`0.1` = 640 of 6,400). `0` = clean run. |
| `--alpha` | `1.0` | Disguise level: `poison = alpha × attack + (1 − alpha) × normal`. `1.0` = raw attack, lower = better disguised. |
| `--seed` | `0` | Random seed. Use the same setup for paired runs. Exact equality across platforms is unestablished. |
| `--reuse-pretrain` | off | Skip pretraining and load `pretrained.pth`. |
| `--run-name` | auto | Name used for `results/<run-name>.json`. |
| `--filter` | `none` | Step 3 defense: `lowloss`, `robust`, `both` or `none`. See "Step 3" below. |
| `--filter-q` | `10` | `lowloss` only: reject accepted samples below this percentile of stored normal losses. |

### Filter experiments (Step 3)
Two defenses, chosen with `--filter`:
- `lowloss`: blocks samples that look *too* normal before the detector learns from them. **This is the one that works.**
- `robust`: sets the "normal" cutoff from the median instead of the average, so it's harder to push around. Didn't help.
- `both` turns on both; `none` (default) means no defense.

Each run takes about a minute. Every attack run is paired with a no-attack run, which shows what the filter costs when there's nothing to block.

```bash
# lowloss filter: with attack, then without
./run.sh --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 0.5 --filter lowloss --run-name poison10_alpha0.5_lowloss
./run.sh --seed 0 --reuse-pretrain --filter lowloss --run-name clean_lowloss

# robust: with attack, then without
./run.sh --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 0.5 --filter robust --run-name poison10_alpha0.5_robust
./run.sh --seed 0 --reuse-pretrain --filter robust --run-name clean_robust

# both: with attack, then without
./run.sh --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 0.5 --filter both --run-name poison10_alpha0.5_both
./run.sh --seed 0 --reuse-pretrain --filter both --run-name clean_both
```

Expected last line (`=== SUMMARY ...`) of each run. Same seed = same numbers:

| Run | Expected |
|---|---|
| `poison10_alpha0.5` (no filter, for comparison) | `poison accepted 8946/10240` |
| `poison10_alpha0.5_lowloss` | `poison accepted 6567/10240 ... (rejected poison 2183, real normal 5358)` |
| `clean_lowloss` | `(rejected poison 0, real normal 7751)` |
| `poison10_alpha0.5_robust` | `poison accepted 9134/10240 ... (rejected poison 0, real normal 0)` |
| `clean_robust` | `acc=0.6110 ... (rejected poison 0, real normal 0)` |
| `poison10_alpha0.5_both` | `poison accepted 6915/10240 ... (rejected poison 2473, real normal 6145)` |
| `clean_both` | `(rejected poison 0, real normal 9192)` |

To see only the summary line, add `2>&1 | grep "=== SUMMARY"` to the end of a command.

### Output
- The console prints one line per adaptation batch:
  `[adapt] batch 3: T1=89.60 poison accepted as normal 559/640`
- The last line is a summary:
  `=== SUMMARY poison10_alpha0.5: acc=0.6347 FAR=0.3686 MDR=0.0000 poison accepted 8946/10240 ...`
- `results/<run-name>.json` has the full numbers:
  - `test.combined`: the full two-layer Adaptive NAD (main result). `test.rf_only` and `test.vae_only` cover each layer alone.
  - `poison.acceptance_rate`: share of poison the system labeled "normal" and learned from.
  - `per_batch`: T1/T2 and labeling counts for every adaptation batch.

---

## How to test Step 2 and Step 3 (step by step)

Run everything from the repo root (`CS-4371-Group-Project`). Each experiment takes about a minute.
Same seed = same numbers, so your output should match the "Expected" lines exactly.

**Before you start (once):** if `Original Code/pretrained.pth` doesn't exist yet, create it (a few minutes):
```bash
./run.sh --seed 0 --run-name pretrain_clean
```

### Test Step 2: poisoning

**1. Check the poison code on its own** (seconds):
```bash
cd "Original Code" && ../.venv/bin/python -c "import torch;from poison import PoisonedStream;from torch.utils.data import TensorDataset,DataLoader;x=torch.rand(100,5,3);y=torch.zeros(100);y[:10]=1;[print('poisoned:',int(m.sum()),'all labeled attack:',bool((l[m]==1).all())) for d,l,m in PoisonedStream(DataLoader(TensorDataset(x,y),batch_size=50),rate=0.2,alpha=0.5,seed=1)]" && cd ..
```
Expected: `poisoned: 10 all labeled attack: True`, twice.

**2. Run with no attack:**
```bash
./run.sh --seed 0 --reuse-pretrain --run-name clean 2>&1 | grep "=== SUMMARY"
```
Expected: `... poison accepted 0/0 ...`

**3. Run with the disguised attack:**
```bash
./run.sh --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 0.5 --run-name poison10_alpha0.5 2>&1 | grep "=== SUMMARY"
```
Expected: `... poison accepted 8946/10240 ...` → the detector trusted 87% of the poison. **Step 2 works.**

**4. (Optional) See the poison going in, batch by batch:**
```bash
./run.sh --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 0.5 --run-name poison10_alpha0.5 2>&1 | grep "\[adapt\]"
```
Expected: about 490–640 of 640 trusted per batch (e.g. `batch 0: ... 640/640`); the last batch shows `0/0`.

### Test Step 3: filter

**5. Check the filter's rule on its own** (seconds):
```bash
cd "Original Code" && ../.venv/bin/python -c "from filter import LowLossFilter;f=LowLossFilter(10);f.seed(range(1,101));c=f.cutoff();print('cutoff:',c,'| loss 5 blocked:',f.rejects(5,c),'| loss 50 blocked:',f.rejects(50,c),'| filter off blocks:',f.rejects(5,None))" && cd ..
```
Expected: `cutoff: 10.9 | loss 5 blocked: True | loss 50 blocked: False | filter off blocks: False`

**6. Run the attack with the filter on:**
```bash
./run.sh --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 0.5 --filter lowloss --run-name poison10_alpha0.5_lowloss 2>&1 | grep "=== SUMMARY"
```
Expected: `... poison accepted 6567/10240 filter=lowloss (rejected poison 2183, real normal 5358) ...`

**7. Run with no attack and the filter on** (shows the filter's cost):
```bash
./run.sh --seed 0 --reuse-pretrain --filter lowloss --run-name clean_lowloss 2>&1 | grep "=== SUMMARY"
```
Expected: `... (rejected poison 0, real normal 7751) ...` → about 8% of normal traffic is skipped.

**8. Compare all four runs** (needs steps 2, 3, 6 and 7):
```bash
cd "Original Code" && ../.venv/bin/python -c "import json;[print(n, '| threshold', round(json.load(open(f'results/{n}.json'))['final_T1'],1), '| attacks called normal', sum(e['real_attack_labeled_normal'] for e in json.load(open(f'results/{n}.json'))['per_batch'])) for n in ['clean','poison10_alpha0.5','clean_lowloss','poison10_alpha0.5_lowloss']]" && cd ..
```
Expected:
```
clean | threshold 93.6 | attacks called normal 65
poison10_alpha0.5 | threshold 101.4 | attacks called normal 90
clean_lowloss | threshold 89.3 | attacks called normal 50
poison10_alpha0.5_lowloss | threshold 88.9 | attacks called normal 49
```
Without the filter, poison raises the threshold and lets more attacks through (65 → 90).
With the filter, the two runs have similar adaptation counts (50 clean vs. 49 poisoned).

---

## Historical benchmark results

The following Step 2 and Step 3 tables preserve the original benchmark results. Runs use the legacy preprocessing and VAE adaptation. The reproducibility investigation below uses the same benchmark implementation.

### Step 2: Poisoning (what we found)

**What we did:** while the detector learns from live traffic, we swap 10% of it for fake samples.
Each fake sample is real attack traffic mixed 50/50 with normal traffic, so it looks harmless.

| | Fake samples the detector trusted | Real attacks it then called "normal" |
|---|---|---|
| No attack | n/a | 65 |
| Raw attack traffic (not disguised) | 11% | 66 |
| **Disguised attack (50/50 mix)** | **87%** | **90** |

- The detector trusts almost all disguised samples and learns from them.
- That makes it more lenient: **38% more real attacks** get called "normal" (65 → 90).
- Raw, undisguised attack traffic is mostly caught.

### Step 3: Filter (what we found)

**Finding 1: disguised samples don't look unusual.** We tried 5 ways to flag them as "weird"; none worked.
Mixing attack traffic with normal traffic makes it look *more* ordinary than real traffic, not less.

**Finding 2: a filter still helps.** The one hint is that disguised samples look slightly *too* normal.
At q=10, our filter (`--filter lowloss`) blocks candidates whose loss is below the 10th percentile of its rolling reference, so they are excluded from learning. The fraction blocked depends on the run.

| | Fake samples trusted | Real attacks called "normal" | "Normal" threshold (T1) | Normal traffic blocked from learning |
|---|---|---|---|---|
| No attack, no filter | n/a | 65 | 93.6 | n/a |
| Poisoned, no filter | 8,946 | **90** | **101.4** | n/a |
| No attack + filter | n/a | 50 | 89.3 | 8% |
| **Poisoned + filter** | **6,567** | **49** | **88.9** | 6% |

- **Without the filter**, poison pushes the threshold up (93.6 → 101.4) and 25 more real attacks get called "normal" (65 → 90).
- **With the filter, the measured effect is smaller:** the poisoned run is close to the clean run with the same filter
  (threshold 88.9 vs. 89.3, attacks called "normal" 49 vs. 50).
- The filter directly rejected about 21% of injected poison windows in the poisoned run, at a cost of **6–8% of normal traffic** not learned from across the two conditions.
- The filter makes the detector a bit stricter overall, so it raises slightly more false alarms on the test day (42% → 44%).
- We also tried a second idea (`--filter robust`, a different way of setting the threshold). The robust threshold alone accepted more poison than unguarded (9,134 vs. 8,946). Combining it with the filter accepted more poison than low-loss alone (6,915 vs. 6,567).

**Bug we fixed:** the first version of the filter set its cutoff only from samples it had *accepted*. Since it threw away
the lowest ones, its cutoff crept upward every batch, so it ended up blocking ~30% of normal traffic instead of ~10%.
The filter now keeps its own list of all samples that pass the threshold, including the ones it blocks.

**Limits of these original tables:** one dataset, one random seed, and one synthetic poisoning design. The test day has 66 Tor windows. The archived benchmark observed zero misses, while effects appeared during adaptation.

## Reproducibility investigation

An automated comparison of the four primary Windows runs matched all 26 checked README fields at their published precision. Representative human checks are recorded in [audit entries 15 and 16](AI_AUDIT.md#log). The archive contains 28 runs: the seed-0 filter sweep and robust/combined comparisons, seeds 1 and 2 on the seed-0 checkpoint, and fresh seed-specific pretraining for seeds 1 and 2. Only the fresh-pretraining experiments vary both pipeline stages. Across the five legacy low-loss q=10 pairs, poisoning changed genuine Tor windows labeled normal by -10 to 0, versus +15 to +30 without filtering.

- Increasing q from 5 to 10 to 20 reduced poison acceptance (7,209, 6,567, 5,526) and increased genuine normal rejection (2.84%, 5.83%, 12.43% in poisoned adaptation). This supports H1 and H2 within the sweep.
- H3 was partially supported. In the seed-0 low-loss sweep, each tested q increased held-out FAR relative to the matching unfiltered run, but FAR did not increase monotonically with q. An intermediate q retained more legitimate traffic than q=20 but accepted more poison. H4 describes that trade-off, and the study has no cost function that identifies a unique optimum.

See the [archive and replay instructions](reproducibility/README.md), [raw-derived results](reproducibility/summary.csv), [paired changes](reproducibility/paired_effects.csv), [researcher-authored hypotheses](reproducibility/hypotheses.md), and [human verification of the legacy benchmark](reproducibility/human_verification.md).

### Known issues in the original benchmark

- T1 equaled T2 at final evaluation in all 28 archived runs. An open band occurred in 194 of 388 adaptation batches. The observations do not establish the cause of final collapse.
- The inherited adaptation loop allows at most one VAE optimizer step per epoch using accepted samples from the last batch. The legacy benchmark preserves this behavior.
- The benchmark uses split-specific scaler fits, mean imputation before splitting, and date-based pretraining that can include Tor records. The console helper swaps scalar FPR and FNR. Archived reports use the confusion counts.

## Research Lineage 
 
Where Adaptive NAD sits in the research: the older work it builds on and the newer work that builds on it.
 
> **Version note:** the paper has six arXiv versions (Oct 2024 – Jun 2026). Versions v2–v4 used CIC-DoHBrw-2020 and reported SPAUC;
> v6 (Yuan, Huang, Wu) uses NSL-KDD and reports false alarm rate and latency instead. This project and the references below follow **v6**.
 
### Prior work (the foundation)
 
- **D. P. Kingma and M. Welling, "Auto-Encoding Variational Bayes," arXiv:1312.6114, 2013.** https://arxiv.org/abs/1312.6114
  Adaptive NAD's first-layer model is "adapted from VAE [18]" (v6, Sec. 2.3), and reference [18] is this paper.
  The VAE loss (reconstruction error + KL divergence) is the anomaly score that T1 and T2 are set on.
  It is computed in `Original Code/model.py` (`LSTMVAE.loss_function`). Our poisoning attack works by pulling this score down.
- *(Supporting)* **X. Zhang et al., "AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection," IEEE INFOCOM 2024, pp. 581–590.**
  https://doi.org/10.1109/INFOCOM52122.2024.10621346
  v6 names it as prior "real online" work that pseudo-labels streaming data, follows its NSL-KDD setup, and uses it as a baseline.
### Later work (papers that cite Adaptive NAD)
 
- **S. Liu, Q. He, Y. Chen, F. Zhang, and A. Liu, "MRMamba: Multi-Resolution State-Space Modeling for Robust Multisensor Traffic Attack Detection in Wireless Sensor Networks,"
  IEEE Internet of Things Journal, vol. 12, no. 24, pp. 53441–53457, Dec. 2025.** https://doi.org/10.1109/JIOT.2025.3616339
  Uses Adaptive NAD as a comparison baseline ("NAD [51]"; its reference 51 is Adaptive NAD).
- *(Supporting)* **K. Li, J. Liu, M. Chen, and X. Li, "MVC-IDF: An Online Intrusion Detection Framework for Ship Communication Networks Based on Multi-View Collaboration,"
  2026 3rd Int. Conf. on Electronic Engineering and Information Systems (EEISS), 2026.** https://doi.org/10.1109/EEiSS69782.2026.11584545
  Cites Adaptive NAD (reference 19) as related online IDS work, describing its two-layer design and dynamic thresholds.
### Criticism and follow-up
 
Our literature review found implementation criticism about the released code:
GitHub issue [#1 "Missing LossDatabase"](https://github.com/MyLearnCodeSpace/Adaptive-NAD/issues/1) reports it is incomplete,
and we found more problems (missing loaders, an undefined variable that crashes the Random Forest step). These are the Step 1 fixes listed above.
 
### How this fits together
 
VAE (2013) supplies the anomaly score → AOC-IDS (2024) shows online pseudo-labeling for intrusion detection →
Adaptive NAD combines them with adaptive dual thresholds and a second-layer classifier → MRMamba (2025) and MVC-IDF (2026) treat it as a baseline and as related work.
No paper we found tests whether its self-labeling can be poisoned, which is the gap our project explores.
 
All papers were checked to exist (arXiv / Crossref), and each citation link was checked in the actual paper text or reference list.
AI was used to find and summarize them; the checks and the two AI errors we caught are logged in [AI_AUDIT.md](AI_AUDIT.md).

## Additional Research: Dynamic Low-Loss Filtering

**Contributor:** Jalen Stewart (Student Researcher)

This research investigates whether dynamically adjusting
low-loss filtering strength can improve the trade-off between
poisoning resistance and legitimate traffic retention.

The proposed method selects between q = 5, q = 10, and q = 20
based on the concentration of unusually low losses within
incoming adaptation batches.

Initial seed-0 experiments reduced poison acceptance from
87.36% without filtering to 59.33% with dynamic filtering.
Dynamic filtering also rejected less legitimate traffic than
static q = 20, although it accepted more poison.

These findings are preliminary and require additional validation
across random seeds and pretraining configurations.

For implementation details, methodology, baseline measurements,
experimental results, and limitations, see the
[Dynamic Filtering Research Documentation](research/README.md).
