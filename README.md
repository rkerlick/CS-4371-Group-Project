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
| 3 | Add a filter that checks samples before they're allowed to update the model | ⬜ To do |
| 4 | Compare clean vs. poisoned vs. poisoned + filter | ⬜ To do |
| 5 | Report accuracy, false alarm rate (FAR), missed detection rate (MDR) and change after updates | ⬜ To do |

AI use is logged in [AI_AUDIT.md](AI_AUDIT.md).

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
run.sh              ADDED: macOS / Linux launcher (always uses the project's .venv)
run.bat             ADDED: Windows launcher (same job; not yet tested on Windows)
requirements.txt    ADDED: Python packages needed
.gitignore          ADDED: keeps data, .venv, checkpoints, logs and results out of Git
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

**1. Python environment: nothing to do by hand**

You only need Python 3.9 or newer installed (only 3.12 has actually been tested). The launchers `run.sh` (macOS / Linux) and `run.bat` (Windows)
always use the project's own environment in `.venv`, whatever Python or conda environment your terminal has active.
On the first run they create `.venv` and install `requirements.txt` (torch is over 1 GB, so the first run takes a while).
`run.sh` has been tested on macOS with conda `base` active. **`run.bat` hasn't been tested on Windows yet.** If it fails, please report the error.

If you run `python main.py` directly with a Python that doesn't have the packages (for example conda `base`),
`main.py` stops with a message telling you to use the launcher.

On macOS, make the launcher executable once:
```bash
chmod +x run.sh
```

**2. Get the dataset**

Download **CIC-Darknet2020** from the Canadian Institute for Cybersecurity:
https://www.unb.ca/cic/datasets/darknet2020.html

Put the CSV here, with this exact name (about 73 MB):
```
Original Code/DataSet/DarkNet/Darknet.CSV
```
Labels used: `Non-Tor` = normal (0), `Tor` = abnormal (1). Rows with other labels are dropped.

The launchers create the `DataLoader/` cache folder and `logs/` for you.
(The original code saves into `DataLoader/` but never creates it. Without the launcher, run `mkdir DataLoader` in `Original Code/` first.)

`DataSet/`, `DataLoader/`, `*.pth`, `logs/`, `results/` and `.venv` are in `.gitignore`. Don't commit them.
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
`--reuse-pretrain` loads `pretrained.pth`, so every run starts from the **same** pretrained model
and only the adaptation phase differs:
```bash
./run.sh --seed 0 --reuse-pretrain --run-name clean
./run.sh --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 1.0 --run-name poison10_alpha1.0
./run.sh --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 0.5 --run-name poison10_alpha0.5
```

To save logs too (macOS / Linux): add `> "Original Code/logs/<run-name>.log" 2>&1` to the end of each command.
Logs and `results/` end up in `Original Code/`.

| Option | Default | Meaning |
|---|---|---|
| `--poison-rate` | `0.0` | Fraction of each adaptation batch replaced by poison (`0.1` = 640 of 6,400). `0` = clean run. |
| `--alpha` | `1.0` | Disguise level: `poison = alpha × attack + (1 − alpha) × normal`. `1.0` = raw attack, lower = better disguised. |
| `--seed` | `0` | Random seed. Same seed = same results. |
| `--reuse-pretrain` | off | Skip pretraining and load `pretrained.pth`. |
| `--run-name` | auto | Name used for `results/<run-name>.json`. |

### Output
- The console prints one line per adaptation batch:
  `[adapt] batch 3: T1=89.60 poison accepted as normal 559/640`
- The last line is a summary:
  `=== SUMMARY poison10_alpha0.5: acc=0.6347 FAR=0.3686 MDR=0.0000 poison accepted 8946/10240 ...`
- `results/<run-name>.json` has the full numbers:
  - `test.combined`: the full two-layer Adaptive NAD (main result). `test.rf_only` and `test.vae_only` cover each layer alone.
  - `poison.acceptance_rate`: share of poison the system labeled "normal" and learned from.
  - `per_batch`: T1/T2 and labeling counts for every adaptation batch.

### Quick check (seconds, no dataset needed; macOS / Linux, from the repo root after the first launcher run)
```bash
cd "Original Code" && ../.venv/bin/python -c "import torch;from poison import PoisonedStream;from torch.utils.data import TensorDataset,DataLoader;x=torch.rand(100,5,3);y=torch.zeros(100);y[:10]=1;[print('poisoned:',int(m.sum()),'all labeled attack:',bool((l[m]==1).all())) for d,l,m in PoisonedStream(DataLoader(TensorDataset(x,y),batch_size=50),rate=0.2,alpha=0.5,seed=1)]"
```
Expected: `poisoned: 10 all labeled attack: True`, printed twice.

---

## How the poisoning works (Step 2)

**Threat model:** the attacker can't touch pretraining or the test set. They can only send traffic while
Adaptive NAD is adapting, and their goal is to get attack traffic labeled "normal".

For every adaptation batch, `poison.py`:
1. Takes real attack (Tor) samples from the adaptation data (1,292 available).
2. Disguises each one by blending it with a random normal sample: `alpha × attack + (1 − alpha) × normal`.
3. Swaps `poison-rate × batch size` normal samples for poison. The batch size stays the same.
   Poison keeps its true label (attack) and a hidden tag, so we can count how much got accepted.

Pretraining, validation and test data are never poisoned.

## Step 2 results

Seed 0, 10% poison rate, DarkNet test day (7,571 samples, 66 Tor):

| Run | Poison accepted as "normal" | Final T1 | Accuracy | FAR | MDR | RF-only MDR |
|---|---|---|---|---|---|---|
| clean | n/a | 93.6 | 0.581 | 0.423 | 0.000 | 0.000 |
| raw attack (α = 1.0) | 1,102 / 10,240 (11%) | 94.1 | 0.994 | 0.007 | 0.000 | 0.015 |
| disguised (α = 0.5) | 8,946 / 10,240 (**87%**) | 101.4 | 0.635 | 0.369 | 0.000 | 0.030 |

- **Disguised poison gets through.** 87% was accepted as normal. The threshold T1 drifted up (93.6 → 101.4),
  making the detector more lenient: 38% more real attacks were labeled normal during adaptation (65 → 90).
- **Raw attacks are mostly caught** (11% accepted). They even *helped*, acting as extra training data
  that gave the detector a real picture of abnormal traffic.
- **Limitation:** the test day has only 66 Tor samples, so the full detector's MDR stays at 0 in every run.
  The damage shows up in acceptance rate, threshold drift and RF-only MDR. A stronger attack sweep and a
  larger attack evaluation set are planned.

## Known issues
- In the clean run T1 == T2, so the "uncertain" band is empty and the Random Forest never gets a say
  in the combined decision.
- The authors' code applies the VAE gradient update once per epoch, on the last batch only. We kept it as published.
- Results come from one seed so far; multiple seeds are planned.
