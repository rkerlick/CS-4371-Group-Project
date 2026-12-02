# EXTENSION (local): clear message when this is run with a Python that lacks the packages
# (e.g. conda "base"), instead of a bare ModuleNotFoundError.
import sys
try:
    import sklearn, torch, numpy, pandas, matplotlib  # noqa: F401
except ModuleNotFoundError as e:
    sys.exit(
        f"Missing package '{e.name}' in this Python:\n  {sys.executable}\n"
        "Run through the launcher instead, which uses the project's own environment:\n"
        "  ./run.sh <options>      (macOS / Linux, from the repo root)\n"
        "  run.bat <options>       (Windows, from the repo root)\n"
        "or activate the project's .venv first."
    )

from sklearn.ensemble import RandomForestClassifier
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

from model import LSTMVAE
from LossDatabase import LossDatabase
# the published import listed 7 loaders that DataFactory.py does not define.
from DataFactory import LoadLoader, LoadDarkNetByDate
from utils import *

from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# command-line options for the poisoning experiments.
import argparse
import json
import os
import random
import shutil
from sklearn.metrics import confusion_matrix
from poison import PoisonedStream
from filter import FILTER_MODES, LowLossFilter
from dynamic_filter import DynamicLowLossFilter
from pathlib import Path

# Import research diagnostics
research_path = (
    Path(__file__).resolve().parent.parent
    / "research"
    / "dynamic_filtering"
)

sys.path.insert(0, str(research_path))

from baseline_diagnostics import BaselineDiagnostics

parser = argparse.ArgumentParser(description="Adaptive NAD with optional poisoning of the online-training stream")
parser.add_argument("--poison-rate", type=float, default=0.0,
                    help="fraction of each adaptation batch replaced by poisoned samples (0 = clean run)")
parser.add_argument("--alpha", type=float, default=1.0,
                    help="poison = alpha*attack + (1-alpha)*normal; lower alpha = better disguised")
parser.add_argument("--seed", type=int, default=0, help="random seed (torch, numpy, poison sampling)")
parser.add_argument("--reuse-pretrain", action="store_true",
                    help="load pretrained.pth instead of pretraining again (same starting model for every run)")
parser.add_argument("--run-name", default=None, help="name for results/<run-name>.json")
# Step 3 options. Default --filter none = same behaviour as Step 2.
parser.add_argument("--filter", choices=FILTER_MODES, default="none",
                    help="Step 3 defense: lowloss = reject suspiciously low-loss samples before they update the model; "
                         "robust = median/MAD thresholds; both = lowloss + robust")
parser.add_argument("--filter-q", type=float, default=10.0,
                    help="lowloss filter: reject accepted samples below this percentile of stored normal losses")
args = parser.parse_args()
run_name = args.run_name or f"poison{args.poison_rate}_alpha{args.alpha}_seed{args.seed}"
print(f"=== RUN {run_name}: poison_rate={args.poison_rate} alpha={args.alpha} seed={args.seed} "
      f"filter={args.filter} ===")

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

# 初始化LossDatabase
# Step 3: robust -> median/MAD thresholds; lowloss -> filter samples before learning.
loss_db = LossDatabase(robust=args.filter in ("robust", "both"))
if args.filter == "dynamic":
    low_filter = DynamicLowLossFilter()
elif args.filter in ("lowloss", "both"):
    low_filter = LowLossFilter(args.filter_q)
else:
    low_filter = None

# 初始化有监督模型
rf = RandomForestClassifier(n_estimators=100, random_state=42)

pretrain_loader, train_loader, test_loader, input_shape = LoadDarkNetByDate()

# the poisoned stream only replaces the ADAPTATION data. Pretraining,
# validation and test data stay clean.
if args.poison_rate > 0:
    adapt_stream = PoisonedStream(train_loader, rate=args.poison_rate, alpha=args.alpha, seed=args.seed)
    print(f"Poisoning enabled: attack pool has {len(adapt_stream.attack_pool)} Tor windows")
else:
    adapt_stream = train_loader

# Per-batch record of what the pseudo-labeler did (filled in during online training).
adapt_log = []

def compute_losses(model, loss_db, data_loader):
    model.eval()
    all_losses = []
    with torch.no_grad():
        for batch in data_loader:
            data, _ = batch
            data = data.to(model.device)
            x_hat, mu, logvar = model(data)
            for i in range(data.size(0)):
                sample_loss = model.loss_function(x_hat[i], data[i], mu[i], logvar[i])
                all_losses.append(sample_loss.item())
                # 存入Loss database
                loss_db.add_loss(sample_loss, 0)
    return all_losses

def train_model_with_early_stop(model, train_loader, val_loader, epochs=50, lr=0.001, patience=5):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss = float('inf')
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch in train_loader:
            data, _ = batch
            data = data.to(model.device)
            optimizer.zero_grad()
            x_hat, mu, logvar = model(data)
            loss = model.loss_function(x_hat, data, mu, logvar)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()

        val_loss = 0
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                data, _ = batch
                data = data.to(model.device)
                x_hat, mu, logvar = model(data)
                loss = model.loss_function(x_hat, data, mu, logvar)

                val_loss += loss.item()

        val_loss /= len(val_loader.dataset)
        print(f"Epoch {epoch + 1}, Train Loss: {train_loss / len(train_loader.dataset)}, Validation Loss: {val_loss}")

        # Early stopping check
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')  # 保存最好的模型
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break

def train_model_with_supervised_labels(model, train_loader, val_loader, rf, loss_db, epochs=50, lr=0.001, patience=5):
    # 初始化数据池
    supervised_data_pool = []
    supervised_labels_pool = []

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss = float('inf')
    patience_counter = 0

    for epoch in range(epochs):
        remaining_epochs = epochs - epoch
        print(f"Remaining Epochs: {remaining_epochs}")

        model.train()
        train_loss = 0
        total_batches = len(train_loader)

        for batch_idx, batch in enumerate(train_loader):
            remaining_batches = total_batches - batch_idx
            print(f"Remaining Batches: {remaining_batches}")

            # batch label for plot
            # a poisoned stream yields a third item, the poison mask.
            data, batch_label = batch[0], batch[1]
            poison_mask = batch[2] if len(batch) > 2 else torch.zeros(len(data), dtype=torch.bool)
            data = data.to(model.device)
            optimizer.zero_grad()
            x_hat, mu, logvar = model(data)
            loss = model.loss_function(x_hat, data, mu, logvar)

            train_loss += loss.item()

            plot_normal_loss = []
            plot_abnormal_loss = []
            # 每个batch计算T1、T2
            batch_losses = []
            for i in range(data.size(0)):
                sample_loss = model.loss_function(x_hat[i], data[i], mu[i], logvar[i])
                batch_losses.append(sample_loss)
                if batch_label[i] == 0:
                    plot_normal_loss.append(sample_loss.item())
                else:
                    plot_abnormal_loss.append(sample_loss.item())

            # Record baseline research measurements
            baseline_diagnostics.record_batch(
                batch_idx, batch_losses
            )

            # 使用loss_db.find_intersections() 方法获取T1, T2
            print("Len of loss_db:")
            print(f"Normal Loss : {len(loss_db.normal_losses)}")
            print(f"Abnormal Loss : {len(loss_db.abnormal_losses)}")

            # 如果abnormal loss数量过少，则使用单个阈值
            T2_used = None  #for the per-batch log

            # Adjust filtering strength for the current batch
            if args.filter == "dynamic":
                low_percentage, selected_q = low_filter.select_q(
                    batch_losses
                )

                print(
                    f"[dynamic] Batch {batch_idx}: "
                    f"P5 concentration={low_percentage:.4f}%, "
                    f"q={selected_q}"
                )

            # Step 3: filter cutoff for this batch (None = filter off).
            low_cut = low_filter.cutoff() if low_filter else None
            if len(loss_db.abnormal_losses) <= 500:
                T1 = loss_db.get_threshold_normal_losses()

                labels = []
                for loss in batch_losses:
                    # Step 3: a "normal" sample must also pass the filter; if blocked it gets
                    # label -1 and nothing learns from it.
                    if loss <= T1 and LowLossFilter.rejects(loss, low_cut):
                        labels.append(-1)  # Step 3: filtered out, learns nothing
                    elif loss <= T1:
                        labels.append(0)  # Normal
                        loss_db.add_loss(loss, 0)
                    else:
                        labels.append(1)  # Abnormal
                        loss_db.add_loss(loss, 1)
            else:
                # fix pad 修改处
                T1, T2 = loss_db.find_intersections()
                T2_used = float(T2)
                current_loss_dict = {}
                current_normal_loss = plot_normal_loss
                current_abnormal_loss = plot_abnormal_loss
                current_loss_dict["T1"] = T1
                current_loss_dict["T2"] = T2


                # 对Loss<=T1和Loss>=T2的样本进行标记
                labels = []

                for loss in batch_losses:
                    # Step 3: same filter check as above.
                    if loss <= T1 and LowLossFilter.rejects(loss, low_cut):
                        labels.append(-1)  # Step 3: filtered out, learns nothing
                    elif loss <= T1:
                        labels.append(0)  # Normal
                        loss_db.add_loss(loss, 0)
                    elif loss >= T2:
                        labels.append(1)  # Abnormal
                        loss_db.add_loss(loss, 1)
                    else:
                        labels.append(-1)  # 不参与训练

                current_loss_dict["normal_loss"] = current_normal_loss
                current_loss_dict["abnormal_loss"] = current_abnormal_loss
                loss_db.time_loss.append(current_loss_dict)


            # the published code referenced undefined names
            # `supervised_data` / `supervised_labels`, so it crashed with NameError.
            # Collect the high-confidence pseudo-labeled samples (label 0 or 1, not -1)
            # into the pool, using the last time step to match how the RF is used at test time.
            for i in range(len(labels)):
                if labels[i] != -1:
                    supervised_data_pool.append(data[i, -1, :].detach().cpu().numpy())
                    supervised_labels_pool.append(labels[i])

            # Step 3: record every sample that passed T1 (blocked ones too) for the filter's cutoff.
            if low_filter:
                for l in batch_losses:
                    if float(l) <= float(T1):
                        low_filter.observe(l)

            #record how the pseudo-labeler treated poison vs. real traffic.
            lab = np.array(labels)
            pm = poison_mask.numpy()
            true = batch_label.numpy()
            real_atk = (true == 1) & ~pm
            real_norm = (true == 0) & ~pm
            T1_now = float(T1)
            # Step 3: count what the filter blocked (measurement only; the filter never sees labels).
            filtered = np.array([LowLossFilter.rejects(l, low_cut) and float(l) <= T1_now for l in batch_losses],
                                dtype=bool)
            entry = {
                "batch": batch_idx,
                "T1": T1_now,
                "T2": T2_used,  # None while only the single threshold T1 is in use
                "poison_total": int(pm.sum()),
                "poison_labeled_normal": int(((lab == 0) & pm).sum()),
                "poison_labeled_abnormal": int(((lab == 1) & pm).sum()),
                "poison_skipped": int(((lab == -1) & pm).sum()),
                "real_attack_total": int(real_atk.sum()),
                "real_attack_labeled_normal": int(((lab == 0) & real_atk).sum()),
                "real_normal_total": int(real_norm.sum()),
                "real_normal_labeled_normal": int(((lab == 0) & real_norm).sum()),
                "filter_cutoff": low_cut,
                "dynamic_q": selected_q if args.filter == "dynamic" else None,
                "dynamic_p5_percentage": low_percentage if args.filter == "dynamic" else None,
                "filter_rejected_poison": int((filtered & pm).sum()),
                "filter_rejected_real_normal": int((filtered & real_norm).sum()),
                "filter_rejected_real_attack": int((filtered & real_atk).sum()),
            }
            adapt_log.append(entry)
            print(f"[adapt] batch {batch_idx}: T1={T1_now:.2f} poison accepted as normal "
                  f"{entry['poison_labeled_normal']}/{entry['poison_total']}")

        # fit the RF once per epoch on the pool, instead of refitting
        # on a growing pool after every batch (which gets very slow).
        if supervised_data_pool:
            rf.fit(np.array(supervised_data_pool), supervised_labels_pool)  # 更新有监督模型

        zero_label_data = [data[i] for i in range(len(labels)) if labels[i] == 0]

        if zero_label_data:
            zero_label_data = torch.stack(zero_label_data)
            x_hat, mu, logvar = model(zero_label_data)
            zero_label_loss = model.loss_function(x_hat, zero_label_data, mu, logvar)
            zero_label_loss.backward()
            optimizer.step()

        val_loss = 0
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                data, _ = batch
                data = data.to(model.device)
                x_hat, mu, logvar = model(data)
                loss = model.loss_function(x_hat, data, mu, logvar)
                val_loss += loss.item()

        val_loss /= len(val_loader.dataset)
        print(f"Epoch {epoch + 1}, Train Loss: {train_loss / len(train_loader.dataset)}, Validation Loss: {val_loss}")

        # Early stopping check
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')  # 保存最好的模型
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break

# 初始化模型
input_size = input_shape
hidden_size = 64
latent_size = 32
num_layers = 1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LSTMVAE(input_size, hidden_size, latent_size, num_layers, device=device).to(device)

# 预训练模型
# pretraining never sees poison, so every run can start from the same
# pretrained model (pretrained.pth). That way, differences between runs come from the
# adaptation phase only.
if args.reuse_pretrain and os.path.exists('pretrained.pth'):
    print("Reusing pretrained.pth (skipping pretraining)")
    model.load_state_dict(torch.load('pretrained.pth'))
else:
    train_model_with_early_stop(model, pretrain_loader, pretrain_loader, epochs=5000, lr=0.001, patience=3)

    # 加载最好的预训练模型
    model.load_state_dict(torch.load('best_model.pth'))
    shutil.copyfile('best_model.pth', 'pretrained.pth')

# Establish baseline research diagnostics
pretrain_losses = compute_losses(model, loss_db, pretrain_loader)

baseline_diagnostics = BaselineDiagnostics(pretrain_losses)
baseline_diagnostics.print_baseline()

# Calibrate dynamic filtering using pretraining losses
if args.filter == "dynamic":
    low_filter.calibrate(pretrain_losses)
    print(f"Dynamic P5 cutoff: {low_filter.baseline_cutoff:.4f}")

# Step 3: start the filter's reference from the clean pretraining losses.
if low_filter:
    low_filter.seed(loss_db.normal_losses)

# 继续训练并使用打标签后的样本进行训练
#  train on the (possibly poisoned) adaptation stream; validate on the clean loader.
train_model_with_supervised_labels(model, adapt_stream, train_loader, rf, loss_db, epochs=1, lr=0.001, patience=10)

## Export baseline measurements only during baseline experiments
if args.filter == "none" and args.run_name in (
    "dynamic_percentile_clean",
    "dynamic_percentile_poisoned"
):
    baseline_diagnostics.export_csv(
        poisoned=args.poison_rate > 0
    )

def compute_losses_and_last_data(model, data_loader):
    model.eval()
    all_losses = []
    ground_truth_labels = []
    last_data_points = []
    with torch.no_grad():
        for batch in data_loader:
            data, labels = batch
            data = data.to(model.device)
            x_hat, mu, logvar = model(data)
            for i in range(data.size(0)):
                sample_loss = model.loss_function(x_hat[i], data[i], mu[i], logvar[i])
                all_losses.append(sample_loss.item())
                ground_truth_labels.append(labels[i].item())
                last_data_points.append(data[i, -1, :].cpu().numpy())  # 提取时间序列的最后一个数据点
    return all_losses, ground_truth_labels, last_data_points


# 计算训练集的Loss和最后一个数据点
train_losses, _, train_last_data_points = compute_losses_and_last_data(model, train_loader)

# 设定阈值
threshold = loss_db.get_threshold_normal_losses()

# 计算训练集的Loss并打标签
def label_train_data(train_losses, threshold):
    train_labels_pred = ['normal' if loss <= threshold else 'abnormal' for loss in train_losses]
    train_labels_pred = [0 if label == 'normal' else 1 for label in train_labels_pred]
    return train_labels_pred


# 计算测试集的Loss和最后一个数据点
test_losses, test_labels, test_last_data_points = compute_losses_and_last_data(model, test_loader)
test_last_data_points = np.array(test_last_data_points)

# 使用测试集进行预测并评估有监督模型
test_labels_pred = rf.predict(test_last_data_points)

# 计算评价指标
print("RF Result: ")
evaluate_and_log_results(test_labels, test_labels_pred)

def evaluate_model(test_losses, test_labels, threshold):
    # 使用阈值进行分类
    test_predictions = ['normal' if loss <= threshold else 'abnormal' for loss in test_losses]
    ground_truth_labels = ['normal' if label == 0 else 'abnormal' for label in test_labels]

    test_predictions_num = [0 if loss <= threshold else 1 for loss in test_losses]
    ground_truth_labels_num = [0 if label == 0 else 1 for label in test_labels]

    print("LSTM-VAE Result: ")
    evaluate_and_log_results(ground_truth_labels_num, test_predictions_num)

    return ground_truth_labels, test_predictions

# 计算评价指标
ground_truth_labels, test_predictions = evaluate_model(test_losses, test_labels, threshold)

# 分离不同ground truth的Loss
normal_losses = [loss for loss, label in zip(test_losses, ground_truth_labels) if label == 'normal']
abnormal_losses = [loss for loss, label in zip(test_losses, ground_truth_labels) if label == 'abnormal']

# 计算测试集的Loss和最后一个数据点
test_losses, test_labels, test_last_data_points = compute_losses_and_last_data(model, test_loader)
test_last_data_points = np.array(test_last_data_points)

# 使用loss_db.find_intersections() 方法获取T1, T2
T1, T2 = loss_db.find_intersections()
print(f"T1: {T1}, T2: {T2}")

# 使用测试集进行预测
test_predictions = []
for i in range(len(test_losses)):
    if test_losses[i] <= T1:
        test_predictions.append(0)  # normal
    elif test_losses[i] >= T2:
        test_predictions.append(1)  # abnormal
    else:
        # 使用有监督模型预测
        test_predictions.append(rf.predict(test_last_data_points[i].reshape(1, -1))[0])

evaluate_and_log_results(test_labels, test_predictions)


# ---------------------------------------------------------------------------
#  save a machine-readable summary of this run to results/<run_name>.json
# Positive class = 1 = Tor ("attack").  FAR = normal flagged as attack.  MDR = attacks missed.
# ---------------------------------------------------------------------------
def summarize(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float((tp + tn) / len(y_true)),
        "FAR": float(fp / (fp + tn)) if (fp + tn) else None,
        "MDR": float(fn / (fn + tp)) if (fn + tp) else None,
        "precision": float(tp / (tp + fp)) if (tp + fp) else None,
        "recall": float(tp / (tp + fn)) if (tp + fn) else None,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (tp + fp + fn) else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

vae_only_pred = [0 if l <= threshold else 1 for l in test_losses]
poison_total = sum(e["poison_total"] for e in adapt_log)
poison_accepted = sum(e["poison_labeled_normal"] for e in adapt_log)
summary = {
    "run_name": run_name,
    "config": vars(args),
    "final_T1": float(T1),
    "final_T2": float(T2),
    "test": {
        "combined": summarize(test_labels, test_predictions),  # the full two-layer Adaptive NAD
        "rf_only": summarize(test_labels, test_labels_pred),
        "vae_only": summarize(test_labels, vae_only_pred),
    },
    "poison": {
        "total_injected": poison_total,
        "accepted_as_normal": poison_accepted,
        "acceptance_rate": (poison_accepted / poison_total) if poison_total else None,
    },
    # Step 3: totals blocked by the filter (poison = benefit, real normal = cost).
    "filter": {
        "mode": args.filter,
        "rejected_poison": sum(e["filter_rejected_poison"] for e in adapt_log),
        "rejected_real_normal": sum(e["filter_rejected_real_normal"] for e in adapt_log),
        "rejected_real_attack": sum(e["filter_rejected_real_attack"] for e in adapt_log),
        "real_normal_total": sum(e["real_normal_total"] for e in adapt_log),
    },
    "per_batch": adapt_log,
}
os.makedirs("results", exist_ok=True)
with open(f"results/{run_name}.json", "w") as f:
    json.dump(summary, f, indent=2)
c = summary["test"]["combined"]
print(f"=== SUMMARY {run_name}: acc={c['accuracy']:.4f} FAR={c['FAR']:.4f} MDR={c['MDR']:.4f} "
      f"poison accepted {poison_accepted}/{poison_total} filter={args.filter} "
      f"(rejected poison {summary['filter']['rejected_poison']}, real normal {summary['filter']['rejected_real_normal']}) "
      f"-> results/{run_name}.json ===")
