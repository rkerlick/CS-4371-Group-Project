import csv
import hashlib
import json
import math
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
SOURCE = STUDY.parent.parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest().upper()


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def read_log(path):
    data = path.read_bytes()
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    return data.decode(encoding)


def load_case(spec, checkpoints, pretraining=False):
    name = spec["name"]
    raw = STUDY / spec["raw_result"]
    log_path = STUDY / spec["log"]
    checkpoint_hash = checkpoints[spec["checkpoint_seed"]]
    if spec.get("reused"):
        ensure(sha256(raw) == spec["raw_sha256"], f"{name}: reused JSON changed")
        ensure(sha256(log_path) == spec["log_sha256"], f"{name}: reused log changed")
        exit_marker = "Launcher exit: 0"
    else:
        receipt = read_json(STUDY / "receipts" / f"{name}.json")
        ensure(receipt["name"] == name and receipt["exit_code"] == 0, f"{name}: failed process")
        ensure(receipt["command"][3:] == spec["cli_args"], f"{name}: command differs")
        ensure(receipt["checkpoint_sha256"] == checkpoint_hash, f"{name}: wrong checkpoint")
        ensure(receipt["raw_sha256"] == sha256(raw), f"{name}: raw JSON changed")
        ensure(receipt["log_sha256"] == sha256(log_path), f"{name}: log changed")
        exit_marker = "Process exit: 0"

    result = read_json(raw)
    config = result["config"]
    log = read_log(log_path)
    raw_name = result["run_name"]
    ensure(raw_name == (raw.stem if spec.get("reused") else name), f"{name}: wrong run name")
    ensure(f"=== SUMMARY {raw_name}:" in log and exit_marker in log, f"{name}: incomplete log")
    ensure(config["seed"] == spec["adaptation_seed"], f"{name}: wrong adaptation seed")
    ensure(config["reuse_pretrain"] is not pretraining, f"{name}: wrong pretraining policy")
    if pretraining:
        ensure("Reusing pretrained.pth" not in log and "Early stopping triggered" in log,
               f"{name}: missing evidence of fresh pretraining")
        return result

    ensure("Reusing pretrained.pth" in log, f"{name}: missing evidence of checkpoint reuse")
    expected_poison = (0.1, 0.5) if spec["poisoned"] else (0.0, 1.0)
    ensure((config["poison_rate"], config["alpha"]) == expected_poison, f"{name}: invalid poisoning configuration")
    ensure((config["filter"], config["filter_q"]) == (spec["filter"], spec["q"]),
           f"{name}: invalid defense configuration")
    ensure(all(math.isfinite(result[key]) for key in ("final_T1", "final_T2")),
           f"{name}: invalid threshold")
    ensure(result["final_T1"] <= result["final_T2"], f"{name}: crossed thresholds")

    batches = result["per_batch"]
    ensure([b["batch"] for b in batches] == list(range(len(batches))), f"{name}: batch order")
    for batch in batches:
        ensure(batch["poison_total"] == sum(batch[key] for key in
               ("poison_labeled_normal", "poison_labeled_abnormal", "poison_skipped")),
               f"{name}: inconsistent poison batch counts")
        ensure(batch["filter_rejected_poison"] <= batch["poison_skipped"],
               f"{name}: rejection exceeds skipped poison")

    def total(key):
        return sum(batch[key] for batch in batches)

    poison = result["poison"]
    filtering = result["filter"]
    ensure(poison["total_injected"] == total("poison_total"), f"{name}: inconsistent poison total")
    ensure(poison["accepted_as_normal"] == total("poison_labeled_normal"), f"{name}: inconsistent poison acceptance")
    ensure((poison["total_injected"] > 0) == spec["poisoned"], f"{name}: wrong poison tally")
    poison_acceptance = ratio(poison["accepted_as_normal"], poison["total_injected"])
    ensure(poison["acceptance_rate"] == poison_acceptance, f"{name}: inconsistent poison acceptance rate")
    for field in ("rejected_poison", "rejected_real_normal", "rejected_real_attack"):
        ensure(filtering[field] == total(f"filter_{field}"), f"{name}: inconsistent filter rejection")
        if spec["filter"] in ("none", "robust"):
            ensure(filtering[field] == 0, f"{name}: unexpected low-loss rejections")
    ensure(filtering["real_normal_total"] == total("real_normal_total"), f"{name}: normal denominator mismatch")

    for metrics in result["test"].values():
        tn, fp, fn, tp = (metrics[key] for key in ("tn", "fp", "fn", "tp"))
        expected = {
            "accuracy": ratio(tn + tp, tn + fp + fn + tp),
            "FAR": ratio(fp, fp + tn),
            "MDR": ratio(fn, fn + tp),
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        }
        ensure(all(metrics[key] == value for key, value in expected.items()),
               f"{name}: metrics do not match confusion counts")

    test = result["test"]["combined"]
    return {
        "run": name, "series": spec["series"], "adaptation_seed": spec["adaptation_seed"],
        "checkpoint_seed": spec["checkpoint_seed"], "checkpoint_sha256": checkpoint_hash,
        "filter": spec["filter"], "filter_q": spec["q"], "poisoned": spec["poisoned"],
        "poison_rate": config["poison_rate"], "alpha": config["alpha"],
        "poison_accepted": poison["accepted_as_normal"], "poison_total": poison["total_injected"],
        "poison_acceptance_rate": poison_acceptance, "poison_rejected": filtering["rejected_poison"],
        "genuine_tor_labeled_normal": total("real_attack_labeled_normal"),
        "genuine_tor_total": total("real_attack_total"),
        "final_T1": result["final_T1"], "final_T2": result["final_T2"],
        "test_accuracy": test["accuracy"], "test_FAR": test["FAR"], "test_MDR": test["MDR"],
        **{key: test[key] for key in ("tn", "fp", "fn", "tp")},
        "genuine_normal_rejected": filtering["rejected_real_normal"],
        "genuine_normal_total": filtering["real_normal_total"],
        "genuine_normal_rejection_rate": ratio(filtering["rejected_real_normal"], filtering["real_normal_total"]),
        "genuine_tor_rejected": filtering["rejected_real_attack"],
        "batches": len(batches), "reused_previous_result": spec["reused"],
        "raw_result": spec["raw_result"], "log": spec["log"],
    }


def paired_results(rows):
    pairs = {}
    for row in rows:
        key = (row["series"], row["adaptation_seed"], row["filter"], row["filter_q"])
        pair = pairs.setdefault(key, {})
        ensure(row["poisoned"] not in pair, f"{key}: duplicate condition")
        pair[row["poisoned"]] = row
    effects = []
    for (series, seed, mode, q), pair in pairs.items():
        if set(pair) != {False, True}:
            continue
        clean, poisoned = (pair[False], pair[True])
        ensure(clean["checkpoint_sha256"] == poisoned["checkpoint_sha256"],
               f"{series} seed {seed} {mode}: unmatched checkpoint")
        effects.append({
            "series": series, "seed": seed, "checkpoint_seed": clean["checkpoint_seed"],
            "filter": mode, "q": q,
            "poison_delta_tor_labeled_normal": poisoned["genuine_tor_labeled_normal"] - clean["genuine_tor_labeled_normal"],
            "poison_delta_final_T1": poisoned["final_T1"] - clean["final_T1"],
            "poison_delta_test_FAR": poisoned["test_FAR"] - clean["test_FAR"],
            "poison_delta_test_MDR": poisoned["test_MDR"] - clean["test_MDR"],
        })
    return effects


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_q_sweep(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    options = [("none", 10), ("lowloss", 5), ("lowloss", 10), ("lowloss", 20)]
    sweep = {(row["filter"], row["filter_q"], row["poisoned"]): row
             for row in rows if row["series"] == "seed0"}
    clean = [sweep[(*option, False)] for option in options]
    poisoned = [sweep[(*option, True)] for option in options]
    x = [0, 5, 10, 20]

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.8), layout="constrained", sharex=True)
    blue, orange = "#22558a", "#ad4900"
    fields = (
        (axes[0, 0], "poison_acceptance_rate", "Injected windows labeled normal (%)", 100, True),
        (axes[0, 1], "genuine_tor_labeled_normal", "Genuine Tor labeled normal (windows)", 1, False),
        (axes[1, 0], "genuine_normal_rejection_rate", "Genuine normal windows rejected (%)", 100, False),
        (axes[1, 1], "test_FAR", "Test false-alarm rate (%)", 100, False),
    )
    for ax, field, label, scale, poisoned_only in fields:
        if not poisoned_only:
            ax.plot(x, [scale * row[field] for row in clean], color=blue,
                    marker="o", linewidth=2, label="Clean")
        ax.plot(x, [scale * row[field] for row in poisoned], color=orange,
                marker="s", linewidth=2, label="Poisoned")
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#d8dfe7")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(x, ["Off", "5", "10", "20"])
    for ax in axes[1]:
        ax.set_xlabel("Low-loss percentile q")
    axes[0, 1].legend(frameon=False)
    fig.suptitle("Low-loss filter trade-offs at seed 0", fontsize=16, weight="bold")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    partial = "--partial" in sys.argv[1:]
    manifest = read_json(STUDY / "manifest.json")
    checkpoints = {}
    for seed in (0, 1, 2):
        path = STUDY / "checkpoints" / f"seed_{seed}.pth"
        if path.exists():
            checkpoints[seed] = sha256(path)
    original = manifest["original_seed0_checkpoint_sha256"]
    ensure(checkpoints[0] == sha256(SOURCE / "pretrained.pth") == original,
           "Original checkpoint changed")
    case_specs = manifest["comparison_runs"]
    rows = [load_case(spec, checkpoints) for spec in case_specs
            if not partial or spec["reused"] or (STUDY / "receipts" / f"{spec['name']}.json").is_file()]
    effects = paired_results(rows)
    if partial:
        print(json.dumps({"comparison_count": len(rows), "runs": rows, "paired_effects": effects}))
        return

    ensure(len(rows) == 28 and len(effects) == 14, "Incomplete matrix")
    ensure(len(set(checkpoints.values())) == 3, "Expected three distinct checkpoints")
    for spec in manifest["pretraining_runs"]:
        load_case(spec, checkpoints, pretraining=True)
    ensure(sha256(SOURCE / "DataSet/DarkNet/Darknet.CSV") == manifest["dataset_sha256"], "Dataset changed")
    for relative, expected in manifest["source_sha256"].items():
        ensure(sha256(STUDY / relative) == expected, f"Source changed: {relative}")
    test_totals = {(row["tn"] + row["fp"], row["fn"] + row["tp"]) for row in rows}
    ensure(len(test_totals) == 1, "Test class counts differ across the matrix")
    ensure(len({row["poison_total"] for row in rows if row["poisoned"]}) == 1, "Poison totals differ")
    ensure(len({row["genuine_tor_total"] for row in rows}) == 1, "Adaptation Tor class counts differ")

    write_csv(STUDY / "summary.csv", rows)
    write_csv(STUDY / "paired_effects.csv", effects)
    report = {
        "comparison_count": len(rows), "pretraining_count": len(manifest["pretraining_runs"]),
        "reused_comparison_count": sum(row["reused_previous_result"] for row in rows),
        "checkpoints": checkpoints, "test_counts": sorted(test_totals),
        "empty_band_count": sum(row["final_T1"] == row["final_T2"] for row in rows),
        "runs": rows, "paired_effects": effects,
    }
    (STUDY / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if "--plot" in sys.argv[1:]:
        plot_q_sweep(rows, STUDY / "filter_tradeoffs.png")
    print("Validated 28 comparison runs and two fresh pretrains; reports written.")


if __name__ == "__main__":
    main()
