"""Build an offline visual demo from the verified Adaptive NAD archive."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "reproducibility"
POLICIES = {"none": "No filter", "5": "Low-loss q=5", "10": "Low-loss q=10", "20": "Low-loss q=20"}


def read_rows(name):
    with (ARCHIVE / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def heldout_metrics(confusion):
    tn, fp, fn, tp = (confusion[key] for key in ("tn", "fp", "fn", "tp"))
    return {
        "far": fp / (fp + tn),
        "mdr": fn / (fn + tp),
        "accuracy": (tn + tp) / (tn + fp + fn + tp),
    }


def load_comparisons(rows, results):
    comparisons = {key: {"label": title} for key, title in POLICIES.items()}
    for row in rows:
        if row["series"] != "seed0" or row["filter"] not in ("none", "lowloss"):
            continue
        key = "none" if row["filter"] == "none" else row["filter_q"]
        if key not in comparisons:
            continue
        condition = "poisoned" if row["poisoned"] == "True" else "clean"
        raw = results[row["run"]]
        batches = raw["per_batch"]
        comparisons[key][condition] = {
            "poisonAccepted": sum(b["poison_labeled_normal"] for b in batches),
            "poisonTotal": sum(b["poison_total"] for b in batches),
            "poisonRejected": sum(b["filter_rejected_poison"] for b in batches),
            "normalRejected": sum(b["filter_rejected_real_normal"] for b in batches),
            "normalTotal": sum(b["real_normal_total"] for b in batches),
            "torNormal": sum(b["real_attack_labeled_normal"] for b in batches),
            "torTotal": sum(b["real_attack_total"] for b in batches),
            **heldout_metrics(raw["test"]["combined"]),
            "finalT1": raw["final_T1"],
            "batches": [
                {"t1": b["T1"], "cutoff": b["filter_cutoff"],
                 "torNormal": b["real_attack_labeled_normal"], "poisonAccepted": b["poison_labeled_normal"],
                 "normalRejected": b["filter_rejected_real_normal"]}
                for b in batches
            ],
        }
    for policy, record in comparisons.items():
        if not all(record.get(condition, {}).get("batches") for condition in ("clean", "poisoned")):
            raise ValueError(f"Missing a matched archived pair for {policy}")
        if len(record["clean"]["batches"]) != len(record["poisoned"]["batches"]):
            raise ValueError(f"Batch counts differ for {policy}")
    return list(comparisons.values())


def load_robustness():
    changes = {
        (r["series"], r["seed"], r["checkpoint_seed"], r["filter"]): int(r["poison_delta_tor_labeled_normal"])
        for r in read_rows("paired_effects.csv")
        if r["filter"] == "none" or (r["filter"] == "lowloss" and float(r["q"]) == 10)
    }
    cases = [
        ("Seed 0", "seed0", "0", "0"),
        ("Fixed checkpoint, seed 1", "fixed_checkpoint", "1", "0"),
        ("Fixed checkpoint, seed 2", "fixed_checkpoint", "2", "0"),
        ("Fresh checkpoint, seed 1", "seed_specific_checkpoint", "1", "1"),
        ("Fresh checkpoint, seed 2", "seed_specific_checkpoint", "2", "2"),
    ]
    return [[label, changes[series, seed, checkpoint, "none"], changes[series, seed, checkpoint, "lowloss"]]
            for label, series, seed, checkpoint in cases]


def summarize_archive(rows, results):
    counts = {name: raw["test"]["combined"] for name, raw in results.items()}
    metrics = {name: heldout_metrics(confusion) for name, confusion in counts.items()}
    baselines = {(r["series"], r["adaptation_seed"], r["poisoned"]): metrics[r["run"]]["accuracy"]
                 for r in rows if r["filter"] == "none"}
    accuracy_improvements = [
        r["poisoned"] for r in rows
        if r["filter"] == "lowloss" and metrics[r["run"]]["accuracy"]
        > baselines[r["series"], r["adaptation_seed"], r["poisoned"]]
    ]
    far = [m["far"] for m in metrics.values()]
    return {
        "runs": len(results),
        "noMissRuns": sum(c["fn"] == 0 for c in counts.values()),
        "heldoutTor": sorted({c["tp"] + c["fn"] for c in counts.values()}),
        "closedBands": sum(r["final_T1"] == r["final_T2"] for r in results.values()),
        "farRange": [min(far), max(far)],
        "cleanAccuracyGains": accuracy_improvements.count("False"),
        "poisonedAccuracyGains": accuracy_improvements.count("True"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "index.html")
    args = parser.parse_args()
    subprocess.run([sys.executable, "-B", str(ARCHIVE / "scripts" / "reproduce.py"), "verify"], check=True)
    rows = read_rows("summary.csv")
    results = {
        row["run"]: json.loads((ARCHIVE / row["raw_result"]).read_text(encoding="utf-8"))
        for row in rows
    }
    payload = {
        "comparisons": load_comparisons(rows, results),
        "paired": load_robustness(),
        "archive": summarize_archive(rows, results),
    }
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (ROOT / "dashboard.template.html").read_text(encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("__BENCHMARK_DATA__", data, 1), encoding="utf-8", newline="\n")
    print(f"Open {args.output.resolve()}")


if __name__ == "__main__":
    main()
