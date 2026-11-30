"""Run small examples with the benchmark helpers and display archived findings."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent


def live_demo():
    import torch

    from filter import LowLossFilter
    from LossDatabase import LossDatabase
    from poison import PoisonedStream

    print("\nLive execution on illustrative inputs (no neural-network scoring)")
    database = LossDatabase(max_size=2)
    for loss in (100, 100):
        database.add_loss(loss, 0)
    before = database.get_threshold_normal_losses()
    losses = (50, 50, 101)
    labels = [int(loss > before) for loss in losses]
    for loss, label in zip(losses, labels):
        database.add_loss(loss, label)
    after = database.get_threshold_normal_losses()
    print(f"T1 {before:.2f} -> {after:.2f}; losses {losses} -> pseudo-labels {labels} (0 normal)")

    base = torch.tensor([[0.0]] * 4 + [[10.0]]).reshape(5, 1, 1)
    truth = torch.tensor([0, 0, 0, 0, 1])
    stream = PoisonedStream([(base, truth)], rate=0.2, alpha=0.5, seed=0)
    windows, labels, mask = next(iter(stream))
    print(f"Synthetic replacements: {int(mask.sum())}/5; blended value {windows[mask].item():g}; "
          f"simulation label {labels[mask].item()}; original Tor value {windows[4].item():g}")

    low = LowLossFilter(q=10)
    low.seed(range(1, 101))
    cut = low.cutoff()
    print(f"Low-loss q=10 cutoff {cut:.1f}; rejects 5={low.rejects(5, cut)}, "
          f"50={low.rejects(50, cut)}")


def archive_demo():
    archive = ROOT / "reproducibility"
    subprocess.run([sys.executable, "-B", str(archive / "scripts/reproduce.py"), "verify"], check=True)
    with (archive / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["series"] == "seed0"]
    cases = {(r["filter"], float(r["filter_q"]) if r["filter"] == "lowloss" else 0,
              r["poisoned"] == "True"): r for r in rows}
    print("\nArchived seed-0 comparisons (not computed in the live example)")
    print(f"{'Policy':<12} {'Condition':<9} {'Poison normal':>13} {'Tor normal':>10} "
          f"{'T1':>7} {'Normal rejected':>15} {'FAR':>7} {'MDR':>7} {'Accuracy':>8}")
    for mode, q in (("none", 0), ("lowloss", 5), ("lowloss", 10), ("lowloss", 20)):
        for poisoned in (False, True):
            row = cases[mode, q, poisoned]
            policy = "none" if not q else f"low-loss {q}"
            condition = "poisoned" if poisoned else "clean"
            count = f'{row["poison_accepted"]}/{row["poison_total"]}' if poisoned else "-"
            print(f"{policy:<12} {condition:<9} {count:>13} {row['genuine_tor_labeled_normal']:>10} "
                  f"{float(row['final_T1']):>7.2f} {float(row['genuine_normal_rejection_rate']):>15.2%} "
                  f"{float(row['test_FAR']):>7.2%} {float(row['test_MDR']):>7.2%} "
                  f"{float(row['test_accuracy']):>8.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-only", action="store_true", help="Skip live examples and use only the standard library")
    args = parser.parse_args()
    if not args.archive_only:
        live_demo()
        sys.stdout.flush()
    archive_demo()


if __name__ == "__main__":
    main()
