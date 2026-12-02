import csv
from pathlib import Path

import numpy as np


class BaselineDiagnostics:
    def __init__(self, pretrain_losses):
        self.percentiles = [5, 10, 15, 20, 25]

        # Calculate fixed baseline cutoffs from pretraining losses
        self.cutoffs = {
            p: float(np.percentile(pretrain_losses, p))
            for p in self.percentiles
        }

        self.pretrain_count = len(pretrain_losses)
        self.records = []

    def print_baseline(self):
        print(f"Pretraining samples: {self.pretrain_count}")

        for p, cutoff in self.cutoffs.items():
            print(f"Baseline P{p}: {cutoff:.4f}")

    def record_batch(self, batch_idx, batch_losses):
        # Convert loss tensors into numerical values
        loss_values = np.array([
            loss.detach().item() for loss in batch_losses
        ])

        record = {
            "batch": batch_idx,
            "sample_count": len(loss_values)
        }

        # Calculate percentage of samples below each cutoff
        for p, cutoff in self.cutoffs.items():
            percentage = float(
                np.mean(loss_values < cutoff) * 100
            )

            record[f"p{p}_percent"] = round(percentage, 2)

            print(
                f"Baseline P{p}: "
                f"{percentage:.2f}% below cutoff"
            )

        self.records.append(record)

    def export_csv(self, poisoned=False):
        # Select output file based on experiment type
        filename = (
            "baseline_poisoned.csv"
            if poisoned
            else "baseline_clean.csv"
        )

        output_path = Path(__file__).parent / filename

        columns = ["batch", "sample_count"] + [
            f"p{p}_percent" for p in self.percentiles
        ]

        with open(output_path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.records)

        print(f"Baseline data saved to: {output_path}")
