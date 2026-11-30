"""Check the original CSV probe and, optionally, the benchmark's cleaned pretraining rows."""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

PRETRAIN = "2015-07-13"
TEST = "2016-02-25"
LABELS = {"Tor", "Non-Tor"}


def check_raw(path):
    counts, backwards, previous = Counter(), Counter(), {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        assert header.count("Label") == 2, "Expected two Label headers"
        label_col = header.index("Label")
        timestamp_col = header.index("Timestamp")
        for row in reader:
            label = row[label_col]
            if label not in LABELS:
                continue
            timestamp = datetime.strptime(row[timestamp_col], "%d/%m/%Y %I:%M:%S %p")
            day = timestamp.date().isoformat()
            split = day if day in (PRETRAIN, TEST) else "adaptation"
            counts[split, label] += 1
            if split in previous and timestamp < previous[split]:
                backwards[split] += 1
            previous[split] = timestamp

    for split in (PRETRAIN, TEST, "adaptation"):
        print(f"{split}: Non-Tor={counts[split, 'Non-Tor']:,}, Tor={counts[split, 'Tor']:,}, "
              f"backward timestamp steps={backwards[split]:,}")
    totals = {label: sum(n for (_, kind), n in counts.items() if kind == label) for label in LABELS}
    print(f"Raw totals: Non-Tor={totals['Non-Tor']:,}, Tor={totals['Tor']:,}")
    assert totals == {"Non-Tor": 110_442, "Tor": 1_392}
    assert counts[PRETRAIN, "Tor"] == 34 and counts[TEST, "Tor"] == 66
    assert backwards == {PRETRAIN: 206, TEST: 3048, "adaptation": 39343}


def check_cleaned_pretraining(path):
    import numpy as np
    import pandas as pd

    # Match the existing loader's filtering and row cleaning, keeping its original row order.
    frame = pd.read_csv(path)
    frame = frame[frame["Label"].isin(LABELS)].copy()
    frame["Label"] = frame["Label"].map({"Non-Tor": 0, "Tor": 1})
    frame = frame.fillna(frame.mean(numeric_only=True))
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    dates = pd.to_datetime(frame["Timestamp"]).dt.date
    labels = frame.loc[dates == datetime.fromisoformat(PRETRAIN).date(), "Label"].tolist()
    windows = [labels[start:start + 30] for start in range(len(labels) - 29)]
    tor_windows = sum(1 in window for window in windows)
    print(f"Cleaned pretraining: Non-Tor rows={labels.count(0)}, Tor rows={labels.count(1)}, "
          f"Tor-containing windows={tor_windows}/{len(windows)}")
    assert (labels.count(0), labels.count(1), tor_windows, len(windows)) == (610, 34, 34, 615)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("Original Code/DataSet/DarkNet/Darknet.CSV"))
    parser.add_argument("--cleaned", action="store_true", help="Also reproduce the pandas preprocessing counts.")
    options = parser.parse_args()
    check_raw(options.dataset)
    if options.cleaned:
        check_cleaned_pretraining(options.dataset)
