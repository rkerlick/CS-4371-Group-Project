"""Check LossDatabase with known inputs and count threshold bands in the archived runs."""
import json
import math
import re
import sys
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path.cwd() / "Original Code"))
from LossDatabase import LossDatabase


def check_helper():
    losses = LossDatabase(max_size=3)
    for value in (1, 2, 3, 4):
        losses.add_loss(value, 0)
    assert list(losses.normal_losses) == [2.0, 3.0, 4.0], "FIFO eviction"
    normal = losses.get_threshold_normal_losses()
    assert losses.find_intersections() == (normal, normal), "Empty abnormal queue"
    losses.add_loss(0.125, 1)
    assert losses.find_intersections() == (normal, normal), "Overlapping fitted thresholds"
    print("FIFO eviction, empty abnormal queue, and overlap clamp passed.")

    separated = LossDatabase()
    separated.add_loss(2, 0)
    separated.add_loss(100, 1)
    t1, t2 = separated.find_intersections()
    assert math.isclose(t1, 2) and math.isclose(t2, 100) and t1 < t2
    print("Separated losses produced an open band.")

    robust = LossDatabase(robust=True)
    for log_loss in (0, 1, 2, 3, 100):
        robust.add_loss(math.exp(log_loss), 0)
    # The median log-loss is 2 and the median absolute deviation is 1.
    expected = math.exp(2 + NormalDist().inv_cdf(0.95) * 1.4826)
    assert math.isclose(robust.get_threshold_normal_losses(), expected)
    print("Robust median/MAD with an outlier matched the hand-calculated percentile.")


def check_archive():
    archive = Path("reproducibility")
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    cases = manifest["comparison_runs"]
    dual_batches = open_batches = final_open = 0
    last_queue_sizes = []
    for case in cases:
        result = json.loads((archive / case["raw_result"]).read_text(encoding="utf-8"))
        log = (archive / case["log"]).read_text(encoding="utf-8")
        sizes = re.findall(r"^Abnormal Loss : (\d+)$", log, flags=re.MULTILINE)
        assert sizes, f"Missing queue counts for {case['name']}"
        last_queue_sizes.append(int(sizes[-1]))
        for batch in result["per_batch"]:
            if batch["T2"] is not None:
                dual_batches += 1
                open_batches += batch["T1"] < batch["T2"]
        assert result["final_T1"] <= result["final_T2"], f"Crossed final thresholds for {case['name']}"
        final_open += result["final_T1"] < result["final_T2"]

    print(f"Open adaptation bands: {open_batches}/{dual_batches}")
    print(f"Final open bands: {final_open}/{len(cases)}")
    print(f"Distinct last logged abnormal queue sizes: {sorted(set(last_queue_sizes))}")
    assert (open_batches, dual_batches, final_open, len(cases)) == (194, 388, 0, 28)
    assert set(last_queue_sizes) == {5000}


if __name__ == "__main__":
    check_helper()
    check_archive()
