"""Check or replay the archived Adaptive NAD benchmark using the original entry point."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest().upper()


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def verify(manifest):
    for relative, expected in manifest["evidence_sha256"].items():
        require(digest(ARCHIVE / relative) == expected, f"Archive file changed: {relative}")
    with (ARCHIVE / "summary.csv").open(encoding="utf-8", newline="") as stream:
        summary = list(csv.DictReader(stream))
    cases = manifest["comparison_runs"]
    require(len(summary) == len(cases) == 28, "Expected 28 comparison cases")
    for case, row in zip(cases, summary):
        require(case["name"] == row["run"], f"Unexpected summary row: {row['run']}")
        require(all(case[key] == row[key] for key in ("raw_result", "log")),
                f"Archive paths differ for {case['name']}")
        result = load(ARCHIVE / case["raw_result"])
        batches = result["per_batch"]
        test = result["test"]["combined"]
        tn, fp, fn, tp = (test[key] for key in ("tn", "fp", "fn", "tp"))
        injected = sum(batch["poison_total"] for batch in batches)
        accepted = sum(batch["poison_labeled_normal"] for batch in batches)
        clean_normal = sum(batch["real_normal_total"] for batch in batches)
        rejected = sum(batch["filter_rejected_real_normal"] for batch in batches)
        values = {
            "test_accuracy": (tn + tp) / (tn + fp + fn + tp),
            "test_FAR": fp / (tn + fp), "test_MDR": fn / (fn + tp),
            "poison_total": injected, "poison_accepted": accepted,
            "genuine_normal_total": clean_normal, "genuine_normal_rejected": rejected,
            "genuine_normal_rejection_rate": rejected / clean_normal,
            "genuine_tor_labeled_normal": sum(batch["real_attack_labeled_normal"] for batch in batches),
            "final_T1": result["final_T1"], "final_T2": result["final_T2"],
        }
        if injected:
            values["poison_acceptance_rate"] = accepted / injected
        else:
            require(row["poison_acceptance_rate"] == "", f"Unexpected clean acceptance: {case['name']}")
        require(all(float(row[key]) == value for key, value in values.items()),
                f"Summary metrics differ for {case['name']}")
    print(f"Verified {len(manifest['evidence_sha256'])} archived files and {len(summary)} comparison rows.")


def launch(spec, source, workspace, environment):
    run_name = Path(spec["raw_result"]).stem
    output = workspace / f"{run_name}.txt"
    command = [sys.executable, "-B", str(source / "main.py"), *spec["cli_args"]]
    print(f"Running {run_name}", flush=True)
    with output.open("wb") as log:
        process = subprocess.run(command, cwd=workspace, env=environment,
                                 stdout=log, stderr=subprocess.STDOUT, check=False)
    result = workspace / "results" / f"{run_name}.json"
    require(process.returncode == 0 and result.is_file(),
            f"{run_name} failed with exit {process.returncode}. See {output}")
    return load(result)


def check_checkout_file(path, original_hash, lf_hash, description):
    require(path.is_file(), f"Missing {description}: {path}")
    if digest(path) != original_hash:
        normalized = path.read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(normalized).hexdigest().upper() == lf_hash,
                f"{description} differs from the archive: {path}")


def verify_replay_inputs(repo, manifest):
    for relative, expected in manifest["source_sha256"].items():
        check_checkout_file(repo / relative, expected, manifest["source_lf_sha256"][relative],
                            "Benchmark source or launcher")
    dataset = manifest["dataset"]
    path = repo / dataset["path"]
    check_checkout_file(path, dataset["sha256"], dataset["lf_sha256"], "Dataset")
    return path


def replay(options, manifest):
    repo = options.repo.resolve()
    source = repo / "Original Code"
    dataset = verify_replay_inputs(repo, manifest)
    wanted = (ARCHIVE / "provenance/pip-freeze.txt").read_text().splitlines()
    installed = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
    require(sorted(installed.splitlines()) == sorted(wanted),
            "Dependency versions differ. Install the archived pinned environment first.")

    cases = [case for case in manifest["comparison_runs"]
             if not options.case or case["name"] in options.case]
    require(not options.case or len(cases) == len(set(options.case)), "Unknown case. See manifest.json.")
    root = source / "logs"
    root.mkdir(exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="adaptive_nad_replay_", dir=root))
    print(f"Replay files: {workspace}", flush=True)
    dataset_copy = workspace / "DataSet/DarkNet/Darknet.CSV"
    for directory in (dataset_copy.parent, workspace / "DataLoader", workspace / "results"):
        directory.mkdir(parents=True)
    shutil.copyfile(dataset, dataset_copy)
    environment = {**os.environ, **manifest["runtime"]["environment"]}
    working_weights = workspace / "pretrained.pth"
    outputs = []
    for seed in sorted({case["checkpoint_seed"] for case in cases}):
        expected = manifest["checkpoint_sha256"][str(seed)]
        if options.checkpoint_dir:
            checkpoint = options.checkpoint_dir / f"seed_{seed}.pth"
            require(checkpoint.is_file() and digest(checkpoint) == expected,
                    f"Supplied checkpoint for seed {seed} differs from the archive")
            shutil.copyfile(checkpoint, working_weights)
        else:
            spec = next(row for row in manifest["pretraining_runs"] if row["checkpoint_seed"] == seed)
            launch(spec, source, workspace, environment)
        actual = digest(working_weights)
        shutil.copyfile(working_weights, workspace / f"seed_{seed}.pth")
        print(f"Checkpoint seed {seed}: {actual}; archived hash match: {actual == expected}", flush=True)
        for case in cases:
            if case["checkpoint_seed"] != seed:
                continue
            observed = launch(case, source, workspace, environment)
            require(digest(working_weights) == actual, f"Checkpoint changed during {case['name']}")
            reference = load(ARCHIVE / case["raw_result"])
            changes = [key for key, value in reference.items() if observed[key] != value]
            outputs.append({"case": case["name"], "checkpoint_seed": seed,
                            "archived_checkpoint_sha256": expected, "actual_checkpoint_sha256": actual,
                            "different_result_fields": changes})
            print(f"{case['name']}: {', '.join(changes) if changes else 'raw JSON values match'}", flush=True)
    (workspace / "comparison.json").write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("verify", help="Verify archived evidence and rederive summary statistics.")
    run = subcommands.add_parser("run", help="Replay all cases, or select one or more archived cases.")
    run.add_argument("--repo", type=Path, default=ARCHIVE.parent)
    run.add_argument("--case", action="append", metavar="ARCHIVE_CASE")
    run.add_argument("--checkpoint-dir", type=Path, help="Optional directory of hash-verified seed_N.pth files.")
    options = parser.parse_args()
    manifest = load(ARCHIVE / "manifest.json")
    verify(manifest)
    if options.command == "run":
        replay(options, manifest)


if __name__ == "__main__":
    main()
