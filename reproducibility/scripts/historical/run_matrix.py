import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from ctypes import wintypes
from importlib.metadata import version
from pathlib import Path
from queue import Queue

STUDY = Path(__file__).resolve().parent
SOURCE = STUDY.parent.parent
REPO = SOURCE.parent
DATA = Path("DataSet/DarkNet/Darknet.CSV")
SEED0 = SOURCE / "logs/windows_seed0_2026-11-29"
ENV = {
    "CUDA_VISIBLE_DEVICES": "-1",
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "PYTHONUNBUFFERED": "1",
    "PYTHONIOENCODING": "utf-8",
}
CHECKPOINTS = STUDY / "checkpoints"
RESULTS = STUDY / "raw"
LOGS = STUDY / "run_logs"
RECEIPTS = STUDY / "receipts"
WORK = STUDY / "work"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest().upper()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def path_from_study(path):
    return Path(os.path.relpath(path, STUDY)).as_posix()


def resource_limits():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (name, ctypes.c_ulonglong)
            for name in ("physical", "free_physical", "page", "free_page", "virtual",
                         "free_virtual", "free_extended_virtual")
        ]

    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise ctypes.WinError()
    gib = 1024 ** 3
    disk = shutil.disk_usage(STUDY).free
    workers = min(4, max(1, (os.cpu_count() or 4) // 4),
                  max(1, int(memory.free_physical / (4.5 * gib))),
                  max(1, int(disk / (1.5 * gib))))
    if disk < 2 * gib:
        raise RuntimeError("Less than 2 GiB free for data cache")
    return workers, round(memory.free_physical / gib, 2), round(disk / gib, 2)


def case(series, adaptation_seed, checkpoint_seed, mode, q, poisoned, prior_name=None):
    condition = "poisoned" if poisoned else "clean"
    setting = f"{mode}_q{q}" if mode in ("lowloss", "both") else mode
    name = f"nad_{series}_s{adaptation_seed}_{setting}_{condition}"
    args = ["--seed", str(adaptation_seed), "--run-name", name, "--reuse-pretrain",
            "--filter", mode, "--filter-q", str(q), "--poison-rate",
            "0.1" if poisoned else "0.0", "--alpha", "0.5" if poisoned else "1.0"]
    row = {"name": name, "series": series, "adaptation_seed": adaptation_seed,
           "checkpoint_seed": checkpoint_seed, "filter": mode, "q": q,
           "poisoned": poisoned, "cli_args": args}
    if prior_name:
        prior_name = f"repro_windows_seed0_{prior_name}"
        row["reused"] = True
        row["cli_args"] = None
        row["raw_result"] = path_from_study(SOURCE / "results" / f"{prior_name}.json")
        row["log"] = path_from_study(SEED0 / f"{prior_name}.log")
    else:
        row["reused"] = False
        row["raw_result"] = f"raw/{name}.json"
        row["log"] = f"run_logs/{name}.log"
    return row


def matrix():
    rows = []
    seed0_modes = (("none", 10), ("lowloss", 5), ("lowloss", 10), ("lowloss", 20),
                   ("robust", 10), ("both", 10))
    for mode, q in seed0_modes:
        for poisoned in (False, True):
            prior = None
            if (mode, q) in (("none", 10), ("lowloss", 10)):
                prior = "poison10_alpha0.5" if poisoned else "clean"
                if mode == "lowloss":
                    prior += "_lowloss"
            rows.append(case("seed0", 0, 0, mode, q, poisoned, prior))
    for series in ("fixed_checkpoint", "seed_specific_checkpoint"):
        for seed in (1, 2):
            checkpoint_seed = 0 if series == "fixed_checkpoint" else seed
            for mode in ("none", "lowloss"):
                for poisoned in (False, True):
                    rows.append(case(series, seed, checkpoint_seed, mode, 10, poisoned))
    return rows


def prep_case(seed):
    name = f"nad_pretrain_s{seed}"
    return {"name": name, "checkpoint_seed": seed, "adaptation_seed": seed,
            "cli_args": ["--seed", str(seed), "--run-name", name],
            "raw_result": f"raw/{name}.json", "log": f"run_logs/{name}.log"}


def setup_workdir(index):
    worker = WORK / f"worker_{index}"
    for folder in (worker / DATA.parent, worker / "DataLoader", worker / "results"):
        folder.mkdir(parents=True, exist_ok=True)
    target = worker / DATA
    if not target.exists():
        os.link(SOURCE / DATA, target)
    if not target.samefile(SOURCE / DATA):
        raise RuntimeError(f"Invalid dataset link at {target}")
    return worker


def checkpoint(seed):
    return CHECKPOINTS / f"seed_{seed}.pth"


def run_case(row, pool, pretrain=False):
    name = row["name"]
    seed = row["checkpoint_seed"]
    archived = checkpoint(seed)
    raw = STUDY / row["raw_result"]
    log_path = STUDY / row["log"]
    receipt = RECEIPTS / f"{name}.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if (previous["exit_code"] == 0 and sha256(raw) == previous["raw_sha256"]
                and sha256(log_path) == previous["log_sha256"]
                and sha256(archived) == previous["checkpoint_sha256"]):
            print(f"RESUME {name}", flush=True)
            return
        raise RuntimeError(f"Existing receipt failed integrity checks for {name}")
    worker = pool.get()
    try:
        start = time.monotonic()
        working_checkpoint = worker / "pretrained.pth"
        if pretrain:
            if archived.exists():
                raise RuntimeError(f"Existing checkpoint lacks a successful receipt: {archived}")
            working_checkpoint.unlink(missing_ok=True)
            (worker / "best_model.pth").unlink(missing_ok=True)
            expected_hash = None
        else:
            expected_hash = sha256(archived)
            shutil.copyfile(archived, working_checkpoint)
            if sha256(working_checkpoint) != expected_hash:
                raise RuntimeError(f"Checkpoint copy failed for {name}")

        staging_raw = worker / "results" / f"{name}.json"
        if raw.exists() or log_path.exists() or staging_raw.exists():
            raise RuntimeError(f"Run has unreviewed output from a prior attempt: {name}")

        command = [sys.executable, "-B", str(SOURCE / "main.py"), *row["cli_args"]]
        print(f"START {name} (worker {worker.name})", flush=True)
        with log_path.open("w", encoding="utf-8", newline="\n") as log:
            log.write(f"Command: {subprocess.list2cmdline(command)}\n")
            log.write(f"Working directory: {worker}\n")
            if expected_hash is not None:
                log.write(f"Input checkpoint SHA-256: {expected_hash}\n")
            log.flush()
            completed = subprocess.run(command, cwd=worker, env={**os.environ, **ENV},
                                       stdout=log, stderr=subprocess.STDOUT, check=False)
            elapsed = round(time.monotonic() - start, 2)
            log.write(f"Process exit: {completed.returncode}; elapsed seconds: {elapsed}\n")
        if completed.returncode != 0 or not staging_raw.exists():
            raise RuntimeError(f"{name} failed (exit {completed.returncode}); see {log_path}")

        if pretrain:
            shutil.copyfile(working_checkpoint, archived)
            expected_hash = sha256(working_checkpoint)
        if sha256(working_checkpoint) != expected_hash or sha256(archived) != expected_hash:
            raise RuntimeError(f"Checkpoint integrity failure for {name}")
        staging_raw.replace(raw)

        write_json(receipt, {
            "name": name,
            "command": command,
            "working_directory": path_from_study(worker),
            "exit_code": completed.returncode,
            "seconds": elapsed,
            "checkpoint": path_from_study(archived),
            "checkpoint_sha256": expected_hash,
            "raw_sha256": sha256(raw),
            "log_sha256": sha256(log_path),
        })
        print(f"DONE {name} ({elapsed}s)", flush=True)
    finally:
        pool.put(worker)


def main():
    for folder in (CHECKPOINTS, RESULTS, LOGS, RECEIPTS, WORK):
        folder.mkdir(parents=True, exist_ok=True)
    seed0_manifest = json.loads((SEED0 / "manifest.json").read_text(encoding="utf-8-sig"))
    source_files = [*SOURCE.glob("*.py"), REPO / "requirements.txt", REPO / "run.bat"]
    source_hashes = {path_from_study(path): sha256(path) for path in source_files}
    expected_original = seed0_manifest["checkpoint_sha256"]
    if (sha256(SOURCE / "pretrained.pth") != expected_original
            or sha256(SEED0 / "pretrained.pth") != expected_original):
        raise RuntimeError("Original seed-0 checkpoint does not match verified manifest")
    if not checkpoint(0).exists():
        shutil.copyfile(SEED0 / "pretrained.pth", checkpoint(0))
    if sha256(checkpoint(0)) != expected_original:
        raise RuntimeError("Study seed-0 checkpoint differs from the verified seed-0 checkpoint")

    git = ["git", "-c", f"safe.directory={REPO.as_posix()}", "-C", str(REPO)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([*git, "diff", "HEAD", "--exit-code", "--", "Original Code", "requirements.txt", "run.bat"], check=True)
    dataset_hash = sha256(SOURCE / DATA)
    if commit != seed0_manifest["commit"] or dataset_hash != seed0_manifest["dataset_sha256"]:
        raise RuntimeError("Source commit or dataset differs from the seed-0 runs")

    packages = {name: version(name) for name in seed0_manifest["runtime"]["packages"]}
    if packages != seed0_manifest["runtime"]["packages"]:
        raise RuntimeError("Core dependencies differ from the seed-0 runs")
    frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
    previous_freeze = (SEED0 / "pip-freeze.txt").read_text(encoding="utf-8-sig")
    if sorted(frozen.splitlines()) != sorted(previous_freeze.splitlines()):
        raise RuntimeError("Installed dependencies differ from the seed-0 runs")
    (STUDY / "pip-freeze.txt").write_text(frozen, encoding="utf-8")
    count, free_ram, free_disk = resource_limits()
    cases = matrix()
    preparations = [prep_case(seed) for seed in (1, 2)]
    for row in cases:
        if row["reused"]:
            row["raw_sha256"] = sha256(STUDY / row["raw_result"])
            row["log_sha256"] = sha256(STUDY / row["log"])

    write_json(STUDY / "manifest.json", {
        "commit": commit,
        "dataset_sha256": dataset_hash,
        "source_sha256": source_hashes,
        "original_seed0_checkpoint_sha256": expected_original,
        "settings": {
            "environment": ENV, "python": platform.python_version(),
            "python_executable": sys.executable, "platform": platform.platform(),
            "packages": packages, "workers": count, "initial_free_ram_gib": free_ram,
            "initial_free_disk_gib": free_disk,
        },
        "prior_seed0_manifest": path_from_study(SEED0 / "manifest.json"),
        "pretraining_runs": preparations,
        "comparison_runs": cases,
    })
    print(f"Using {count} workers; {free_ram} GiB free RAM; {free_disk} GiB free disk.", flush=True)

    pool = Queue()
    for index in range(count):
        pool.put(setup_workdir(index))

    failures = {}
    with ThreadPoolExecutor(max_workers=count) as executor:
        prep_jobs = {executor.submit(run_case, row, pool, True): row["name"] for row in preparations}
        jobs = {}
        for row in cases:
            if not row["reused"] and row["series"] != "seed_specific_checkpoint":
                jobs[executor.submit(run_case, row, pool)] = row["name"]
        for future in as_completed(prep_jobs):
            name = prep_jobs[future]
            try:
                future.result()
            except Exception as error:
                failures[name] = str(error)
                print(f"FAILED {name}: {error}", flush=True)
            else:
                seed = next(row["checkpoint_seed"] for row in preparations if row["name"] == name)
                for row in cases:
                    if row["series"] == "seed_specific_checkpoint" and row["checkpoint_seed"] == seed:
                        jobs[executor.submit(run_case, row, pool)] = row["name"]
        for future in as_completed(jobs):
            name = jobs[future]
            try:
                future.result()
            except Exception as error:
                failures[name] = str(error)
                print(f"FAILED {name}: {error}", flush=True)

    if sha256(SOURCE / "pretrained.pth") != expected_original or sha256(SEED0 / "pretrained.pth") != expected_original:
        raise RuntimeError("Original seed-0 checkpoint hash changed")
    if any(sha256(STUDY / path) != digest for path, digest in source_hashes.items()):
        raise RuntimeError("Source files changed during the experiment")
    if failures:
        write_json(STUDY / "failures.json", failures)
        raise RuntimeError(f"{len(failures)} jobs failed; see failures.json")

    for index in range(count):
        worker = WORK / f"worker_{index}"
        cache = worker / "DataLoader"
        for name in ("DarkNet_pretrain_loader.pth", "DarkNet_train_loader.pth",
                     "DarkNet_test_loader.pth", "DarkNet_shape"):
            (cache / name).unlink(missing_ok=True)
        for name in ("pretrained.pth", "best_model.pth"):
            (worker / name).unlink(missing_ok=True)
    print("COMPLETE: 28 comparison cases, including four reused seed-0 results", flush=True)


if __name__ == "__main__":
    main()
