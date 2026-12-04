#!/usr/bin/env python3
"""Compile and run the simulation and publish verified paired CSV files."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
CITIES = ("lust", "chicago")
POLICY_COUNT = 13

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def compiler_path():
    for name in (os.getenv("CXX"), "g++", "clang++", "c++"):
        if name and shutil.which(name):
            return shutil.which(name)
    raise SystemExit("Install a C++17 compiler (g++ or clang++) and rerun.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parent / "results")
    parser.add_argument("--smoke", action="store_true", help="Short isolated check, 1 city and 1 scenario.")
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--tasks", type=int, default=3000)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--first-seed", type=int, default=1001)
    parser.add_argument("--city", choices=CITIES, action="append")
    args = parser.parse_args()
    if args.tasks < 10 or args.seeds < 1 or args.jobs < 1:
        parser.error("At least 10 tasks, 1 seed and 1 job are required.")
    cities = args.city or (["lust"] if args.smoke else list(CITIES))
    if len(cities) != len(set(cities)):
        parser.error("Repeated city")
    seeds = [11] if args.smoke else list(range(args.first_seed, args.first_seed + args.seeds))
    tasks = 150 if args.smoke else args.tasks
    mode = "smoke" if args.smoke else "full"
    out = args.out.resolve() / ("smoke" if args.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / "src" / "simulator.cpp"
    compiler = compiler_path()
    with tempfile.TemporaryDirectory(prefix="ksii-", dir=out) as raw_tmp:
        tmp = Path(raw_tmp)
        exe = tmp / ("edge_benchmark.exe" if os.name == "nt" else "edge_benchmark")
        subprocess.run([compiler, "-std=c++17", "-O3", "-Wall", "-Wextra", "-pedantic", str(source), "-o", str(exe)], check=True)
        pairs = [(city, seed) for city in cities for seed in seeds]
        def run(pair):
            city, seed = pair
            stem = f"{city}_{seed}"
            files = (tmp / (stem + "_seed.csv"), tmp / (stem + "_class.csv"))
            subprocess.run([str(exe), str(ROOT / "data" / f"{city}_mobility.csv"), city, str(seed), str(tasks), *map(str, files), mode], check=True)
            return files
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            chunks = list(pool.map(run, pairs))
        targets = ["seed_metrics.csv", "class_metrics.csv"]
        metrics_count = 0
        for k, name in enumerate(targets):
            dest = tmp / name
            with dest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                for i, pair in enumerate(chunks):
                    with pair[k].open(newline="", encoding="utf-8") as r:
                        reader = csv.reader(r)
                        header = next(reader)
                        if i == 0:
                            writer.writerow(header)
                        for row in reader:
                            if len(row) != len(header):
                                raise ValueError(f"Ragged CSV at {pair[k]}")
                            writer.writerow(row)
                            if k == 0:
                                metrics_count += 1
        expected = len(pairs) * (1 if args.smoke else 12) * POLICY_COUNT
        if metrics_count != expected:
            raise ValueError(f"Expected {expected} complete runs; found {metrics_count}.")
        subprocess.run([sys.executable, str(ROOT / "verify_results.py"), str(tmp)], check=True)
        manifest = {"mode": mode, "cities": cities, "seeds": seeds, "tasks_per_run": tasks,
                    "policy_runs": metrics_count, "tasks_across_policy_runs": metrics_count*tasks,
                    "source_sha256": sha(source), "compiler": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
                    "python": platform.python_version(), "engine": "C++17, -O3", "profile_sha256": {city: sha(ROOT / "data" / f"{city}_mobility.csv") for city in cities},
                    "output_sha256": {name: sha(tmp / name) for name in targets}}
        (tmp / "run_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        for fname in targets + ["run_manifest.json"]:
            os.replace(tmp / fname, out / fname)
        print(f"Completed {metrics_count:,} policy-runs. Results: {out}")
if __name__ == "__main__":
    main()
