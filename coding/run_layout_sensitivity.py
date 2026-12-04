#!/usr/bin/env python3
"""Run the secondary zone-to-host mapping check using the identical scheduler source and parameters."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import statistics
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CITIES = ("lust", "chicago")


def write_profile(source, destination):
    with source.open(newline="") as src, destination.open("w", newline="") as dst:
        rows = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=rows.fieldnames)
        writer.writeheader()
        for _, group in itertools.groupby(rows, key=lambda r: r["time_s"]):
            block = list(group)
            assert len(block) == 8 and {int(x["zone"]) for x in block} == set(range(8))
            for row in block:
                zone = int(row["zone"])
                row["zone"] = 2 * (zone % 4) + zone // 4
            writer.writerows(sorted(block, key=lambda x: x["zone"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT.parent/"results")
    p.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = p.parse_args()
    output = args.results/"layout_sensitivity"
    output.mkdir(parents=True, exist_ok=True)
    primary = args.results/"seed_metrics.csv"
    if not primary.is_file():
        raise SystemExit("Run the main experiments first to supply the primary paired comparator.")
    source = ROOT/"src"/"simulator.cpp"
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        binary = work/"simulator"
        subprocess.run(["g++", "-std=c++17", "-O3", str(source), "-o", str(binary)], check=True)
        for city in CITIES:
            write_profile(ROOT/"data"/(city+"_mobility.csv"), work/(city+".csv"))
        runs = list(itertools.product(CITIES, range(1001,1025)))

        def execute(pair):
            city,seed = pair
            stem = work/(city+str(seed))
            subprocess.run([str(binary),str(work/(city+".csv")),city,str(seed),"3000",
                            str(stem.with_suffix(".csv")),str(stem.with_suffix(".classes")),"full"],
                           check=True)
            return stem.with_suffix(".csv")

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            parts = list(pool.map(execute, runs))
        layout_raw = output/"seed_outcomes.csv"
        fields = ["mobility","load","coupling","budget","seed","policy","tasks","misses","copies",
                  "base_input_units","duplicate_input_units","extra_byte_ratio","max_prefix_byte_ratio"]
        with layout_raw.open("w", newline="") as target:
            writer=csv.DictWriter(target, fieldnames=fields,extrasaction="ignore"); writer.writeheader()
            for path in parts:
                with path.open(newline="") as fh:
                    for row in csv.DictReader(fh):
                        if row["role"] != "ablation": writer.writerow(row)

    def summarize(path):
        values={}
        with path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("role")=="ablation": continue
                assert float(row["max_prefix_byte_ratio"])<=float(row["budget"])+1e-8
                key=(row["mobility"],row["policy"])
                values.setdefault(key,[]).append((int(row["misses"])/int(row["tasks"])*100,
                                                float(row["extra_byte_ratio"])*100))
        assert len(values)==22 and {len(v) for v in values.values()}=={288}
        return {k:[statistics.mean(x) for x in zip(*v)] for k,v in values.items()}

    main_rates=summarize(primary);alt_rates=summarize(layout_raw)
    summaries=[]
    for city in CITIES:
        for k in sorted((x for x in main_rates if x[0]==city),key=lambda x: main_rates[x][0]):
            summaries.append(dict(workload=city,policy=k[1],horizontal_miss_pct=main_rates[k][0],
                vertical_miss_pct=alt_rates[k][0],horizontal_extra_bytes_pct=main_rates[k][1],
                vertical_extra_bytes_pct=alt_rates[k][1]))
    with (output/"layout_comparison.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=summaries[0]);writer.writeheader();writer.writerows(summaries)
    manifest={"status":"Exploratory secondary robustness check specified during independent code review",
              "experimental_unit":"seed block; 24 seeds (1001–1024) and 12 fixed cells per city",
              "tasks_per_run":3000,"mapping":"zone z maps to host 2*(z%4)+z//4 in each time bin",
              "interpretation":"Permutes activity profiles over fixed host identities, affecting trunk, processor and route geometry together. The same random draws are used; inverse-CDF zone sampling does not pair original trip identities.",
              "scheduler_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
              "primary_metrics_sha256":hashlib.sha256(primary.read_bytes()).hexdigest(),
              "secondary_outcomes_sha256":hashlib.sha256(layout_raw.read_bytes()).hexdigest()}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Saved",output)


if __name__=="__main__":
    main()
