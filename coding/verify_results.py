#!/usr/bin/env python3
"""Verify budgets, paired design, invariant controls and within-run accounting."""
import csv
from collections import defaultdict
import math
from pathlib import Path
import sys

def check(value, message):
    if not value:
        raise ValueError(message)

def main():
    path = Path(sys.argv[1])
    groups = defaultdict(dict)
    control = {}
    keys = {}
    for r in csv.DictReader((path / "seed_metrics.csv").open(encoding="utf-8")):
        group = r["scenario"], r["seed"]
        key = group + (r["policy"],)
        check(key not in keys, f"Duplicate {key}")
        keys[key] = r
        groups[group][r["policy"]] = r
        for k in ("miss_rate","extra_byte_ratio","replica_rate","max_prefix_byte_ratio","p50_ms","p95_ms","p99_ms"):
            check(math.isfinite(float(r[k])),f"Nonfinite {key} {k}")
        check(0 <= float(r["extra_byte_ratio"]) <= float(r["max_prefix_byte_ratio"])+1e-9 <= float(r["budget"])+2e-9, f"Budget violation {key}")
        check(float(r["p50_ms"]) <= float(r["p95_ms"]) <= float(r["p99_ms"]), f"Invalid quantile {key}")
        check(abs(int(r["misses"])/int(r["tasks"])-float(r["miss_rate"]))<1e-9,f"Miss accounting {key}")
        check(0 <= int(r["rescues"]) <= int(r["copies"]) <= int(r["tasks"]),f"Replica accounting {key}")
        check(int(r["paired_feedback_count"]) == int(r["copies"]),f"Lost outcome {key}")
        if r["policy"] == "primary_only":
            check(int(r["copies"]) == 0,f"Control copied {key}")
            partial = tuple(r[k] for k in ("mobility","load","coupling","seed"))
            check(control.setdefault(partial,r["misses"]) == r["misses"],f"Control depends on budget {key}")
    check(all(len(v)==13 for v in groups.values()),"Missing policy in paired cell")
    check(all(len(set(x["base_input_units"] for x in v.values())) == 1 for v in groups.values()),"Task stream differs by policy")
    counts=defaultdict(list)
    for r in csv.DictReader((path / "class_metrics.csv").open(encoding="utf-8")):
        key=r["scenario"],r["seed"],r["policy"]
        check(key in keys,f"Missing matching policy {key}")
        counts[key].append((r["class_id"],int(r["tasks"]),float(r["miss_rate"])))
    for k,r in keys.items():
        vals=counts[k]
        check(sorted(c for c,_,_ in vals)==["relaxed","standard","tight"],f"Missing class {k}")
        check(sum(n for _,n,_ in vals)==int(r["tasks"]),f"Class total {k}")
        check(abs(sum(n*m for _,n,m in vals)-int(r["misses"]))<1e-5,f"Class misses {k}")
    print(f"Validated {len(keys):,} rows across {len(groups):,} paired scenario-seeds.")
if __name__=="__main__":
    main()
