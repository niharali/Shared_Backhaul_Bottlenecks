# Deadline-aware task replication in vehicular edge networks

This package reproduces a discrete-event comparison of one dependence-aware replication policy, ten baselines and two ablations using two publicly sourced demand profiles. The C++ simulation and Python launcher run offline with the supplied aggregate CSVs.

## Files

| File | Purpose |
| --- | --- |
| src/simulator.cpp | Discrete-event queue model, policy definitions and common physical environments |
| run_experiments.py | Compile, schedule paired seeds, verify, and assemble result CSVs |
| verify_results.py | Check per-prefix and final byte caps, task and feedback accounting, paired inputs and class totals |
| analyze.py | Generate research figures, interval estimates, signed comparisons and tables from seed results |
| data/ | Two aggregate city profiles, provenance manifests, upstream attribution and optional retrieval scripts |
| METHODS.md | Policy equations, calibration and workload parameters, simulator assumptions and metric definitions |
| dependencies.txt | Analysis packages and execution requirements |
| STEPS_TO_EXECUTE.txt | Commands for first run, validation, analysis and smaller verification runs |
| ../results/ | Seed-level outputs, class-level outputs, run manifest, analysis and figures |

## Reproduce the benchmark

Run these commands from the coding folder with Python 3.9 or newer and a C++17 compiler. The default output path is the sibling results directory. The checks with --smoke write to a separate subdirectory.

```bash
python run_experiments.py --smoke
python run_experiments.py
python verify_results.py ../results
python -m pip install -r dependencies.txt
python analyze.py --results ../results
```

Experiment execution uses only the Python standard library and a compiler. Figure and table generation uses NumPy, pandas and Matplotlib. The numerical interpreter/compiler used for the published run and CSV checksums appear in the run manifest. When runnable and result directories are packaged separately, place coding and results as siblings or pass an explicit output directory to both scripts.

## Design

The Luxembourg demand profile indexes the primary population; Chicago supplies an external demand mix using the same frozen parameters. Neither dataset measures actual network tasks or links. Runs begin with empty queues. One block consists of a common random seed. Every policy within that block receives the same workload definition and exogenous service environments. The 3,000 original task requests in a cell are replayed under each method. The 22,464,000 policy-level task evaluations therefore include repeated requests and are not an independent sample of that size. Ten percent, twenty percent and thirty percent ceilings constrain duplicate bytes divided by original bytes at every dispatch.

The system compares joint deadline misses with unreplicated and replicated control policies under equal *caps*. Actual byte use varies. A run's overall application latency is time to the first result. Compute and network service of losing copies still consumes resources. The results include all settings and both city profiles.
