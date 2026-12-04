# Deadline-Aware Task Replication in Vehicular Edge Networks with Shared Backhaul Bottlenecks

Replication code and input data for the study by Mohammed Ali Shaik, Abdul Rahim and Ayesha Sultana.

The [C++17 simulator](coding/src/simulator.cpp) models eight edge servers connected through four shared backhaul trunks. The [Python launcher](coding/run_experiments.py) runs the deadline-aware replication policy, ten comparison policies and two ablations. The first completed copy determines whether a task meets its deadline.

## Reproduce the study

From the repository root, run:

```bash
cd coding
python run_experiments.py
python verify_results.py ../results
python -m pip install -r dependencies.txt
python analyze.py --results ../results
```

Use Python 3.12 and a C++17 compiler for the documented environment. The launcher also supports a short run with `--smoke`. It writes the full experiment outputs to `results/` by default. The [reference run manifest](reference/run_manifest.json) records the original compiler, seed range, settings and SHA-256 hashes of the simulator, aggregate inputs and main output CSVs. The [execution guide](coding/STEPS_TO_EXECUTE.txt) and [method specification](coding/METHODS.md) describe the workflow in detail.

## Data

The experiment uses two aggregate demand profiles: scheduled departures from the Luxembourg SUMO Traffic scenario and reported Chicago taxi pickups on 11 October 2023. The [data directory](coding/data/) provides both CSVs, preparation scripts, source attribution and provenance manifests. Network conditions, task requirements and service outcomes are simulated. See the [data documentation](coding/data/DATA_README.md) for source links, aggregation intervals and inclusion criteria.
