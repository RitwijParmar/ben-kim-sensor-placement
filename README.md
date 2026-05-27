# Uncertainty-Aware Barrier Sensor Placement

This repository contains a small reproducible research task package for:

**Uncertainty-Aware Sensor Placement for Barrier Coverage with Drifted Robot Trajectory Observations**

The work is a toy extension inspired by Kim et al., "Near-optimal Sensor
Placement for Detecting Stochastic Target Trajectories in Barrier Coverage
Systems" (arXiv:2505.00825v2). It tests whether uncertainty-aware greedy sensor
placement changes results when historical trajectory estimates are drifted, as
can happen in robot perception/state-estimation pipelines.

## Contents

- `report.pdf` - report for review/submission.
- `report.md` - editable Markdown source of the report.
- `sensor_placement_sim.py` - deterministic Python simulation.
- `requirements.txt` - Python dependencies.
- `results/results_table.csv` - main measured results.
- `results/multi_seed_check.csv` - 10-seed sanity check.
- `results/run_summary.json` - run configuration, seed, sensor locations, and figure paths.
- `results/figures/` - generated figures used in the report.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python sensor_placement_sim.py --output-dir results --seed 17
```

The run writes the main CSV table, summary JSON, and all figures under
`results/`.

## Scope

This is not a reproduction of the full assigned paper. The toy model preserves
trajectory-parameter uncertainty, set-based detection failure, and greedy
sensor placement, but it does not implement the paper's exact Cox line process,
INLA intensity estimation, AIS data pipeline, Jensen gap analysis over sampled
intensity fields, or nonlinear refinement.

