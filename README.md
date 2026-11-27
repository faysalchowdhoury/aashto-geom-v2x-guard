# aashto-geom-v2x-guard (work in progress)

**Turning AASHTO Design Physics into a Security Primitive: Kinematic-Alignment Rigidity and Conformal Reachable-Set Verification Against GPS/V2X Spoofing**

Status: **in progress, paused.** The data pipeline, Gate 0 checks, theory module, verifier and baselines are implemented. The full 5-seed benchmark, figures, paper, tests and Dockerfile are not done yet. There are no final results yet.

## Done
- `data_pipeline/download_ngsim.py`: real NGSIM US-101 / I-80 slices (USDOT Socrata 8ect-6jqj)
- `data_pipeline/alignment.py`: OSM motorway/ramp alignments -> UTM -> smoothing-spline R(s); USGS 3DEP grade G(s); AASHTO-design superelevation e(s) (Method 1, e_max = 0.08, *design-derived, not measured*); SSD and horizontal sight distance
- `experiments/gate0.py`: Gate 0 checks (projection, along-track scale, OSM map matching, spline curvature, finite-difference sanity). **All pass** (`artifacts/gate0_report.json`)
- `theory/drift_bound.py`: closed-form maximum stealthy drift bound, cross-checked against an LP solver and an optimal bang-bang attacker
- `models/`: Conformal AASHTO verifier (CBFs + TCN quantile regression + split conformal), EKF gate, flat-road checker, OCSVM, LSTM-AE
- `experiments/scenario.py`, `run_benchmark.py`, `summarize.py`

## What is real vs. modelled
- **Real:** NGSIM trajectories, OSM geometry and 3DEP elevation.
- **Modelled:** IMU, wheel-speed and GNSS errors, and all spoofing attacks (injected).

The NGSIM sites are near-tangent, so the curve groups place real NGSIM kinematics on real OSM curves.

## Reproduce
```
python -m data_pipeline.download_ngsim
python -m data_pipeline.alignment
python -m experiments.gate0
python -m experiments.run_benchmark --quick --seeds 42
```
