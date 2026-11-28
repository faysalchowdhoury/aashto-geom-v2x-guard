# HANDOFF: full work history and resume guide

Read this file first when resuming. It records what was asked, what was built, every design decision and why, interim results, known issues, and the exact next steps.
Last updated: 2026-11-28. The local copy was deleted after this push to free disk space; this GitHub repo is the only copy.

---

## 1. The task (original request, condensed)

Paper 3 of a trilogy: **"Turning AASHTO Design Physics into a Security Primitive: Kinematic-Alignment Rigidity and Conformal Reachable-Set Verification Against GPS/V2X Spoofing"**. Required deliverables:

- `data_pipeline/`: real NGSIM US-101/I-80 trajectories plus OSM/3DEP/AASHTO geometry (R, e, G, sight distance)
- `theory/`: Kinematic-Alignment Rigidity Theorem, the Δy_max(R,e,v,L) bound, and an optimal attacker
- `models/conformal_geom_verifier.py`: **no PINNs**. AASHTO bicycle-model CBFs, TCN quantile regression and split conformal (P(false flag) ≤ α)
- `experiments/`: seeds [42, 101, 202, 303, 404]. Baselines: EKF gate, flat-road checker, OCSVM/LSTM, ours. Stratified by curve class (tight R<300, moderate 300–800, tangent R>1000). Attacks: slow drift and FusionRipper
- `figures/`: 5 figures at 400 DPI, white background, Times New Roman (fig1 architecture loop, fig2 3-D bound surface, fig3 NGSIM corridor, fig4 2×2 PR/TTD, fig5 SCSPV trilogy)
- `paper/`: IEEEtran `main.tex`, `references.bib`, compiled `main.pdf`; tables populated from `artifacts/results_summary.json`
- `Dockerfile`, `pyproject.toml`, `tests/`, `README.md`
- Git identity: `S M Tanvir Faysal Alam Chowdhoury <faysalchowdhoury@users.noreply.github.com>`, **no Claude/Anthropic co-author trailers**; public repo `faysalchowdhoury/aashto-geom-v2x-guard`, sole contributor
- Data rule: **real data only**; log URLs, bounding boxes and SHA-256 in `artifacts/data_provenance.json`; Gate 0 checks first

User preferences (also in Claude memory):
- Paper author block: **Faysal A. Chowdhoury^1,* and Lu Sun^2** (RIT). It is used in `paper/main.tex`.
- Use the `/papercraft` skill for manuscript work. Treat it as training material and apply its practices with judgment.
- Use `scholar-viz` for figures. Install it in a venv (`.venv-viz`, with system site packages) with `pip install git+https://github.com/faysalchowdhoury/scholar-viz`.

## 2. Environment notes (Windows 11 machine)

- Use **`py -3.12`**. The default Python 3.13 alpha has a broken numpy. Python 3.12 has torch 2.15 CPU, sklearn, scipy, pandas and matplotlib. `pip install pyproj` was needed.
- LaTeX: MiKTeX (`pdflatex`, `latexmk`). No Docker installed. `gh` is authenticated as faysalchowdhoury.
- **RAM is only 7.7 GB and is mostly used by other apps.** Running 5 seeds in parallel crashed with out-of-memory errors. **Run seeds sequentially** (`OMP_NUM_THREADS=4`). One seed takes about 15 min.
- `PYTHONPATH=.` (or `python -m ...` from the repo root) is needed for ad-hoc scripts.

## 3. Rebuild the local state (data is not committed; the scripts regenerate it)

```bash
py -3.12 -m pip install pyproj
py -3.12 -m data_pipeline.download_ngsim      # ~2 min, Socrata API, 2 x 4-min slices (~28 MB each)
py -3.12 -m data_pipeline.alignment           # OSM Overpass + 3DEP ImageServer GeoTIFF, ~1 min
py -3.12 -m experiments.gate0                 # writes artifacts/gate0_report.json (all PASS last time)
py -3.12 -c "from data_pipeline.ngsim_prep import load, make_windows; from pathlib import Path; import pickle; W=[w for f in sorted(Path('data/raw').glob('ngsim_*.csv')) for w in make_windows(load(f),win_s=30,stride_s=10)]; pickle.dump(W,open('data/processed/windows.pkl','wb')); print(len(W))"   # expect 2528 windows, 1016 vehicles
py -3.12 -m pytest -q                         # 22 tests, all passed
```

Note that `data_provenance.json` is rewritten on re-download, with new retrieval times and possibly new hashes if OSM changed. OSM is live data, so curve counts may drift slightly from those below.

## 4. What exists and how it works

### Data pipeline (done)
- `download_ngsim.py`: Socrata dataset `8ect-6jqj`. Slice = first record + 60 s, 240 s long. **US-101 is EPSG:2229 (CA zone 5); I-80 is EPSG:2227 (CA zone 3)**. I-80 was initially assumed to be zone 5; Gate 0 caught it and it is fixed.
- `alignment.py`: Overpass `motorway` (ref contains 101/80) plus all `motorway_link` within the bbox → chains by node connectivity → UTM 11N/10N → smoothing spline (lam = 2e3) → κ(s). The 3DEP per-point EPQS service was far too slow (10 s per point), so it was **replaced by a single ImageServer `exportImage` GeoTIFF per corridor**. Grade uses median+mean filtering and is clipped at ±7% (bridge/underpass artifacts). **Superelevation e(s) is AASHTO Method 1 design-derived (e_max = 0.08), not measured.** f_max comes from the Green Book table. SSD and horizontal sight distance (HSO = 6 m) are computed.
- Result: 150 curve segments (US-101: 69, I-80: 81). The R_median distribution is 50 with R ≤ 300, 86 with 300–800 and 14 with 800–1500. Spurious R < 40 m spots occur at ramp terminals and OSM kinks, so **the tight stratum is restricted to 150 ≤ R < 300**.
- `ngsim_prep.py`: dedup, ft→m, Savitzky-Golay (21, 3). Windows are 30 s with a 10 s stride, gap-free, speed ≥ 1 m/s, and d(t) is measured relative to the starting lane centre.

### Gate 0 (done, PASS)
- Projection error is about 2e-9 m. The along-track scale ratio is 1.0016 (US-101) and about 1.00 (I-80). 100% of points lie on the OSM corridor.
- Spline vs. circumradius median relative error: 19.6% (US-101), 9.6% (I-80).
- FD speed correlation with reported speed is ≥ 0.997.
- **The NGSIM sites are near-tangent: US-101 R_min ≈ 631 m, I-80 R_min ≈ 2087 m.** This is why trajectories are placed on other curves ("kinematic transplant").

### Theory (done, verified)
- `theory/drift_bound.py`: Δy_max = τR²/v² · J(L/R), with J(θ) = ∫₀^θ |sin|.
  - Derivation: Frenet frame; the attacker's speed-arm best response is σ̇ = vκδ/(1−κδ). This gives δ̈ + Ω²δ = u with Ω = v/R and |u| ≤ τ.
  - The proof uses variation of constants plus Hölder.
  - The closed form matches an LP solver and a bang-bang simulation to about 1e-9.
- Corollaries:
  - Tangent limit τL²/(2v²).
  - Compression ρ(Δ) = 2J(Δ)/Δ² ≤ 1.
  - Superelevation tolerance: τ = τ0 + g·ε_e·e for ours, versus τ0 + g·e for a flat-road checker.
- τ0 is a CRLB value: z·sqrt(720σ²/(NW⁴) + σa²/N). With W = 6 s, TAU_REF ≈ 0.12 m/s².

### Scenario and modelled sensors (`experiments/scenario.py`)
- Real window → real alignment stretch, AASHTO-admissible (v²|κ| ≤ g(e+f_max)).
- Modelled channels:
  - GNSS: Gauss-Markov σ = 0.6 m, τc = 20 s, plus 0.25 m white.
  - IMU: accel 0.02 white / 0.01 bias; gyro 0.002 / 0.001; wheel scale 0.3% plus 0.03 white.
  - Unknown to the verifier: as-built bank deviation of 15% and body roll of 3–6 deg/g.
- Attacks start at U[12, 20] s within a 30 s trial:
  - `jump`: 1.5–4 m lateral + up to ±2 m along-track
  - `ramp`: 0.05–0.3 m/s
  - `stealth_opt`: theory bang-bang with τ ∈ {0.5, 1, 2}·τ0
  - `fusionripper`: exponential, β 0.15–0.45, capped at 4 m
  - `station_drift`: along-track 0.3–1.5 m/s (map-lookup poisoning)
- Lane departure is defined as |δ| ≥ 1 m.

### Features and verifier (`models/features.py`, `models/conformal_geom_verifier.py`)
- Causal Savitzky-Golay (2 s) for reported kinematics.
- **Compensated Frenet residuals** (removing genuine motion, including real lane changes):
  - yaw arm e_lat: gyro + wheel-speed integration of θ
  - AASHTO accelerometer arm e_acc: a_y + g·e − v²κ, double-integrated
  - speed arm e_lon
- A causal LS quadratic over 3/6/10 s gives the residual acceleration (= u in the theorem) and the residual along-track speed.
- Station-anchored arms: bank arm (a_y + g·e(s)) − vω; curvature arm ω − κ(s)v.
- CBFs: friction barrier h_f = g(e+f_max) − |a_y,rep| with the zeroing condition ḣ + γh ≥ 0; one-step reachable set from gyro/wheel dead reckoning.
- Fused arms (ARM_KEYS): alat_3, alat_6, alat_10, aacc_6, vlon_6, r_e, r_k, plus cbf_fric and cbf_reach.
- TCN: causal, dilations 1–16, 32 channels, input sequence 50 steps.
  - **Context is trusted only** (IMU, wheel and map at the reported station). It must not include GNSS residuals, or an attacker could shift the predicted band.
  - It predicts 2%/98% quantiles per arm. The CQR nonconformity is normalized by band width.
- Arm fusion: each arm is divided by the 95th percentile of its trip maximum on **held-out training trips** (a 70/30 split inside train). Then take the maximum.
- Split conformal at trip level on calibration trips. **Calibration uses one window per vehicle**, which is what makes exchangeability valid.

### Baselines (`models/baselines.py`)
- EKF (state x, y, ψ; gyro/wheel propagation; 1 s mean NIS)
- Flat-road (standardized r_a without e, r_ω, r_v)
- OCSVM (nu = 0.01)
- LSTM-AE (20-step windows)

All use the **same conformal threshold**.

### Benchmark (`experiments/run_benchmark.py`, `summarize.py`)
- Vehicles are split 30/30/40 (train/cal/test). Strata are assigned cyclically. α ∈ {0.01, 0.05, 0.10}; the main level is 0.05.
- Detectors: ekf, flat, ocsvm, lstm, ours, plus the ablations ours_no_tcn, ours_no_cbf and ours_no_e.
- Writes `artifacts/trials_seed{s}.csv` and `thresholds_seed{s}.json`. For seed 42 it also writes `showcase.npz` (the Fig. 3 trial, chosen by rule, not by score).
- `summarize.py` → `artifacts/results_summary.json`, with mean ± sd over seeds by stratum, attack, α and speed bin.

## 5. Design history: mistakes found and fixed (keep these lessons)

1. **The first verifier was worse than the EKF.** Its 5-s reachable-set arm anchored on a noisy 2 s velocity estimate. Fix: multi-scale LS fits (the CRLB-efficient estimator).
2. **FPR exceeded α for all detectors.** Calibration used overlapping windows per vehicle. Fix: one window per calibration vehicle.
3. **An accelerometer-only lateral arm is contaminated by roll and bank error**, while the EKF's gyro+wheel propagation is not. Fix: the yaw arm is now gyro+wheel. The AASHTO superelevation coupling moved to a separate accelerometer arm and a station-anchored bank arm.
4. **Max-fusion over 13 arms diluted the signal.** Fix: drop shorter-window duplicates (CRLB argument). **This decision was made on development seed 7, never on the reported seeds.** Disclose it in the paper (already done in body.tex).
5. **The TCN looked worse than static quantiles.** Arm scales had been estimated in-sample on the TCN's own training trips. Fix: use held-out trips. Note that quick mode, with only 150 training trials, underfits the TCN. On dev seed 7 with 600 training trials: TCN 0.873 > static 0.857 > EKF 0.831 AUC.
6. **Running 5 seeds in parallel ran out of memory.** Run them sequentially.
7. The Fig. 3 showcase saved a removed key (`r_d`). It is fixed to save e_lat, alat_10 and d_g.

## 6. Interim results: seed 42 only (`artifacts/interim_seed42/`)

| Detector | ROC-AUC | AP | TPR@0.05 | FPR | TTD (s) | pre-departure |
|---|---|---|---|---|---|---|
| EKF innovation gate | 0.820 | 0.861 | 0.591 | 0.057 | 1.46 | 0.257 |
| Flat-road kinematic | 0.587 | 0.539 | 0.059 | 0.063 | 5.08 | 0.016 |
| One-class SVM | 0.607 | 0.582 | 0.213 | 0.078 | 0.30 | 0.018 |
| LSTM autoencoder | 0.582 | 0.553 | 0.142 | 0.078 | 1.57 | 0.023 |
| **Conformal AASHTO (ours)** | 0.814 | 0.855 | **0.636** | 0.063 | 2.16 | 0.184 |
| ours w/o TCN | 0.813 | 0.851 | 0.577 | 0.040 | 1.93 | 0.153 |
| ours w/o CBF | 0.825 | 0.862 | 0.634 | 0.053 | 2.16 | 0.034 |
| ours w/o superelevation | 0.812 | 0.839 | 0.595 | 0.051 | 2.12 | 0.145 |

TPR by attack at α = 0.05:

| Detector | jump | ramp | stealth_opt | fusionripper | station_drift |
|---|---|---|---|---|---|
| EKF | 1.000 | 0.048 | 0.558 | 0.447 | 1.000 |
| ours | 1.000 | 0.076 | 0.735 | 0.532 | 0.901 |

Honest reading so far (one seed; confirm over all 5 before writing claims):
- Ours **ties the EKF on AUC** and **detects more at the same α** (higher TPR). The gain is on stealthy and FusionRipper-style drift.
- The EKF is **faster** to detect and **better on station drift**, because it propagates position from wheel speed.
- Flat-road, OCSVM and LSTM are far behind.
- The CBF mainly raises the pre-departure rate (0.184 vs 0.034) while slightly lowering AUC.
- The superelevation term helps modestly (TPR 0.636 vs 0.595; AP 0.855 vs 0.839).
- **Constant-rate drift (`ramp`) is close to undetectable for every method**, which is a physical limit: after onset it is indistinguishable from a heading offset. Report it as a failure mode.
- Fig. 2(b): real curves have small deflection angles (median Δ is small, mostly < 2 rad), so **curvature compression is modest (ρ ≈ 0.73–1.0)**. Most of the geometric benefit comes from the superelevation term.
- Fig. 2(c), seed 42: undetected drift for stealth_opt has a median of about 4 m at τ/τ0 = 0.5 and 1. Detection is 30% / 90% / 100% for τ/τ0 = 0.5 / 1 / 2.
- Conformal FPR is ≈ α (0.04–0.078 across detectors on one seed). Check the guarantee over 5 seeds in `tab_fpr`.

## 7. Figures status
- `fig1_pipeline.py`: **done** and reviewed visually (closed loop, three arms, conformal block). The scholar-viz source critic scored it 90 (only "no axis labels", which is expected for a diagram).
- `fig2_drift_bound.py`: **done**, reviewed with the seed-42 data. Panels: (a) 3-D surface (AASHTO-aware) vs wireframe (flat-road); (b) ρ(Δ) on real OSM curves, colored by R, with optimal-attack points; (c) undetected drift box plot by τ scale. The "(a)" label position was nudged; re-check it.
- `fig3_corridor.py`, `fig4_detectors.py`, `fig5_scspv.py`: **written, not yet rendered or reviewed** (they need the full benchmark, `showcase.npz` and `results_summary.json`).
- `figures/scspv_rubric.json`: Fig. 5(a) is an **author-assigned ordinal rubric (normative, not measured)**, because the Paper 1 (airports) and Paper 2 (nuclear) results were **not available on the machine** (`Downloads/nuclear-grid-enf-guard` was empty). **Ask the user** for the Paper 1/2 repos or results before finalising Fig. 5. A likely Paper 1 (airports) source is https://github.com/faysalchowdhoury/airport-cam-byzantine-guard ("Passive-Chain Attestation", finished; see its docs/WORK_HISTORY.md). Confirm with the user that it is Paper 1 and locate Paper 2 (nuclear) before using either. Fig. 5(b) uses only measured highway data (TPR vs empirical FPR across α).
- `figures/make_all.py` renders everything. Style lives in `figures/style.py` (scholar-viz IEEE preset overridden to Times New Roman, white background, 400 DPI PNG plus PDF).

## 8. Paper status
- `paper/main.tex`: IEEEtran shell with the RIT author block. It inputs `generated/macros.tex`, `sections/abstract.tex` and `sections/body.tex`.
- `paper/sections/body.tex`: **drafted** (Intro with 3 gaps → contributions, Related Work with a synthesis, Data with data-card and sensor tables, Gate 0, Threat model, Theorem 1 with proof and 2 corollaries, Method, Setup). It ends with `\input{sections/results.tex}`.
- **Not written yet**: `sections/abstract.tex`, `sections/results.tex` (results, failure analysis with `\label{sec:failure}`, discussion, limitations with `\label{sec:limits}`, conclusion, data/code availability, AI-use disclosure). The labels `fig:bound`, `fig:pr`, `tab:main`, `tab:fpr` and `tab:ablation` are referenced and must be defined there.
- `paper/make_tables.py` generates every number as a macro, plus tables `tab_main`, `tab_attack`, `tab_ablation`, `tab_fpr`, `tab_counts`, `tab_data` and `tab_rubric`. Run it after `summarize.py`.
- `paper/references.bib`: 26 real references (AASHTO 2018, NGSIM, Punzo 2011, Shen 2020 FusionRipper, Psiaki & Humphreys 2016, IEEE 1609.2, SAE J2735, van der Heijden 2019/2018, Vovk 2005, Lei 2018, Romano 2019 CQR, Angelopoulos & Bates, Ames 2017 CBF, Bai 2018 TCN, Schölkopf 2001, Malhotra 2016, Rajamani, Kay, Groves, Savitzky-Golay, Pontryagin, highD).

## 9. Next steps (in order)
1. Rebuild the data (Section 3) and run `pytest`.
2. Run the full benchmark **sequentially**: `OMP_NUM_THREADS=4 py -3.12 -m experiments.run_benchmark > logs/bench_all.log 2>&1` (about 75 min). Then run `py -3.12 -m experiments.summarize`.
3. Run `.venv-viz/Scripts/python -m figures.make_all`. Review each PNG visually, fix layout issues, and run the scholar-viz critic (`viz_critic.score_figure`, `layout_check`).
4. Run `py -3.12 -m paper.make_tables`.
5. Write `paper/sections/abstract.tex` and `results.tex` from the 5-seed numbers, following /papercraft:
   - Interpret the numbers; report ties and losses vs the EKF honestly.
   - Include raw counts (`tab_counts`).
   - Run a failure analysis (ramp drift, station drift vs EKF, modest curvature compression).
   - Include the transplant/modelled-sensor limitations and limitation→next-step pairs.
   - Add data/code availability and an AI-use disclosure.
6. Compile: `cd paper && latexmk -pdf main.tex`. Fix warnings and confirm all 5 figures are embedded.
7. Update the README with final results, then commit (identity above, **no co-author trailer**) and push.
8. Optional: run the humanize pass (scholar-humanize) on the prose. Numbers, citations and labels must stay unchanged.
