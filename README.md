# BWB Inverse Design — Reproducibility Guide

Surrogate-based inverse-design pipeline for the Blended-Wing-Body (BWB)
structural challenge: given a mission profile, produce the 21 design
variables (10 planform + 11 structural) that minimize mass while meeting
the L/D, payload, and fuel targets under a 335 MPa stress limit.

Run all commands from the repository root.

## What's already in this repo

Trained model checkpoints and the full optimization run's outputs are
committed, so you do **not** need to retrain anything to inspect or
validate the submitted designs:

| Artifact | What it is |
|---|---|
| `models/surrogates/*.json` | XGBoost mass / payload-volume / fuel-volume regressors |
| `results/xgb_stress_baseline/` | Strong-regularized XGBoost stress-feasibility classifier |
| `results/gp_stress_classifier/` | Sparse variational GP stress-feasibility classifier |
| `results/raw_feature_multitask_nn_consistency/` | Multitask consistency NN checkpoint (primary differentiable surrogate) |
| `results/hybrid_optimizer/` | Per-mission refined candidates, convergence plots, `best_designs.csv` |
| `results/nsga2_soft_targets/` | NSGA-II final populations + Pareto trade-space plots |
| `results/organizer_loss_baseline/`, `results/nsga2_hard_targets/` | Search-strategy ablation runs (GA baseline, hard-target NSGA-II) |
| `output_summary.csv` | Final submission table — copy of `results/hybrid_optimizer/best_designs.csv` |

## Option A — Use the saved models and results directly (no training)

1. Clone and enter the repository, then create the environment:

   ```bash
   conda env create -f environment.yml && conda activate bwb-inverse-design
   # or: python -m pip install -r requirements.txt
   ```

2. `output_summary.csv` at the repo root already holds the three reported
   designs (one row per mission). To re-validate it against the committed
   checkpoints (schema, physical bounds, discrete-variable rules, majority
   feasibility, 335 MPa stress limit) without retraining or re-optimizing:

   ```bash
   python src/optimization/validate_obtained_optimal_designs.py
   ```

   Writes `results/hybrid_optimizer/validation_report.json`.

3. To regenerate the trade-off and convergence figures from the saved
   results (reads existing CSVs under `results/hybrid_optimizer/`, no
   retraining or re-optimization involved):

   ```bash
   python src/optimization/plot_hybrid_results.py
   python src/optimization/plot_local_refinement_convergence.py
   ```

## Option B — Retrain everything from scratch

**Note on reproducibility:** Option A reproduces our exact submitted/reported
numbers, since it loads the committed checkpoint files directly — NN
inference on fixed weights is deterministic. Option B retrains everything,
including the multitask consistency NN
(`train_raw_feature_multitask_consistency.py`), on your own machine. That
script fixes a random seed and calls
`torch.use_deterministic_algorithms(True, warn_only=True)`, but `warn_only`
lets GPU kernels without a deterministic implementation silently fall back to
non-deterministic execution, and `cudnn.deterministic`/`benchmark` aren't set.
So a from-scratch retrain on GPU can land on a different NN checkpoint than
ours, which can shift downstream metrics -- most visibly for `max_capacity`,
whose target region (L/D >= 15, payload >= 1.0 m^3, fuel >= 0.65 m^3 at once)
is the least covered by training data and therefore the most sensitive to
which particular training run produced the checkpoint. Expect a similarly
valid but numerically different result from Option B, not a bit-exact match.

The one-shot entry point runs the full pipeline and forces retraining:

```bash
python src/obtain_optimal_design.py --retrain
```

Or run it step by step:

1. **Deterministic data splits** (seed 42, 335 MPa feasibility limit):

   ```bash
   python src/data_processing.py
   ```

2. **XGBoost regressors + stress classifier**:

   ```bash
   python src/train_surrogates.py
   ```

   Writes `models/surrogates/*.json` and `results/xgb_stress_baseline/`.

3. **Neural ensemble members** (required for the majority safety gate):

   ```bash
   python src/train_surrogates/nn/train_raw_feature_multitask_consistency.py
   python -m src.train_surrogates.classifiers.gp_classifier
   ```

   Writes `results/raw_feature_multitask_nn_consistency/` and
   `results/gp_stress_classifier/`. Both use five-fold stratified
   cross-validation and calibrate the feasibility threshold to a 5%
   false-feasible target.

4. **Validate the differentiable L/D surrogate** against the supplied
   NumPy forward model:

   ```bash
   PYTHONPATH=. pytest -q tests/test_differentiable_ld.py
   ```

5. **Run the hybrid optimizer** (NSGA-II global search + Adam local
   refinement) for all three missions:

   ```bash
   python src/optimization/run_hybrid_experiment.py \
       --population 100 --generations 100 --local-steps 200 --top-k 0
   ```

   Each mission's NSGA-II run seeds local refinement and (via
   `save_pareto`) produces the Pareto trade-space plots, so there is no
   separate exploration command. Writes:

   ```text
   results/hybrid_optimizer/best_designs.csv
   results/hybrid_optimizer/best_designs_summary.csv
   results/hybrid_optimizer/<case>/hybrid_summary.json
   results/hybrid_optimizer/<case>/refined_candidates.csv
   results/nsga2_soft_targets/<case>/nsga2_population.csv
   results/nsga2_soft_targets/<case>/nsga2_tradeoffs.{png,pdf}
   ```

6. **Trade-off and convergence plots**:

   ```bash
   python src/optimization/plot_hybrid_results.py
   python src/optimization/plot_local_refinement_convergence.py
   ```

7. **Copy the submission table and validate**:

   ```bash
   cp results/hybrid_optimizer/best_designs.csv output_summary.csv
   python src/optimization/validate_obtained_optimal_designs.py
   ```

### Optional: search-strategy ablation runs

Reproduces the GA-baseline and hard-target NSGA-II comparisons used in the
paper (not required for the primary submission):

```bash
python src/optimization/run_organizer_loss_baseline.py
python src/optimization/run_nsga2_hard_targets.py
```

## Implementation map

```text
src/optimization/problem.py                            mixed-variable problem and scaling
src/optimization/global_ga.py                           pymoo global exploration
src/optimization/local_refinement.py                     Torch continuous refinement
src/optimization/run_hybrid.py                           two-stage orchestration
src/optimization/run_hybrid_experiment.py                three-case driver, also derives the Pareto plots
src/optimization/nsga2_multiobjective.py                 shared 2-objective NSGA-II problem + Pareto plotting
src/optimization/plot_hybrid_results.py                  trade-off figures
src/optimization/plot_target_attainment.py               achieved-versus-target figure
src/optimization/plot_local_refinement_convergence.py    Adam per-step convergence figure
src/optimization/run_organizer_loss_baseline.py           GA-baseline ablation
src/optimization/run_nsga2_hard_targets.py                hard-target NSGA-II ablation
models/ld_surrogate/differentiable_ld.py                  differentiable aerodynamic model
```

The XGBoost / GP / multitask-NN majority ensemble is the hard safety gate
(2-of-3 vote; reported probability is the arithmetic mean of the three).
During local refinement, the multitask network's own differentiable
feasibility probability and a stress soft-barrier provide smooth safety
signals; every proposed step is then re-checked by the full ensemble and
rolled back if it fails or worsens the official score. A physical trust
region keeps refinement near its global seed, and the three discrete
variables (rib/spar counts) stay frozen throughout.
