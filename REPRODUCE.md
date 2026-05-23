# How to reproduce the paper results

There are three levels of reproduction, depending on how much you
want to re-run from scratch.

## Level 1: Re-derive tables and statistics from the bundled raw data

This is the fastest and does not require MOSEK. It re-runs the
metric pipeline on the CSV files already in `results/`.

```bash
python compute_metrics.py
python statistical_tests.py
python generate_tables.py
```

Expected output:
- `results/metrics_summary.csv` — per-(algorithm, problem) means and stds
- `results/friedman_results.csv` — chi-squared statistics
- `results/posthoc_*.csv` — Holm-corrected pairwise p-values
- `results/tables/table_*.tex` — manuscript LaTeX tables

Total time: under 30 seconds on a modern laptop.

## Level 2: Re-run the metaheuristics from scratch

This re-runs NSGA-II, MODE, and MOEA/D over 30 seeds per problem,
producing the 720 raw CSV files in `results/`. Approximately 5–10
minutes on a modern laptop.

```bash
python run_metaheuristics.py
# or to run just one problem:
python run_metaheuristics.py --problems P8
```

Then run the metric pipeline:

```bash
python compute_metrics.py
python statistical_tests.py
python generate_tables.py
```

Numerical results will be reproducible up to floating-point rounding
because all random seeds are fixed (1000 through 1029).

## Level 3: Re-run the SOS algorithms from scratch (MATLAB)

This requires MATLAB + YALMIP + MOSEK. See `INSTALL.md`.

```matlab
cd matlab
run_all_sos
```

Or to run a subset:

```matlab
run_all_sos(struct('problems', {{'p8'}}))
run_all_sos(struct('algorithms', {{'wcsm','moment_sos'}}, 'problems', {{'p1','p6'}}))
```

This produces the 24 SOS output files (`wcsm_P*.csv`, `pssm_P*.csv`,
`moment_sos_P*.csv`) and `timings_sos.csv` in `../results/`.

Total time: ~30 minutes (the tri-objective problems P1 and P6 dominate
the wall time because they require 1326 SDPs each rather than 51).

## Re-deriving the P8 problem constants

The Q, q, c constants for the diabetes regression problem are baked
into `problems.py` and `matlab/problems/p8.m`. If you want to verify
how they were derived from the `scikit-learn` diabetes dataset:

```bash
cd scripts
python build_p8_data.py
```

This prints the constants and saves a `p8_constants.npz` file for
reference. To regenerate the manuscript's P8 figures:

```bash
python build_p8_figures.py
```

## Notes on reproducibility

- All random seeds in the metaheuristic experiments are fixed:
  trials 1–30 use seeds `1000`–`1029` for every algorithm and every
  problem.
- The SOS algorithms are deterministic; their outputs depend only on
  the YALMIP/MOSEK build and machine arithmetic, not on randomness.
- The reference Pareto fronts used for IGD are constructed by pooling
  the non-dominated points across all algorithm outputs and all
  trials. For P8, the analytically computed Pareto curve
  (`results/reference_fronts/P8.csv`) is used directly.
- Wall-clock times reported in the paper were measured on the
  hardware described in Appendix C of the manuscript and are
  intended as orders-of-magnitude comparisons, not absolute
  benchmarks.

## Common gotchas

**"results/foo.csv: No such file or directory"**
   You are running a Python script from the wrong directory. All
   scripts should be run from the repository root, not from inside
   `scripts/` or `matlab/`.

**Friedman test reports N=7 instead of N=8**
   Some P8 result files are missing. Check:
   ```bash
   ls results/*_P8*.csv | wc -l
   # Should be 90 metaheuristic + 3 SOS = 93 files
   ```

**MATLAB writes results to `../results/` instead of `results/`**
   This is expected. The `matlab/` folder is one level below the
   project root, and `save_front.m` writes to `../results/`. The
   Python scripts then read from the same `results/` directory.
