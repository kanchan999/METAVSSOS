# Installation Guide

The repository has two installable components:

1. **Python pipeline** — required to run NSGA-II, MODE, MOEA/D and to
   compute metrics, run statistical tests, and generate tables.
2. **MATLAB pipeline** — required to (re)run the SOS-based algorithms
   (WCSM, PSSM, moment-SOS). Optional if you only want to re-run the
   metric pipeline on the bundled raw data.

## Python pipeline

### Prerequisites

- Python 3.10 or newer (tested with 3.12)
- pip

### Installation

```bash
# Recommended: use a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Verify the installation

```bash
python smoke_test.py
```

If the smoke test prints "all checks passed", the Python side is
ready to use.

## MATLAB pipeline (optional)

### Prerequisites

- **MATLAB R2023a or newer** (tested with R2024a on Windows 10)
- **YALMIP** (https://yalmip.github.io) — open source, free to use
- **MOSEK 10.2** (https://www.mosek.com) — academic license is free
  but must be activated separately

### Setting up YALMIP

```matlab
% Download YALMIP from https://github.com/yalmip/YALMIP
% Add its top-level folder to your MATLAB path:
addpath(genpath('/path/to/YALMIP'))
savepath  % to persist between sessions
```

### Setting up MOSEK

1. Apply for an academic license at
   <https://www.mosek.com/products/academic-licenses/>
2. Install MOSEK 10.x following the official installation guide.
3. Add the MOSEK MATLAB toolbox to your MATLAB path:

   ```matlab
   addpath('/path/to/mosek/10.2/toolbox/r2017aom')
   ```

   (Adjust the trailing folder to match your installed MOSEK
   version.)

4. Verify the MOSEK installation:

   ```matlab
   mosekdiag
   ```

### Verify the MATLAB pipeline

After both YALMIP and MOSEK are installed:

```matlab
cd matlab
run_all_sos(struct('problems', {{'p4'}}, 'algorithms', {{'wcsm'}}))
```

This runs WCSM on the small convex bi-objective problem P4. Expected
output: a `wcsm_P4.csv` file in `../results/` and a per-trial log
showing "wrote ... (51 points)".

## Common issues

**"pymoo is not installed."**
   Run `pip install pymoo>=0.6.0`.

**"pymoode is not installed."**
   Run `pip install pymoode>=0.2.0`. This package provides the GDE3
   implementation used as our MODE.

**MATLAB: "License Manager Error -8: User specified a system not authorized
for use of MOSEK."**
   Your MOSEK license file is missing or invalid. Check
   `~/.mosek/mosek.lic` (Linux/macOS) or
   `C:\Users\<you>\mosek\mosek.lic` (Windows).

**MATLAB: "Undefined function 'sdpvar'..."**
   YALMIP is not on the MATLAB path. Re-run the `addpath` command.

**`pip install` fails with compiler errors on `pymoo`.**
   `pymoo` falls back to pure Python if Cython compilation fails;
   the warning is harmless. Performance will be slower but
   functionally identical.
