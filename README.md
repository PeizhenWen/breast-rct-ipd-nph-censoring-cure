# Surrogate End Points and Overall Survival in Randomized Breast Cancer Trials

Reproducible statistical code, plotting routines, and frozen aggregate summary tables for the study above, based solely on open-access public datasets.

## Contents

### `code/`
- `code/scorecard_horizons.py`
- `code/stage1_master_analysis.py`
- `code/stage2_generate_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/ctgov_paired_surrogate_os_hrs.csv`
- `results/esmo_mcbs_v2_breast_63.csv`
- `results/master_paired_surrogate_os_corpus.csv`
- `results/master_results.json`
- `results/module2_participant_flow_censoring_audit.csv`
- `results/systemic_breast_phase3_rcts_252.csv`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
