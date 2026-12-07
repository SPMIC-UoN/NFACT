# ChangeLog

## 07/12/2026

### Bug fixes
- nfact_stats accepts a lower case --algo (e.g. nmf). Before, it looked for G_nmf_* files that do not exist
- `python -m NFACT.qc` now runs QC instead of only parsing the arguments
- --algo is case insensitive in every command (NMF, nmf, Nmf) and ignores surrounding spaces
- nfact_Qc no longer crashes with a TypeError on CIFTI components with subcortical voxels when the decomp logs or seed files are unavailable. The volume part of the QC CIFTI now comes from the input CIFTI itself

### New Features
- nfact_inspect: describe NFACT outputs (stages, algorithms, dims, formats, subjects, arguments) from headers only, with --json
- --json on every command prints a JSON run summary on stdout (status, error, output files, duration)
- NO_COLOR environment variable and --no-color flag turn off coloured output
- AGENTS.md: guidance for AI agents running or developing NFACT

## 02/03/2026

### Bug fixes
- None

### New Features
- nfact_decomp now uses CCA for projections
- Removed UMAP as dependency 

## 27/02/2026

### Bug fixes
- None

### New Features
- nfact_stats loadings now thresholds components

## 20/02/2026

### Bug fixes
- None

### New Features
- Added in ICASSO graph style (extensively tested)
- Cumulative and per component R2 now reported
- nfact_decomp now has option to use previously ran matrix (do not need to move matrix to a nfact_decomp folder)
- Thresholding for nfact_dr and decomp now turned off by default
- Updated documentation  

## 19/12/2025

### Bug fixes
- None

### New Features
- Documentation now hosted on readthedocs
- Readme stripped down to be more readable
- Added OHBM abstract pictures

## 16/12/2025

Iterative NMF

### Bug fixes
- Fixed nfact_config pipeline error that crashed the pipeline json creator

### New Features
- Added in NMF-sso (iterative NMF)
- NMF-sso can be turned turned off
- Number of iteration and ability to parallelize the process


## NFACT V2

This is will be the first and last new edition. Moving to rolling releases after v2

### Bug fixes
- Fixed nfact dual regression multicore processing on SLURM so dual regression multicore processing works correctly
- Fixed nfact_pp cifti filetree seeds. Seeds now always refelect that in the filetree

### New Features
- nfact_stats. New Module to creating statistical maps for PALM/randomise and component loadings
- nfact_config. Now can compress fdt_matrix2.dot to save space as lz4 files.
- nfact_decomp & nfact_dr can handle compressed lz4 fdt_matrix2.dot