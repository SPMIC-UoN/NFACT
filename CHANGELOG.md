# ChangeLog

## 09/12/2026

### Changes
- nfact_stats interp no longer thresholds components or uses Dice scores. -t is removed from interp

### New Features
- nfact_stats interp noise normalises components by the residual of the group average matrix and fits FSL MELODIC's Gaussian/Gamma mixture model to each component. Probability, zstat and thresholded maps are saved in nfact_stats/mixture_model (--mm_thresh, default 0.5)
- nfact_stats interp names each component by the network with the highest cosine similarity to its mixture model weighted map (P x zstat), or by spatial correlation with --label_by correlation. Both scores are always reported, with the best network by the other score as a cross check, and the probability that each network is the best from a Bayesian bootstrap using resels estimated from the smoothness of each component
- nfact_stats interp reports each component's composition of atlas networks: containment, coverage and enrichment from the mixture model probabilities, with 95% highest density intervals
- nfact_stats interp zstat maps are regression z statistics (residual noise times the component's regression scale), so they no longer depend on how NMF splits scale between G and W
- New *_composition.csv with one row per component and network
- nfact_inspect lists composition files and mixture model maps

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