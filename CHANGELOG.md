# ChangeLog

## 10/12/2026 (nfact_dr)

### Bug fixes
- nfact_dr -a ICA failed for every subject ("unexpected keyword argument 'use_gpu'") since GPU dual regression was added
- nfact_dr loaded the group white matter components as int32, truncating every value to a whole number. Only ICA dual regression uses them; on a real NMF map 72% of non-zero voxels became 0
- nfact_dr --gpu ran NNLS in bfloat16 with an absolute stopping tolerance that was never met (always 3000 iterations, ~1% coefficient error). It now runs in float32 with a relative tolerance, matches scipy's NNLS and sends the subject matrix to the GPU in blocks
- nfact_dr parallel NNLS passed the batch size into the progress-bar label
- nfact_dr no longer imports torch at start-up
- nfact_dr -C -G ignored the GPU: cluster jobs were submitted without a GPU request and without --gpu. NMF jobs now ask fsl_sub for a GPU (-c cuda) and run NNLS on it; ICA jobs still run on the CPU

### New Features
- nfact_dr --dim chooses which dimension to regress when the decomp folder holds several. Without it the first files found are used, as before, with a warning when there is more than one dimension. The nfact pipeline passes its decomp dimension; the GUI has a Dimension field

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