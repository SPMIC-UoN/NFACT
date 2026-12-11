# ChangeLog

## 11/12/2026

### Changes
- nfact_pp uses the seeds as probtrackx2 --wtstop masks by default, so streamlines stop when they leave a seed a second time (for example on returning to the white surface). Surface seeds are passed as the .asc files nfact_pp makes from them. This makes connectivity matrices sparser; use --no_stop for the old behaviour
- nfact_pp -S JSON files may give only stopping_mask (the seeds stay the wtstop masks), and "wtstop_mask": [] turns wtstop off
- nfact_pp checks that stop and wtstop masks exist and that surface masks are .asc, instead of letting probtrackx2 fail

### New Features
- nfact_pp --no_stop: no stop or wtstop masks
- GUI: "No stop masks" toggle on the nfact_pp tab

## 10/12/2026

### Bug fixes
- nfact_decomp --gpu runs NMF in float32 instead of bfloat16. bfloat16 stopped the fit early (about 70 iterations) and gave less reproducible components (43% vs 57% reproducible across random starts on a 75-component HCP test)
- nfact_decomp --gpu now honours max_iter and tol from the decomp config (it always used 200 and 1e-4 before)
- nfact_decomp --gpu defaults to max_iter 1000 (was 200, which float32 multiplicative updates reach before converging). It stops early by tolerance, about 300 iterations at dim 75, and gives more reproducible components (67% vs 57% stable). A decomp config's max_iter still wins
- nfact_decomp --gpu no longer sets torch's default dtype to bfloat16 for the rest of the process

### New Features
- Own float32 GPU NMF solver that never forms the full reconstruction, using about a third of the GPU memory torchnmf needs in float32. torchnmf is no longer a dependency; the gpu extra installs torch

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