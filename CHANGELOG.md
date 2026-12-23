# ChangeLog

## 23/12/2026

### Bug fixes
- nfact --pp_skip and nfact --file_tree no longer crash with a TypeError when run from the command line. Neither needs --seed, --warps or --bpx
- nfact run from the command line without --roi or --file_tree (e.g. volume seeds) no longer crashes with a KeyError
- nfact run from the command line no longer crashes with a TypeError when nfact_pp starts tractography (n_cores was None)
- nfact_decomp accepts iterations and n_cores as strings, which is how the nfact command line and nfact_config -C files give their defaults. NMF with SSO crashed with a TypeError on them
- nfact passes --threshold (or the config file's nfact_qc threshold) to nfact_Qc. Before, any non-zero value was replaced by 2. An invalid threshold now stops nfact before any stage runs
- nfact_Qc surface hitmaps (GIFTI, and the cortex of CIFTI) use the threshold given. Before, they were always thresholded at z > 1
- nfact --cluster, --queue, --cluster_ram, --cluster_time and --cluster_qos on the command line reach nfact_pp and nfact_dr. Before, they were ignored without a warning and everything ran locally. nfact_decomp and nfact_Qc always run where nfact is started
- nfact --rf_decomp is used as the ROI file for nfact_decomp and nfact_dr. Before, it was replaced by nfact_pp's roi_for_decomp.txt, and overwrote --roi if given after it. A file that does not exist stops nfact before any stage runs
- --cluster_qos no longer makes every job submission fail. fsl_sub read the option as the command to run
- Config files with the default "cluster_queue": "None" let fsl_sub choose the queue. Before, jobs were submitted to a queue called None
- --cluster_time is used for GPU jobs. Before, it was always replaced by 160 minutes, which is now only the default
- nfact_dr --cluster works with volume seeds and no ROI. It crashed with a TypeError
- nfact_dr and nfact_config -t match each grey matter component file to its seed by name. Before, files were ordered by the hemisphere of the first seed and then alphabetically, so other seed orders (e.g. thalamus, caudate, amygdala, or the hcp_cifti seeds saved without --cifti) had some seeds read back as zeros, or crashed. CIFTI components and left and right surfaces on their own were not affected. Dual regression and thresholded maps made from affected runs need to be re-run
- Seeds no longer share a name and overwrite each other. Any seed with a separate L or R in its file name (e.g. thal.L.nii.gz, caud.L.nii.gz) was called left_seed or right_seed, including volumes and second surfaces of a hemisphere. nfact_decomp and nfact_dr then saved one component file over another, and nfact_pp in surface mode put the wrong seed in seeds.txt (the left cortex in place of thal.L.nii.gz), so tractography run with these names needs to be re-run. Volumes now keep their file name, and surfaces of the same hemisphere keep theirs. One surface per hemisphere is still left_seed and right_seed, so HCP names are the same as before
- nfact_pp in surface mode stops if different seeds or ROIs have the same file name in different folders. One silently overwrote the other
- GUI: "Enable CUDA GPU acceleration" on the pipeline tab works. It sent -g, which nfact did not have, so nfact exited with an error

### New Features
- nfact -G, --gpu uses a GPU for nfact_pp, nfact_decomp and nfact_dr

### Changes
- nfact_Qc -t and nfact --threshold take two numbers, grey matter then white matter, e.g. --threshold 1 2 (the default). Decimals are allowed. By default white matter (z > 2) and cortical surface (z > 1) hitmaps are the same as before. Volume grey matter hitmaps (volume seeds, and the subcortex of CIFTI) are now thresholded at z > 1 instead of z > 2
- Config files with a single nfact_qc threshold still run: it is used for white matter, with the default for grey matter
- GUI: separate grey and white matter thresholds on the pipeline and nfact_Qc tabs

## 16/12/2026

### New Features
- nfact_decomp --averaging weight|mean (default weight; mean is the old behaviour). weight multiplies each element of the group mean by the fraction of subjects with a streamline there, so connections found in few subjects contribute less without any threshold; no element is set to zero. The averaging used is saved in group_averages/averaging.txt, and a saved group matrix is only reused by a run with the same --averaging. Group matrices saved before this have no record and count as mean, so the next default run re-averages them. Chosen as the default after comparing the two on 4 HCP subjects (NMF dim 75, SSO): weight gave more stable (median stability index 0.877 vs 0.855) and more concentrated components with the same fit
- GUI: "Group averaging" selector on the nfact_decomp tab

### Bug fixes
- GUI nfact_decomp tab: removed the second "Winner Takes All" toggle and "WTA Z-threshold" field from the Factorisation Parameters card. They sent -w and -g, which are --wm_matrix and --gm_matrix, so turning them on made nfact_decomp exit with an argparse error. Winner-takes-all is the toggle and threshold on the Outputs card (-W, -z)
- GUI nfact_decomp tab: the -X toggle is labelled "Exclude SSO (single NMF)" (was "Skip Decomp Computation")
- nfact_Qc read volume (NIfTI) component maps as int32, truncating every value below 1 to 0 (the maps are saved as floats), so the white matter hitmaps, masks and z-scored hitmaps, and those of volume grey matter seeds, depended on the arbitrary scale of the components. On a 4-subject HCP NMF dim 75 run this gave 3.4 instead of 16.7 non-zero components per tract voxel. Maps are now read as float32. CIFTI and GIFTI grey matter were not affected

## 11/12/2026

### Changes
- nfact_pp uses the seeds as probtrackx2 --wtstop masks by default, so streamlines stop when they leave a seed they have come back to (for example the white surface). Surface seeds are passed as the .asc files nfact_pp makes from them. This makes connectivity matrices sparser; use --no_stop for the old behaviour
- nfact_pp -S/--stop is replaced by -p/--pial: pial surfaces, one per surface seed, used as stop masks. nfact_pp downsamples them with the seeds and converts them to .asc with the seeds' ROIs, so they always match the seeds
- nfact_pp --ptx_options short flag is now -ptx (was -p)
- hcp and hcp_cifti filetrees: (pial) entry for the 32k pial surfaces, replacing the stop/wtstop entries in Results/Tractography
- nfact_pp checks that stop and wtstop masks exist and that surface masks are .asc before running probtrackx2

- nfact_decomp keeps the group average matrix sparse when at most 25% of it is non-zero, and NMF (CPU and GPU) decomposes it sparse. The GPU holds a sparse matrix in a fraction of the memory of a dense one. Sparse group matrices are saved as average_matrix2.npz
- fdt_matrix2 files (.dot and .dot.lz4) are parsed in parallel worker processes (up to 16, within the cores the job may use), about 3x faster than before on a 2.2 GB HCP matrix, and built straight into CSR. Used by nfact_decomp and nfact_dr
- NMF-sso now returns --dim components. Previously the clustering cut at an elbow and then merged clusters until none had a single member, so one component seen in only one run could merge distinct components (dim 75 on HCP data gave 46 components, saved as dim75, with R² 0.42 vs 0.52 for a single NMF). The dendrogram is now cut at exactly --dim clusters, as in ICASSO
- NMF-sso runs are no longer z-thresholded before clustering (z > 2 on the GPU but z > 3 on the CPU), and the final NMF starts from the unthresholded centrotypes. The GPU solver cannot move a zero in its starting point, so the thresholded start (99% zeros) locked the final white matter maps to one run's thresholded support
- NMF-sso components are ordered by stability (component 0 most stable); cluster_stats.csv has one row per output component, including the stability index and cumulative R² in output order
- nfact pipeline: a config file with an empty seed list and a file_tree no longer crashes with IndexError
- The GPU NMF solver no longer writes into the initialisation arrays it is given (on the CPU device it updated them in place)
- nfact_decomp -t/--threshold and nfact_dr -t/--threshold are removed: both always save unthresholded maps. NMF maps are already sparse (on HCP data at dim 75, 97% of each white matter map is below 1% of its peak), and a z of 2 removed about 30% of each map's weight. Old config files with a threshold entry for nfact_decomp or nfact_dr still run; the entry is ignored

### New Features
- nfact_pp --pial and --no_stop
- GUI: pial surfaces field and "No stop masks" toggle on the nfact_pp tab
- nfact_config -t/--threshold saves z-thresholded copies of the nfact_decomp and/or nfact_dr maps in a thresholded folder (e.g. W_NMF_thr2_dim75.nii.gz), leaving the originals unchanged. It thresholds as the removed -t options did (each component at mean + z * std, white matter over the tract space, grey matter within each seed), with --zscore (default 2), --dim and --algo. Seeds and ROIs are read from the logs
- GUI: "Threshold Maps (-t)" action on the nfact_config tab
- `register_outdir(path, recursive=True)` lets a command list output files in sub-folders in its --json summary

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