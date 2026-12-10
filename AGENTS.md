# AGENTS.md

Guidance for AI agents that **run** NFACT on data, or **change** the NFACT code.
Human documentation is at <https://nfact.readthedocs.io>. The `docs/` folder holds the source.

NFACT (Non-negative matrix Factorisation of Tractography data) decomposes
tractography connectivity matrices into paired components:

- grey matter maps, `G_`, on the seed (surface vertices and/or voxels);
- white matter maps, `W_`, in the tract space (a volume).

It then dual-regresses the group components back to each subject.

---

## Rules for agents

1. **Inspect before acting.** Run `nfact_inspect <folder> --json` to see which stages have run, the algorithms and dimensions available, the file formats, the vertex and voxel counts, the subjects, and the arguments used last time. It reads headers only and takes about a second.
2. **Run commands with `--json`** (or set `NFACT_JSON=1`).
   - stdout is then a single JSON object (schema below).
   - Everything the command normally prints, including FSL and Workbench output, goes to stderr.
   - Check `status` and `exit_code`. Do not parse the log text.
3. **Set `NO_COLOR=1`** (or pass `--no-color`) when you read human output or log files, to drop the ANSI colour codes. `--json` does this automatically.
4. **Errors stop the command.** NFACT prints the error message and exits with code 1. argparse errors exit with code 2. In JSON mode the summary's `error` field carries the message. Fix the cause and rerun; do not retry blindly.
5. **Do not pass `-O/--overwrite` unless the user asks.** It deletes the previous output folder for that stage.
6. **Never modify input data** (subject folders, bedpostX, warps, seeds).
7. **Expect long run times.**
   - `nfact_pp` runs probtrackx2: hours per subject on CPU, much faster with `--gpu`.
   - `nfact_decomp` takes minutes to hours.
   - `nfact_dr` scales with the number of subjects.
   - Run these in the background, or on a cluster with `-C/--cluster`, and wait for them to exit. Do not poll their output files.
8. **Ask the user** before choosing scientific parameters they have not given, such as `--dim`, `--algo`, seeds, thresholds or atlases.

---

## Pipeline

```
nfact_config ─► nfact_pp ─► nfact_decomp ─► nfact_Qc ─► nfact_dr ─► nfact_stats
 (optional)    tractography  group NMF/ICA   QC maps    per-subject   loadings / statsmap / interp
```

`nfact` runs pp → decomp → Qc → dr in one go. Use `-c config` for full control, and `-P` / `-Q` / `-D` to skip pp, Qc or dr.

| Command | Purpose | Key inputs | Writes |
|---|---|---|---|
| `nfact_config` | Write config files and subject lists | `-C` pipeline config, `-D` decomp config, `-s` subject list | `<-o>/nfact_config.*` |
| `nfact_pp` | probtrackx2 `--omatrix2` per subject | `-l` subject list, `-o`, `-s` seeds, `-w` warps (std2diff diff2std), `-b` bedpostX, or `-f hcp` / `-f hcp_cifti` | `<-o>/nfact_pp/<subject>/omatrix2/` and `seeds_for_decomp.txt`, `roi_for_decomp.txt` |
| `nfact_decomp` | Group average matrix, then NMF (with SSO) or ICA | `-l`, `-o`, `-s seeds.txt`, `-r roi.txt`, `-d dim`, `-a NMF\|ICA`, `-C` CIFTI | `<-o>/nfact_decomp/` |
| `nfact_Qc` | Hitmaps and masks of the decomposition | `-n <nfact_decomp folder>`, `-d`, `-a` | `<nfact_decomp>/nfactQc/` |
| `nfact_dr` | Dual regression of group components to subjects | `-l`, `-o`, `-s`, `-r`, `-d <nfact_decomp folder>`, `-a`, `-D` CIFTI | `<-o>/nfact_dr/<ALGO>/` |
| `nfact_stats loadings` | Subject-to-group similarity per component | `-n <nfact_decomp folder>`, `-l <dr subject list>`, `-o`, `-d`, `-a` | `<-o>/nfact_stats/{G,W}_component_loadings.csv` |
| `nfact_stats statsmap` | Merge chosen components into one network map, group and per subject | `-n`, `-o`, `-d`, `-a`, `-c` components, `-m` name, `-G` group only | `<-o>/nfact_stats/` |
| `nfact_stats interp` | Mixture model the components (MELODIC style) and name them by grey matter (`-A`) and/or white matter (`-W`) atlas networks, with their composition | `-n`, `-o`, `-d`, `-a`, `-A` atlas, `-L` labels, `--component_surfaces`, `-W` WM atlas, `--wm_labels` FSL XML | `<-o>/nfact_stats/{G,W}_<name>_<ALGO>_dim<N>_{definitions,composition}.csv`, `<-o>/nfact_stats/mixture_model/` |
| `nfact_inspect` | Describe outputs (read-only) | folder or file, `--json` | nothing |
| `nfact_gui` | Desktop GUI that builds and runs the commands above | none | none |

The `-n` flag means "the `nfact_decomp` folder" in `nfact_Qc` and `nfact_stats`. In `nfact_dr` the same folder is given with `-d/--nfact_decomp_dir`. `nfact_dr -d` is not a dimension.

Run `<command> --help`, or `-hh` for verbose help with examples, for every option. `--json` and `--no-color` work on every command, although `--help` does not list them.

### Typical agent session

```bash
export NO_COLOR=1
nfact_inspect /data/study --json                      # what exists already?
nfact_pp -f hcp_cifti -l /data/study/sublist -o /data/study --gpu --json
nfact_decomp -l /data/study/sublist -o /data/study \
  -s /data/study/nfact_pp/seeds_for_decomp.txt -r /data/study/nfact_pp/roi_for_decomp.txt \
  -d 100 -a NMF -C --json
nfact_Qc -n /data/study/nfact_decomp -d 100 -a NMF --json
nfact_dr -l /data/study/sublist -o /data/study -d /data/study/nfact_decomp \
  -s /data/study/nfact_pp/seeds_for_decomp.txt -r /data/study/nfact_pp/roi_for_decomp.txt -a NMF -D --json
nfact_stats interp -n /data/study/nfact_decomp -d 100 -a NMF -o /data/study \
  -W $FSLDIR/data/atlases/JHU/JHU-ICBM-tracts-prob-1mm.nii.gz \
  --wm_labels $FSLDIR/data/atlases/JHU-tracts.xml --wm_name jhu --json
nfact_inspect /data/study --json                      # confirm the outputs
```

A subject list is a text file with one absolute subject folder per line. Create it with `nfact_config -s <folder>`.

---

## Output layout and naming

```
<outdir>/
├── nfact_pp/<subject>/omatrix2/   fdt_matrix2.dot(.lz4), coords_for_fdt_matrix2,
│                                  tract_space_coords_for_fdt_matrix2, lookup_tractspace_fdt_matrix2.nii.gz
├── nfact_decomp/
│   ├── components/<ALGO>/decomp/      G_<ALGO>_dim<N>.<ext>, W_<ALGO>_dim<N>.nii.gz
│   ├── components/<ALGO>/normalised/  G_<ALGO>_norm_dim<N>…, W_<ALGO>_norm_dim<N>…   (-N)
│   ├── components/<ALGO>/WTA/         G_<ALGO>_WTA_dim<N>…, W_<ALGO>_WTA_dim<N>…     (-W)
│   ├── group_averages/                average matrix, coords, lookup_tractspace
│   ├── nfactQc/                       hitmaps and masks
│   └── logs/                          one log per run; the "Input arguments" JSON block records every parameter
├── nfact_dr/<ALGO>/                   G_<subject>_dim<N>…, W_<subject>_dim<N>.nii.gz, normalised/
└── nfact_stats/                       component loadings, statsmaps, *_definitions.csv
```

- `<ALGO>` is upper case, `NMF` or `ICA`. `--algo` is case-insensitive on the command line.
- Grey matter `<ext>` depends on the seeds and on `-C`/`-D`:
  - `.dscalar.nii`: CIFTI, both hemispheres plus subcortical voxels;
  - `.func.gii`: one file per surface seed, e.g. `G_sub01_dim100_left_seed.func.gii`;
  - `.nii.gz`: volume seeds.
- Several dimensions can sit side by side (`dim50`, `dim100`). Always pass `-d` to pick one.
- **Components are zero-indexed** everywhere:
  - map 0 in the image is component 0;
  - CSV columns are `comp_0 … comp_<N-1>`;
  - `nfact_stats statsmap -c 3 7` means the 4th and 8th maps.

## Thresholds and data conventions

- `nfact_decomp -t <z>` z-thresholds components to remove noise. The default is 0, which means no thresholding.
- `nfact_stats statsmap` z-scores **each component separately** within the seed or tract space, then keeps z > `-t` (default 2). `-t 0` turns this off.
- `nfact_stats interp` does not threshold. It noise normalises each component by the residual of `group_averages/average_matrix2.npy` (skipped with a warning if the matrix is missing), fits a Gaussian/Gamma mixture model per component as FSL MELODIC does, and uses the posterior probabilities.
  - Components are named by `--label_by cosine` (default: P × zstat against each network mask) or `correlation` (zstat against each mask, as fslcc). `score` and the per-network columns of `_definitions.csv` hold that score; `_composition.csv` has both. `cross_check_network` is the best network by the other score; a mismatch flags an uncertain label.
  - `containment` is the share of a component in a network, `coverage` the share of the network it covers, `enrichment` containment over chance (1). Do not name components by containment: it favours large networks.
  - `probability_best` (Bayesian bootstrap) and the `containment_lower`/`containment_upper` interval need the components' smoothness. Surfaces need `--component_surfaces`; without it these columns are empty.
  - The mixture model expects sparse components. Run `nfact_decomp` with `-t 0` (the default) before `interp`.
- `interp` probabilistic WM atlases are binarised at `--wm_prob_threshold` (default 25). FSL probabilistic atlases store percentages.
- FSL atlas XML: in label atlases `index` is the voxel value; in probabilistic atlases `index` is the volume.
- **CIFTI-2 only.** nibabel cannot read CIFTI-1 files, and `nfact_inspect` flags them. Convert with:
  ```bash
  wb_command -file-convert -cifti-version-convert in.dscalar.nii 2 out.dscalar.nii
  ```
- Surface resolutions must match, or be resampled. `interp` resamples atlases when you give `--atlas_surfaces` and `--component_surfaces` (left and right, the same mesh type).
- HCP: use `-f hcp` or `hcp_cifti` for standard folder layouts. Downsampled seeds keep their `32k` file names.

---

## JSON run summary (`--json`)

```json
{
  "command": "nfact_stats",
  "status": "success",            // or "error"
  "exit_code": 0,
  "error": null,                  // error message when status is "error"
  "arguments": ["interp", "-n", "..."],
  "outdir": "/data/study/nfact_stats",
  "n_output_files": 1,
  "output_files": ["/data/study/nfact_stats/W_jhu_NMF_dim100_definitions.csv"],
  "output_files_truncated": false, // true when more than 1000 files were written
  "started": "2026-12-07T15:35:59",
  "duration_seconds": 10.86,
  "nfact_version": "0.2",
  "python_version": "3.14.9"
}
```

`output_files` lists the files under `outdir` that were written during the run.

## `nfact_inspect --json`

The report has three top-level keys:

- `type`: `nfact_directory`, `stage` or `file`.
- `stages`: one entry per stage found, keyed `nfact_pp`, `nfact_decomp`, `nfact_dr`, `nfact_stats` or `nfactQc`.
- `config_files`: the config and subject-list files found.

Each stage entry contains:

- `nfact_decomp`: `algorithms.<ALGO>.dims` and `outputs.<variant>` (a list of file records), `group_averages`, and `logs.arguments`.
- `nfact_dr`: per algorithm `subjects`, `dims`, `missing_grey`, `missing_white`, and an `example` header for each matter.
- `nfact_pp`: `complete` subjects, `incomplete` subjects (each with its missing files), and `seeds`.
- `nfact_stats`: `component_loadings`, `definitions` and `statsmaps`.

A file record holds:

- the file name, plus `matter`, `name`, `dim` and `suffix` for NFACT component files;
- for CIFTI: `n_maps`, `n_vertices`, `n_voxels`, and per-structure `structures`;
- for NIfTI: `shape`, `voxel_size_mm`, `affine`, and `grid` (e.g. `MNI152 2mm`);
- for GIFTI: `n_vertices`, and `surface_mesh` or `n_maps`;
- for CSV: `columns` and `n_rows`.

An unreadable file gets an `error` entry and does not stop the report.

---

## Changing the code

- Layout: one package per command under `NFACT/` (`preprocess`, `decomp`, `dual_reg`, `qc`, `stats`, `config`, `pipeline`, `inspector`, `gui`). Shared code lives in `NFACT/base/`.
  - Reuse what is already there before writing new helpers: `filesystem.py`, `imagehandling.py`, `matrix_handling.py`, `setup.py`, `utils.py`.
- Every command's `main` is wrapped with `@cli_entry("<command>")` from `NFACT/base/cli_output.py`, which adds `--json` and `--no-color`.
  - Call `register_outdir(<stage folder>)` once the output folder is known.
  - New commands must do the same. Add a `[project.scripts]` entry in `pyproject.toml`.
- Errors: use `error_and_exit(condition, message)`. It prints the message and exits with code 1. Keep this behaviour.
- Colours: always use `colours()` from `NFACT/base/utils.py`, which respects `NO_COLOR`. Never hard-code ANSI codes. The GUI parses colours from the commands' output, so do not turn colours off automatically when output is not a TTY.
- **Lazy imports:** heavy libraries must be imported inside the functions that use them. These are nibabel, scipy, sklearn, pandas, matplotlib, file_tree and torch. `NFACT/testing/test_import_cost.py` enforces this for every entry point.
- Style (see `CONTRIBUTING.md`):
  - numpy-style docstrings and type hints on every function;
  - descriptive names (no single-letter variables, checked by `NFACT/testing/custom_linting.py`);
  - `ruff format` and `ruff check --config ruff.toml` must pass.
- Tests:
  ```bash
  pip install -e .[dev]
  python NFACT/testing/generate_connectivity_matrix.py   # test data for the pipeline test
  xvfb-run -a python -m pytest NFACT/testing -q          # GUI tests need a display
  ruff check --config ruff.toml NFACT
  python NFACT/testing/custom_linting.py -d NFACT
  ```
  CI runs Python 3.10–3.14. Add tests for new behaviour in `NFACT/testing/test_<module>*.py`.
- Docs: update `docs/<command>_details.rst` and `CHANGELOG.md` for user-facing changes.
