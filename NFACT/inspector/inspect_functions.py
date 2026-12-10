"""
Functions for nfact_inspect.

Describe NFACT output folders from file names and image
headers only, without loading image data. nibabel is
imported inside the functions that need it so the command
starts quickly.
"""

import csv
import json
import os
import re

from NFACT.base.cli_output import strip_ansi

STAGES = ("nfact_pp", "nfact_decomp", "nfact_dr", "nfact_stats", "nfactQc")
CONFIG_EXTENSIONS = (".pipeline", ".decomp", ".sublist")
COMPOUND_EXTENSIONS = (
    ".dscalar.nii",
    ".dlabel.nii",
    ".dtseries.nii",
    ".func.gii",
    ".shape.gii",
    ".label.gii",
    ".surf.gii",
    ".nii.gz",
    ".dot.lz4",
)
COMPONENT_FILE = re.compile(
    r"^(?P<matter>[GW])_(?P<name>.+?)_dim(?P<dim>\d+)(?P<rest>.*)$"
)
OMATRIX2_FILES = (
    "coords_for_fdt_matrix2",
    "tract_space_coords_for_fdt_matrix2",
    "lookup_tractspace_fdt_matrix2.nii.gz",
)
KNOWN_GRIDS = {
    ((91, 109, 91), 2.0): "MNI152 2mm",
    ((182, 218, 182), 1.0): "MNI152 1mm",
}
MAX_LISTED = 20


def split_extension(filename: str) -> tuple:
    """
    Split a file name into stem and extension,
    keeping compound imaging extensions together.

    Parameters
    ----------
    filename: str
        file name

    Returns
    -------
    tuple: (stem, extension)
    """
    for ext in COMPOUND_EXTENSIONS:
        if filename.endswith(ext):
            return filename[: -len(ext)], ext
    return os.path.splitext(filename)


def file_format(filename: str) -> str:
    """
    Format of a file from its extension.

    Parameters
    ----------
    filename: str
        file name

    Returns
    -------
    str: cifti, nifti, gifti, csv, npy or other
    """
    ext = split_extension(filename)[1]
    if ext in (".dscalar.nii", ".dlabel.nii", ".dtseries.nii"):
        return "cifti"
    if ext in (".nii", ".nii.gz"):
        return "nifti"
    if ext.endswith(".gii"):
        return "gifti"
    if ext in (".csv", ".npy"):
        return ext[1:]
    return "other"


def parse_component_name(filename: str) -> dict:
    """
    Parse an NFACT component file name, for example
    G_NMF_norm_dim100.dscalar.nii or W_sub01_dim50.nii.gz.

    Parameters
    ----------
    filename: str
        file name

    Returns
    -------
    dict: matter (grey/white), name, dim and suffix,
          or None if the name is not an NFACT component file
    """
    stem = split_extension(filename)[0]
    match = COMPONENT_FILE.match(stem)
    if not match:
        return None
    return {
        "matter": "grey" if match["matter"] == "G" else "white",
        "name": match["name"],
        "dim": int(match["dim"]),
        "suffix": match["rest"].lstrip("_") or None,
    }


def _rounded(values) -> list:
    """
    Round numbers for display.

    Parameters
    ----------
    values: iterable
        numbers or nested lists of numbers

    Returns
    -------
    list: rounded values
    """
    import numpy as np

    return np.round(np.asarray(values, dtype=float), 4).tolist()


def describe_cifti(path: str) -> dict:
    """
    Describe a CIFTI file from its header.

    Parameters
    ----------
    path: str
        path to CIFTI file

    Returns
    -------
    dict: number of maps and brain structures
    """
    import nibabel as nib

    img = nib.load(path)
    if not isinstance(img, nib.Cifti2Image):
        return {
            "format": "cifti",
            "cifti_version": 1,
            "warning": (
                "CIFTI-1 file, nibabel cannot read it. Convert with: "
                "wb_command -file-convert -cifti-version-convert <in> 2 <out>"
            ),
        }
    maps = img.header.get_axis(0)
    models = img.header.get_axis(1)
    structures = {}
    n_vertices = 0
    n_voxels = 0
    for name, _, model in models.iter_structures():
        short = name.replace("CIFTI_STRUCTURE_", "")
        if model.surface_mask.any():
            count = int(model.surface_mask.sum())
            n_vertices += count
            structures[short] = {
                "type": "surface",
                "vertices": count,
                "surface_vertices": int(model.nvertices[name]),
            }
        else:
            count = int(model.volume_mask.sum())
            n_voxels += count
            structures[short] = {"type": "volume", "voxels": count}
    description = {
        "format": "cifti",
        "cifti_version": 2,
        "map_type": type(maps).__name__.replace("Axis", "").lower(),
        "n_maps": len(maps),
        "n_vertices": n_vertices,
        "n_voxels": n_voxels,
        "structures": structures,
    }
    if n_voxels:
        description["volume_shape"] = list(models.volume_shape)
        description["affine"] = _rounded(models.affine)
    return description


def describe_nifti(path: str) -> dict:
    """
    Describe a NIfTI file from its header.

    Parameters
    ----------
    path: str
        path to NIfTI file

    Returns
    -------
    dict: shape, voxel size, data type and affine
    """
    import nibabel as nib

    img = nib.load(path)
    shape = [int(size) for size in img.shape]
    zooms = _rounded(img.header.get_zooms()[:3])
    description = {
        "format": "nifti",
        "shape": shape,
        "n_maps": shape[3] if len(shape) > 3 else 1,
        "voxel_size_mm": zooms,
        "dtype": str(img.header.get_data_dtype()),
        "affine": _rounded(img.affine),
    }
    if len(set(zooms)) == 1:
        grid = KNOWN_GRIDS.get((tuple(shape[:3]), zooms[0]))
        if grid:
            description["grid"] = grid
    return description


def describe_gifti(path: str) -> dict:
    """
    Describe a GIFTI file from its data arrays.

    Parameters
    ----------
    path: str
        path to GIFTI file

    Returns
    -------
    dict: number of data arrays, vertices and
          whether it is a surface mesh
    """
    import nibabel as nib

    img = nib.load(path)
    intents = [nib.nifti1.intent_codes.label[array.intent] for array in img.darrays]
    is_surface = "pointset" in intents and "triangle" in intents
    first = img.darrays[0] if img.darrays else None
    return {
        "format": "gifti",
        "surface_mesh": is_surface,
        "n_maps": 0 if is_surface else len(img.darrays),
        "n_vertices": int(first.dims[0]) if first is not None else 0,
    }


def describe_csv(path: str) -> dict:
    """
    Describe a CSV file: columns and number of rows.

    Parameters
    ----------
    path: str
        path to CSV file

    Returns
    -------
    dict: columns and row count
    """
    with open(path, newline="") as csv_file:
        reader = csv.reader(csv_file)
        columns = next(reader, [])
        n_rows = sum(1 for _ in reader)
    return {"format": "csv", "columns": columns, "n_rows": n_rows}


def describe_file(path: str) -> dict:
    """
    Describe a file from its name and header.

    Parameters
    ----------
    path: str
        path to file

    Returns
    -------
    dict: file description. Unreadable files
          get an "error" entry instead.
    """
    filename = os.path.basename(path)
    description = {"file": filename}
    component = parse_component_name(filename)
    if component:
        description.update(component)
    describers = {
        "cifti": describe_cifti,
        "nifti": describe_nifti,
        "gifti": describe_gifti,
        "csv": describe_csv,
    }
    fmt = file_format(filename)
    try:
        if fmt in describers:
            description.update(describers[fmt](path))
        else:
            description.update({"format": fmt, "bytes": os.path.getsize(path)})
    except Exception as error:
        description.update({"format": fmt, "error": str(error)})
    return description


def list_files(directory: str) -> list:
    """
    Sorted file names in a directory, ignoring
    hidden files and sub-directories.

    Parameters
    ----------
    directory: str
        directory

    Returns
    -------
    list: file names
    """
    if not os.path.isdir(directory):
        return []
    return sorted(
        name
        for name in os.listdir(directory)
        if not name.startswith(".") and os.path.isfile(os.path.join(directory, name))
    )


def list_dirs(directory: str) -> list:
    """
    Sorted sub-directory names in a directory.

    Parameters
    ----------
    directory: str
        directory

    Returns
    -------
    list: sub-directory names
    """
    if not os.path.isdir(directory):
        return []
    return sorted(
        name
        for name in os.listdir(directory)
        if not name.startswith(".") and os.path.isdir(os.path.join(directory, name))
    )


def read_log_arguments(log_file: str) -> dict:
    """
    Read the input arguments that NFACT writes
    to the top of its log files.

    Parameters
    ----------
    log_file: str
        path to log file

    Returns
    -------
    dict: input arguments, or None if not found
    """
    with open(log_file, errors="replace") as log:
        text = strip_ansi(log.read())
    marker = text.find("Input arguments:")
    if marker == -1:
        return None
    start = text.find("{", marker)
    try:
        arguments, _ = json.JSONDecoder().raw_decode(text[start:])
    except (ValueError, json.JSONDecodeError):
        return None
    return arguments


def inspect_logs(directory: str) -> dict:
    """
    Summarise a logs folder and read the arguments
    from the most recent log.

    Parameters
    ----------
    directory: str
        logs directory

    Returns
    -------
    dict: number of logs, latest log and its arguments
    """
    logs = [
        os.path.join(directory, name)
        for name in list_files(directory)
        if name.endswith(".log")
    ]
    if not logs:
        return None
    latest = max(logs, key=os.path.getmtime)
    return {
        "n_logs": len(logs),
        "latest": os.path.basename(latest),
        "arguments": read_log_arguments(latest),
    }


def component_outputs(directory: str) -> list:
    """
    Describe the NFACT component files in a directory.

    Parameters
    ----------
    directory: str
        directory

    Returns
    -------
    list: file descriptions
    """
    return [
        describe_file(os.path.join(directory, name))
        for name in list_files(directory)
        if parse_component_name(name)
    ]


def inspect_decomp(directory: str) -> dict:
    """
    Describe an nfact_decomp folder.

    Parameters
    ----------
    directory: str
        nfact_decomp folder

    Returns
    -------
    dict: algorithms, dimensions, output files,
          group averages, logs and QC
    """
    components = os.path.join(directory, "components")
    algorithms = {}
    for algo in list_dirs(components):
        outputs = {
            variant: component_outputs(os.path.join(components, algo, variant))
            for variant in list_dirs(os.path.join(components, algo))
        }
        dims = sorted({record["dim"] for files in outputs.values() for record in files})
        algorithms[algo] = {"dims": dims, "outputs": outputs}
    report = {
        "stage": "nfact_decomp",
        "path": os.path.abspath(directory),
        "algorithms": algorithms,
        "group_averages": list_files(os.path.join(directory, "group_averages")),
        "logs": inspect_logs(os.path.join(directory, "logs")),
    }
    qc_directory = os.path.join(directory, "nfactQc")
    if os.path.isdir(qc_directory):
        report["nfactQc"] = inspect_qc(qc_directory)
    return report


def inspect_dr(directory: str) -> dict:
    """
    Describe an nfact_dr folder. Only the first
    subject's grey and white matter headers are read.

    Parameters
    ----------
    directory: str
        nfact_dr folder

    Returns
    -------
    dict: per algorithm subjects, dimensions,
          missing files and an example header
    """
    algorithms = {}
    for algo in list_dirs(directory):
        if algo == "logs":
            continue
        algo_dir = os.path.join(directory, algo)
        found = {}
        for name in list_files(algo_dir):
            parsed = parse_component_name(name)
            if parsed:
                key = (parsed["name"], parsed["dim"])
                found.setdefault(key, {})[parsed["matter"]] = name
        subjects = sorted({subject for subject, _ in found})
        examples = {}
        for files in found.values():
            for matter, name in files.items():
                if matter not in examples:
                    examples[matter] = describe_file(os.path.join(algo_dir, name))
        algorithms[algo] = {
            "n_subjects": len(subjects),
            "subjects": subjects,
            "dims": sorted({dim for _, dim in found}),
            "missing_grey": sorted(
                subject for (subject, _), files in found.items() if "grey" not in files
            ),
            "missing_white": sorted(
                subject for (subject, _), files in found.items() if "white" not in files
            ),
            "normalised": os.path.isdir(os.path.join(algo_dir, "normalised")),
            "example": examples,
            "other_folders": [
                name for name in list_dirs(algo_dir) if name != "normalised"
            ],
        }
    return {
        "stage": "nfact_dr",
        "path": os.path.abspath(directory),
        "algorithms": algorithms,
        "logs": inspect_logs(os.path.join(directory, "logs")),
    }


def inspect_stats(directory: str) -> dict:
    """
    Describe an nfact_stats folder.

    Parameters
    ----------
    directory: str
        nfact_stats folder

    Returns
    -------
    dict: component loadings, interp definitions and
          composition, mixture model maps, stats maps
          and other files
    """
    report = {
        "stage": "nfact_stats",
        "path": os.path.abspath(directory),
        "component_loadings": [],
        "definitions": [],
        "statsmaps": [],
        "mixture_model": [],
        "other": [],
    }
    for name in list_files(directory):
        path = os.path.join(directory, name)
        if name.endswith("component_loadings.csv"):
            report["component_loadings"].append(describe_file(path))
        elif name.endswith(("_definitions.csv", "_composition.csv")):
            report["definitions"].append(describe_file(path))
        elif file_format(name) in ("cifti", "nifti", "gifti"):
            report["statsmaps"].append(describe_file(path))
        else:
            report["other"].append(name)
    mixture_dir = os.path.join(directory, "mixture_model")
    if os.path.isdir(mixture_dir):
        report["mixture_model"] = [
            describe_file(os.path.join(mixture_dir, name))
            for name in list_files(mixture_dir)
        ]
    report["subfolders"] = [
        name for name in list_dirs(directory) if name != "mixture_model"
    ]
    return report


def inspect_qc(directory: str) -> dict:
    """
    Describe an nfactQc folder.

    Parameters
    ----------
    directory: str
        nfactQc folder

    Returns
    -------
    dict: QC files
    """
    return {
        "stage": "nfactQc",
        "path": os.path.abspath(directory),
        "files": [
            describe_file(os.path.join(directory, name))
            for name in list_files(directory)
        ],
    }


def inspect_pp(directory: str) -> dict:
    """
    Describe an nfact_pp folder: which subjects have
    a complete omatrix2 and what seeds were used.

    Parameters
    ----------
    directory: str
        nfact_pp folder

    Returns
    -------
    dict: complete and incomplete subjects, seeds
    """
    complete = []
    incomplete = {}
    seeds = None
    for subject in list_dirs(directory):
        omatrix = os.path.join(directory, subject, "omatrix2")
        if not os.path.isdir(omatrix):
            continue
        present = set(list_files(omatrix))
        missing = [name for name in OMATRIX2_FILES if name not in present]
        if not ({"fdt_matrix2.dot", "fdt_matrix2.dot.lz4"} & present):
            missing.append("fdt_matrix2.dot")
        if missing:
            incomplete[subject] = missing
        else:
            complete.append(subject)
        seeds_file = os.path.join(directory, subject, "seeds.txt")
        if seeds is None and os.path.isfile(seeds_file):
            with open(seeds_file) as seed_list:
                seeds = [
                    os.path.basename(line.strip()) for line in seed_list if line.strip()
                ]
    return {
        "stage": "nfact_pp",
        "path": os.path.abspath(directory),
        "n_subjects": len(complete) + len(incomplete),
        "n_complete": len(complete),
        "complete": complete,
        "incomplete": incomplete,
        "seeds": seeds,
    }


STAGE_INSPECTORS = {
    "nfact_pp": inspect_pp,
    "nfact_decomp": inspect_decomp,
    "nfact_dr": inspect_dr,
    "nfact_stats": inspect_stats,
    "nfactQc": inspect_qc,
}


def config_files(directory: str) -> list:
    """
    NFACT config and subject list files in a directory.

    Parameters
    ----------
    directory: str
        directory

    Returns
    -------
    list: dicts of file name and, for subject
          lists, the number of subjects
    """
    found = []
    for name in list_files(directory):
        if not name.endswith(CONFIG_EXTENSIONS):
            continue
        record = {"file": name}
        if name.endswith(".sublist"):
            with open(os.path.join(directory, name)) as sublist:
                record["n_subjects"] = sum(1 for line in sublist if line.strip())
        found.append(record)
    return found


def enclosing_stage(path: str) -> str:
    """
    The NFACT stage folder that is, or contains,
    a directory. nfactQc inside nfact_decomp is
    reported as its own stage.

    Parameters
    ----------
    path: str
        absolute directory path

    Returns
    -------
    str: stage folder, or None
    """
    current = path.rstrip(os.sep)
    while current and current != os.path.dirname(current):
        if os.path.basename(current) in STAGE_INSPECTORS:
            return current
        current = os.path.dirname(current)
    return None


def inspect_path(path: str) -> dict:
    """
    Describe an NFACT output folder, a single
    NFACT stage folder or a single file.

    Parameters
    ----------
    path: str
        path to inspect

    Returns
    -------
    dict: report. An empty "stages" dict means no
          NFACT outputs were found.
    """
    path = os.path.abspath(path)
    if os.path.isfile(path):
        return {"type": "file", "path": path, **describe_file(path)}
    stage_dir = enclosing_stage(path)
    if stage_dir:
        name = os.path.basename(stage_dir)
        return {
            "type": "stage",
            "path": stage_dir,
            "stages": {name: STAGE_INSPECTORS[name](stage_dir)},
        }
    stages = {
        stage: STAGE_INSPECTORS[stage](os.path.join(path, stage))
        for stage in STAGES
        if os.path.isdir(os.path.join(path, stage))
    }
    return {
        "type": "nfact_directory",
        "path": path,
        "stages": stages,
        "config_files": config_files(path),
    }
