"""
Save z-thresholded copies of NFACT component maps.

nfact_decomp and nfact_dr save unthresholded maps. This module
loads them back into matrix form, thresholds them with the same
functions the decomposition used (each component at
mean + z * std: white matter over the tract space, grey matter
within each seed) and saves the result next to the originals in
a thresholded folder. The original maps are not changed.
"""

import os
import re

from NFACT.base.utils import colours, error_and_exit, nprint

THRESHOLD_FOLDER = "thresholded"
WHITE_FILE = re.compile(r"^W_(?P<name>.+)_dim(?P<dim>\d+)\.nii\.gz$")


def threshold_label(zscore: float) -> str:
    """
    Function to name a z threshold for file names,
    e.g. 2 gives thr2 and 2.5 gives thr2p5.

    Parameters
    ----------
    zscore: float
        z score threshold

    Returns
    -------
    str: string
        label for file names
    """
    return "thr" + f"{zscore:g}".replace(".", "p")


def find_stage_folders(nfact_dir: str) -> dict:
    """
    Function to find the nfact_decomp and nfact_dr
    folders to threshold. The folder can be either
    stage folder or a folder holding both.

    Parameters
    ----------
    nfact_dir: str
        path to an nfact_decomp folder, an nfact_dr
        folder or an NFACT output folder

    Returns
    -------
    dict: dictionary
        paths for nfact_decomp and nfact_dr
        (None when not found)
    """
    nfact_dir = os.path.abspath(nfact_dir)
    error_and_exit(os.path.isdir(nfact_dir), f"{nfact_dir} is not a directory")
    folder_name = os.path.basename(os.path.normpath(nfact_dir))
    if folder_name == "nfact_dr":
        return {"nfact_decomp": None, "nfact_dr": nfact_dir}
    if folder_name == "nfact_decomp" or os.path.isdir(
        os.path.join(nfact_dir, "components")
    ):
        return {"nfact_decomp": nfact_dir, "nfact_dr": None}
    stages = {
        stage: os.path.join(nfact_dir, stage)
        if os.path.isdir(os.path.join(nfact_dir, stage))
        else None
        for stage in ("nfact_decomp", "nfact_dr")
    }
    error_and_exit(
        any(stages.values()),
        f"No nfact_decomp or nfact_dr folder found in {nfact_dir}",
    )
    return stages


def log_arguments(logs_dir: str, algo: str = None) -> dict:
    """
    Function to read the input arguments from the
    most recent log of a stage, preferring logs
    of the given algorithm.

    Parameters
    ----------
    logs_dir: str
        path to the stage's logs folder
    algo: str
        algorithm (NMF or ICA). Default is None

    Returns
    -------
    dict: dictionary
        input arguments of the run
    """
    from NFACT.inspector.inspect_functions import read_log_arguments

    logs = (
        [
            os.path.join(logs_dir, name)
            for name in os.listdir(logs_dir)
            if name.endswith(".log")
        ]
        if os.path.isdir(logs_dir)
        else []
    )
    if algo:
        algo_logs = [
            log for log in logs if f"_{algo.upper()}_" in os.path.basename(log)
        ]
        logs = algo_logs or logs
    for log in sorted(logs, key=os.path.getmtime, reverse=True):
        arguments = read_log_arguments(log)
        if arguments and arguments.get("seeds"):
            return arguments
    error_and_exit(
        False,
        f"No log with the seeds used was found in {logs_dir}. "
        "The seeds and rois are read from the logs NFACT writes.",
    )


def rois_from_arguments(arguments: dict) -> list:
    """
    Function to get the rois from logged arguments.

    Parameters
    ----------
    arguments: dict
        logged input arguments

    Returns
    -------
    list: list object
        list of rois, or False when there are none
    """
    roi = arguments.get("roi")
    if isinstance(roi, str):
        return [roi]
    return roi or False


def algorithm_folders(parent: str, algo: str = None) -> list:
    """
    Function to list the algorithm folders
    (NMF, ICA) in a directory.

    Parameters
    ----------
    parent: str
        directory holding algorithm folders
    algo: str
        only return this algorithm. Default is None

    Returns
    -------
    list: list object
        list of algorithm folder names
    """
    folders = sorted(
        name
        for name in os.listdir(parent)
        if name.upper() in ("NMF", "ICA") and os.path.isdir(os.path.join(parent, name))
    )
    if algo:
        folders = [name for name in folders if name.upper() == algo.upper()]
    return folders


def threshold_components(
    components: dict, zscore: float, coords_path: str, seeds: list
) -> dict:
    """
    Function to threshold components in matrix form
    with the thresholding NFACT has always used.

    Parameters
    ----------
    components: dict
        dict with white_components (components x voxels)
        and grey_components (seed elements x components)
    zscore: float
        z score threshold
    coords_path: str
        path to coords_for_fdt_matrix2
    seeds: list
        list of seeds

    Returns
    -------
    dict: dictionary
        thresholded components
    """
    from NFACT.base.matrix_handling import thresholding_components

    return thresholding_components(zscore, coords_path, seeds, components)


def save_thresholded(
    components: dict,
    group_averages: str,
    output_dir: str,
    name: str,
    dim: int,
    seeds: list,
    roi: list,
    cifti_save: bool,
) -> None:
    """
    Function to save thresholded components
    in the same format as the originals.

    Parameters
    ----------
    components: dict
        thresholded components
    group_averages: str
        path to group averages directory
    output_dir: str
        folder to save to
    name: str
        name in the file name (e.g. NMF_thr2 or sub01_thr2)
    dim: int
        number of components
    seeds: list
        list of seeds
    roi: list
        list of rois
    cifti_save: bool
        save grey matter as CIFTI

    Returns
    -------
    None
    """
    from NFACT.base.imagehandling import (
        save_grey_matter_components,
        save_white_matter,
    )

    os.makedirs(output_dir, exist_ok=True)
    save_white_matter(
        components["white_components"],
        os.path.join(group_averages, "lookup_tractspace_fdt_matrix2.nii.gz"),
        os.path.join(group_averages, "tract_space_coords_for_fdt_matrix2"),
        os.path.join(output_dir, f"W_{name}_dim{dim}"),
    )
    save_grey_matter_components(
        components["grey_components"],
        output_dir,
        seeds,
        "",
        dim,
        os.path.join(group_averages, "coords_for_fdt_matrix2"),
        roi,
        f"G_{name}",
        cifti_save,
    )


def threshold_map_files(
    white_file: str,
    grey_files: list,
    zscore: float,
    group_averages: str,
    seeds: list,
    roi: list,
    output_dir: str,
    name: str,
    dim: int,
) -> None:
    """
    Function to threshold one set of grey and white
    matter maps and save the thresholded copies.

    Parameters
    ----------
    white_file: str
        path to the W_ component volume
    grey_files: list
        list of G_ component files
    zscore: float
        z score threshold
    group_averages: str
        path to group averages directory
    seeds: list
        list of seeds
    roi: list
        list of rois
    output_dir: str
        folder to save to
    name: str
        name in the output file names
    dim: int
        number of components

    Returns
    -------
    None
    """
    from NFACT.dual_reg.nfact_dr_functions import (
        grey_components_from_files,
        white_component_from_file,
    )

    error_and_exit(grey_files, f"No grey matter maps found to match {white_file}")
    components = {
        "white_components": white_component_from_file(white_file, group_averages),
        "grey_components": grey_components_from_files(
            grey_files, seeds, group_averages, roi
        ),
    }
    components = threshold_components(
        components,
        zscore,
        os.path.join(group_averages, "coords_for_fdt_matrix2"),
        seeds,
    )
    save_thresholded(
        components,
        group_averages,
        output_dir,
        name,
        dim,
        seeds,
        roi,
        any(grey.endswith(".dscalar.nii") for grey in grey_files),
    )


def grey_files_for(folder: str, name: str, dim: int) -> list:
    """
    Function to find the grey matter files that
    pair with a white matter file.

    Parameters
    ----------
    folder: str
        folder holding the maps
    name: str
        name in the file name (algorithm or subject)
    dim: int
        number of components

    Returns
    -------
    list: list object
        list of grey matter file paths
    """
    pattern = re.compile(rf"^G_{re.escape(name)}_dim{dim}[._]")
    return sorted(
        os.path.join(folder, file_name)
        for file_name in os.listdir(folder)
        if pattern.match(file_name)
    )


def white_files_in(folder: str, dim: int = None) -> list:
    """
    Function to list the white matter maps in a folder.

    Parameters
    ----------
    folder: str
        folder holding the maps
    dim: int
        only return this dimension. Default is None

    Returns
    -------
    list: list object
        list of (name, dim, path) tuples
    """
    found = []
    for file_name in sorted(os.listdir(folder)):
        match = WHITE_FILE.match(file_name)
        if match and (dim is None or int(match["dim"]) == int(dim)):
            found.append(
                (match["name"], int(match["dim"]), os.path.join(folder, file_name))
            )
    return found


def threshold_decomp(
    decomp_dir: str, zscore: float, dim: int = None, algo: str = None
) -> list:
    """
    Function to save thresholded copies of the
    group components in an nfact_decomp folder.

    Parameters
    ----------
    decomp_dir: str
        path to nfact_decomp folder
    zscore: float
        z score threshold
    dim: int
        only threshold this dimension. Default is None (all)
    algo: str
        only threshold this algorithm. Default is None (all)

    Returns
    -------
    list: list object
        folders written to
    """
    col = colours()
    group_averages = os.path.join(decomp_dir, "group_averages")
    components_dir = os.path.join(decomp_dir, "components")
    error_and_exit(
        os.path.isdir(components_dir), f"No components folder in {decomp_dir}"
    )
    written = []
    for algo_name in algorithm_folders(components_dir, algo):
        maps_dir = os.path.join(components_dir, algo_name, "decomp")
        if not os.path.isdir(maps_dir):
            continue
        white_files = white_files_in(maps_dir, dim)
        if not white_files:
            continue
        arguments = log_arguments(os.path.join(decomp_dir, "logs"), algo_name)
        output_dir = os.path.join(components_dir, algo_name, THRESHOLD_FOLDER)
        for name, file_dim, white_file in white_files:
            nprint(
                f"{col['pink']}Thresholding:{col['reset']} {algo_name} dim{file_dim}"
            )
            threshold_map_files(
                white_file,
                grey_files_for(maps_dir, name, file_dim),
                zscore,
                group_averages,
                arguments["seeds"],
                rois_from_arguments(arguments),
                output_dir,
                f"{name}_{threshold_label(zscore)}",
                file_dim,
            )
        written.append(output_dir)
    error_and_exit(
        written,
        f"No components to threshold in {components_dir}"
        + (f" for dim {dim}" if dim else "")
        + (f" and algorithm {algo.upper()}" if algo else ""),
    )
    return written


def dr_group_averages(dr_dir: str, arguments: dict) -> str:
    """
    Function to find the group averages folder
    used by a dual regression run.

    Parameters
    ----------
    dr_dir: str
        path to nfact_dr folder
    arguments: dict
        logged dual regression arguments

    Returns
    -------
    str: string
        path to group averages folder
    """
    candidates = []
    if arguments.get("nfact_decomp_dir"):
        candidates.append(os.path.join(arguments["nfact_decomp_dir"], "group_averages"))
    candidates.append(
        os.path.join(os.path.dirname(dr_dir), "nfact_decomp", "group_averages")
    )
    group_averages = next(
        (
            path
            for path in candidates
            if os.path.isfile(os.path.join(path, "coords_for_fdt_matrix2"))
        ),
        None,
    )
    error_and_exit(
        group_averages,
        f"Cannot find the nfact_decomp group_averages folder for {dr_dir}",
    )
    return group_averages


def threshold_dr(dr_dir: str, zscore: float, dim: int = None, algo: str = None) -> list:
    """
    Function to save thresholded copies of the
    subject components in an nfact_dr folder.

    Parameters
    ----------
    dr_dir: str
        path to nfact_dr folder
    zscore: float
        z score threshold
    dim: int
        only threshold this dimension. Default is None (all)
    algo: str
        only threshold this algorithm. Default is None (all)

    Returns
    -------
    list: list object
        folders written to
    """
    col = colours()
    written = []
    for algo_name in algorithm_folders(dr_dir, algo):
        maps_dir = os.path.join(dr_dir, algo_name)
        white_files = white_files_in(maps_dir, dim)
        if not white_files:
            continue
        arguments = log_arguments(os.path.join(dr_dir, "logs"), algo_name)
        group_averages = dr_group_averages(dr_dir, arguments)
        output_dir = os.path.join(maps_dir, THRESHOLD_FOLDER)
        for name, file_dim, white_file in white_files:
            nprint(
                f"{col['pink']}Thresholding:{col['reset']} {algo_name} {name} dim{file_dim}"
            )
            threshold_map_files(
                white_file,
                grey_files_for(maps_dir, name, file_dim),
                zscore,
                group_averages,
                arguments["seeds"],
                rois_from_arguments(arguments),
                output_dir,
                f"{name}_{threshold_label(zscore)}",
                file_dim,
            )
        written.append(output_dir)
    error_and_exit(
        written,
        f"No subject components to threshold in {dr_dir}"
        + (f" for dim {dim}" if dim else "")
        + (f" and algorithm {algo.upper()}" if algo else ""),
    )
    return written


def threshold_nfact_maps(
    nfact_dir: str, zscore: float, dim: int = None, algo: str = None
) -> list:
    """
    Function to save thresholded copies of the
    component maps in nfact_decomp and/or nfact_dr.

    Parameters
    ----------
    nfact_dir: str
        path to an nfact_decomp folder, an nfact_dr
        folder or an NFACT output folder holding both
    zscore: float
        z score threshold (> 0)
    dim: int
        only threshold this dimension. Default is None (all)
    algo: str
        only threshold this algorithm. Default is None (all)

    Returns
    -------
    list: list object
        folders written to
    """
    col = colours()
    error_and_exit(zscore > 0, f"--zscore must be above 0, got {zscore}")
    stages = find_stage_folders(nfact_dir)
    nprint(f"{col['pink']}Z score threshold:{col['reset']} {zscore:g}")
    written = []
    if stages["nfact_decomp"]:
        nprint(f"{col['plum']}nfact_decomp:{col['reset']} {stages['nfact_decomp']}")
        written += threshold_decomp(stages["nfact_decomp"], zscore, dim, algo)
    if stages["nfact_dr"]:
        nprint(f"{col['plum']}nfact_dr:{col['reset']} {stages['nfact_dr']}")
        written += threshold_dr(stages["nfact_dr"], zscore, dim, algo)
    for folder in written:
        nprint(f"{col['pink']}Saved to:{col['reset']} {folder}")
    return written
