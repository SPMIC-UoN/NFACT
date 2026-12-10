"""
Noise normalisation of group components, following FSL MELODIC.

The group average connectivity matrix X (seeds by tract space) is
reconstructed from the components (X ~ G W). The standard deviation of
the residual, corrected for the degrees of freedom used by the
decomposition, is calculated for every seed element (row) and every
tract space voxel (column). Grey matter maps are divided by the row
noise and white matter maps by the column noise, as MELODIC divides
IC maps by the voxel-wise residual noise before mixture modelling.

NMF can move scale between G and W, so the maps are turned into
regression statistics: the standard error of G[i, k] from regressing
row i of X on W is sigma_i * sqrt([(W W^T)^-1]_kk), and of W[k, j]
from regressing column j on G is sigma_j * sqrt([(G^T G)^-1]_kk).
"""

from NFACT.base.imagehandling import imaging_type, rename_seed
from NFACT.base.utils import colours, error_and_exit, nprint
import numpy as np
import os


def decomp_log_arguments(nfact_decomp_dir: str, algo: str, dim: int) -> dict:
    """
    Function to read the input arguments of the
    most recent nfact_decomp log for an algorithm
    and dimension.

    Parameters
    ----------
    nfact_decomp_dir: str
        path to nfact_decomp folder
    algo: str
        algorithm (NMF or ICA)
    dim: int
        dimension

    Returns
    -------
    dict: dictionary
        input arguments, or an empty dict
        if no matching log is found
    """
    from NFACT.inspector.inspect_functions import read_log_arguments

    log_dir = os.path.join(nfact_decomp_dir, "logs")
    if not os.path.isdir(log_dir):
        return {}
    logs = sorted(
        (
            os.path.join(log_dir, name)
            for name in os.listdir(log_dir)
            if name.endswith(".log")
        ),
        key=os.path.getmtime,
        reverse=True,
    )
    for log in logs:
        arguments = read_log_arguments(log) or {}
        if str(arguments.get("algo", "")).lower() == str(algo).lower() and str(
            arguments.get("dim")
        ) == str(dim):
            return arguments
    return {}


def matrix_path(nfact_decomp_dir: str, log_arguments: dict) -> str:
    """
    Function to find the group average matrix

    Parameters
    ----------
    nfact_decomp_dir: str
        path to nfact_decomp folder
    log_arguments: dict
        arguments from the decomp log

    Returns
    -------
    str: string
        path to average_matrix2.npy or
        None if it does not exist
    """
    candidates = [
        os.path.join(nfact_decomp_dir, "group_averages", "average_matrix2.npy")
    ]
    if log_arguments.get("matrix"):
        candidates.append(os.path.join(log_arguments["matrix"], "average_matrix2.npy"))
    return next((path for path in candidates if os.path.exists(path)), None)


def seed_rows(coords: np.ndarray) -> dict:
    """
    Function to get the matrix rows of every seed

    Parameters
    ----------
    coords: np.ndarray
        coords_for_fdt_matrix2 (x, y, z, seed, index)

    Returns
    -------
    dict: dictionary
        seed number to array of row indices
    """
    return {
        int(seed): np.flatnonzero(coords[:, 3] == seed)
        for seed in np.unique(coords[:, 3])
    }


def surface_seed_mask(
    roi: str, n_rows: int, n_vertices: int, part_data: np.ndarray, name: str
) -> np.ndarray:
    """
    Function to get which surface vertices are seeds
    (i.e not medial wall). Uses the roi if it exists,
    otherwise the vertices that are non-zero in any
    component, provided that gives the right number of
    seed vertices.

    Parameters
    ----------
    roi: str
        path to roi (medial wall) gifti. Can be None
    n_rows: int
        number of matrix rows of the seed
    n_vertices: int
        number of surface vertices
    part_data: np.ndarray
        vertices by components
    name: str
        name of the surface for messages

    Returns
    -------
    np.ndarray: array
        boolean seed mask of the vertices
    """
    import nibabel as nib

    if roi and os.path.exists(roi):
        mask = np.asarray(nib.load(roi).darrays[0].data) != 0
        error_and_exit(
            mask.size == n_vertices and mask.sum() == n_rows,
            f"ROI {roi} has {mask.sum()} seed vertices of {mask.size} but the "
            f"{name} seed has {n_rows} rows in the matrix and {n_vertices} vertices",
        )
        return mask
    mask = np.any(part_data != 0, axis=1)
    error_and_exit(
        mask.sum() == n_rows,
        f"Unable to tell which {name} vertices are seeds: the components are non-zero "
        f"at {mask.sum()} vertices but the matrix has {n_rows} rows for this seed. "
        "Give the medial wall ROIs with -r/--roi",
    )
    return mask


def surface_rois(seeds: list, rois: list) -> dict:
    """
    Function to pair the rois (medial wall masks)
    with the hemisphere of the surface seeds. The
    rois are in the same order as the surface seeds,
    as nfact_pp and nfact_decomp use them.

    Parameters
    ----------
    seeds: list
        seed paths in decomposition order
    rois: list
        roi paths

    Returns
    -------
    dict: dictionary
        L and/or R to roi path
    """
    from NFACT.stats.interp import hemisphere

    surface_seeds = [seed for seed in seeds if imaging_type(seed) == "gifti"]
    return {
        hemisphere(seed): roi for seed, roi in zip(surface_seeds, rois, strict=False)
    }


def surface_seed_index(seeds: list, hemi: str) -> int:
    """
    Function to find the seed number of
    a hemisphere's surface seed

    Parameters
    ----------
    seeds: list
        seed paths in decomposition order
    hemi: str
        L or R

    Returns
    -------
    int: integer
        seed number
    """
    from NFACT.stats.interp import hemisphere

    surface_seeds = [
        idx for idx, seed in enumerate(seeds) if imaging_type(seed) == "gifti"
    ]
    matches = [idx for idx in surface_seeds if hemisphere(seeds[idx]) == hemi]
    error_and_exit(
        len(matches) == 1,
        f"Unable to match the {hemi} hemisphere components to one surface seed",
    )
    return matches[0]


def volume_seed_indices(seeds: list, part: dict) -> list:
    """
    Function to find the seed numbers of
    a volume part of the components

    Parameters
    ----------
    seeds: list
        seed paths in decomposition order
    part: dict
        part from component_space

    Returns
    -------
    list: list object
        seed numbers
    """
    from NFACT.stats.statsmap import grey_part_name

    volume_seeds = [
        idx for idx, seed in enumerate(seeds) if imaging_type(seed) != "gifti"
    ]
    if imaging_type(part["source"]) == "cifti" or len(volume_seeds) == 1:
        return volume_seeds
    names = rename_seed(seeds)
    part_name = grey_part_name(part["source"])
    matches = [idx for idx in volume_seeds if names[idx] == part_name]
    error_and_exit(
        matches,
        f"Unable to match {part['source']} to a volume seed of the decomposition",
    )
    return matches


def part_rows(
    part: dict, seeds: list, rois: dict, rows_by_seed: dict, coords: np.ndarray
) -> np.ndarray:
    """
    Function to get the matrix row of every
    element of a part of the grey matter components

    Parameters
    ----------
    part: dict
        part from component_space (hemi, data, image, source)
    seeds: list
        seed paths in decomposition order
    rois: dict
        L and R roi paths (can be None)
    rows_by_seed: dict
        seed number to matrix rows
    coords: np.ndarray
        coords_for_fdt_matrix2

    Returns
    -------
    np.ndarray: array
        matrix row of each element, -1 if
        the element is not a seed
    """
    n_elements = part["data"].shape[0]
    index = np.full(n_elements, -1, dtype=np.int64)
    if part["hemi"] in ("L", "R"):
        seed = surface_seed_index(seeds, part["hemi"])
        rows = rows_by_seed[seed]
        mask = surface_seed_mask(
            rois.get(part["hemi"]),
            rows.size,
            n_elements,
            part["data"],
            f"{part['hemi']} hemisphere",
        )
        index[np.flatnonzero(mask)] = rows
        return index
    shape = part["image"].shape[:3]
    for seed in volume_seed_indices(seeds, part):
        rows = rows_by_seed[seed]
        voxels = coords[rows, :3].astype(int)
        error_and_exit(
            np.all((voxels >= 0) & (voxels < np.array(shape))),
            f"Seed {seeds[seed]} co-ordinates are outside the component volume",
        )
        index[np.ravel_multi_index(tuple(voxels.T), shape)] = rows
    return index


def white_columns(lookup_path: str) -> np.ndarray:
    """
    Function to get the matrix column of
    every voxel of the tract space

    Parameters
    ----------
    lookup_path: str
        path to lookup_tractspace_fdt_matrix2

    Returns
    -------
    np.ndarray: array
        column of each voxel (flattened grid),
        -1 outside the tract space
    """
    import nibabel as nib

    lookup = np.rint(nib.load(lookup_path).get_fdata()).astype(np.int64)
    return lookup.reshape(-1) - 1


def residual_noise(matrix: np.ndarray, grey: np.ndarray, white: np.ndarray) -> tuple:
    """
    Function to calculate the residual noise of
    X - G W for every row (seed element) and
    column (tract space voxel). Residual standard
    deviations are corrected for the degrees of
    freedom of the decomposition as in MELODIC:
    sqrt(sum((r - mean(r))^2) / (d - components)).

    Parameters
    ----------
    matrix: np.ndarray
        seeds by tract space matrix (can be memory mapped)
    grey: np.ndarray
        seeds by components
    white: np.ndarray
        components by tract space

    Returns
    -------
    tuple: tuple
        row noise (seeds,) and column noise (tract space,)
    """
    n_rows, n_cols = matrix.shape
    n_comps = grey.shape[1]
    chunk = max(1, int(2e7 // n_cols))
    row_noise = np.zeros(n_rows)
    col_sum = np.zeros(n_cols)
    col_square = np.zeros(n_cols)
    white = white.astype(np.float64)
    for start in range(0, n_rows, chunk):
        stop = min(start + chunk, n_rows)
        residual = np.asarray(matrix[start:stop], dtype=np.float64) - (
            grey[start:stop].astype(np.float64) @ white
        )
        row_noise[start:stop] = np.sqrt(
            ((residual - residual.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
            / max(n_cols - n_comps, 1)
        )
        col_sum += residual.sum(axis=0)
        col_square += (residual**2).sum(axis=0)
    col_variance = (col_square - col_sum**2 / n_rows) / max(n_rows - n_comps, 1)
    col_noise = np.sqrt(np.maximum(col_variance, 0))
    return floor_noise(row_noise), floor_noise(col_noise)


def regression_scale(design: np.ndarray) -> np.ndarray:
    """
    Function to get the standard error scale of each
    component in a regression on a design matrix:
    sqrt(diag((design^T design)^-1)).

    Parameters
    ----------
    design: np.ndarray
        observations by components

    Returns
    -------
    np.ndarray: array
        scale of each component
    """
    design = design.astype(np.float64)
    scale = np.sqrt(np.clip(np.diag(np.linalg.pinv(design.T @ design)), 0, None))
    return np.where(scale > 0, scale, 1.0)


def floor_noise(noise: np.ndarray) -> np.ndarray:
    """
    Function to replace zero or non-finite noise
    (i.e elements the decomposition fits exactly)
    with the median noise, so they are not inflated.

    Parameters
    ----------
    noise: np.ndarray
        noise standard deviations

    Returns
    -------
    np.ndarray: array
        floored noise
    """
    valid = np.isfinite(noise) & (noise > 0)
    if not valid.any():
        return np.ones_like(noise)
    floored = noise.copy()
    floored[~valid] = np.median(noise[valid])
    return floored


def noise_normalise(
    parts: list, white_img: object, args: dict, log_arguments: dict
) -> dict:
    """
    Function to noise normalise the grey and white
    matter components with the residual of the
    group average matrix.

    Parameters
    ----------
    parts: list
        grey matter parts from component_space
    white_img: nib.Nifti1Image
        white matter components
    args: dict
        cmdline arguments (nfact_decomp_dir, seeds, roi)
    log_arguments: dict
        arguments of the decomposition log

    Returns
    -------
    dict: dictionary
        grey: list of (elements,) noise arrays per part
        (NaN outside the seed), white: (voxels,) noise
        (NaN outside the tract space), grey_scale and
        white_scale: (components,) regression standard
        error scales. None if the matrix is not available
    """
    col = colours()
    group_averages = os.path.join(args["nfact_decomp_dir"], "group_averages")
    path = matrix_path(args["nfact_decomp_dir"], log_arguments)
    seeds = args.get("seeds") or log_arguments.get("seeds")
    if path is None or white_img is None or not seeds:
        missing = (
            "group average matrix (average_matrix2.npy)"
            if path is None
            else "white matter components"
            if white_img is None
            else "seeds (give -s/--seeds)"
        )
        nprint(
            f"{col['red']}No {missing}. Mixture modelling the components "
            f"without noise normalisation{col['reset']}"
        )
        return None
    if log_arguments.get("threshold"):
        nprint(
            f"{col['red']}The components were thresholded (-t "
            f"{log_arguments['threshold']}) in nfact_decomp. The residual noise "
            f"will be overestimated. Rerun nfact_decomp with -t 0{col['reset']}"
        )
    nprint(f"{col['pink']}Noise normalising:{col['reset']} {path}")
    rois = surface_rois(seeds, args.get("roi") or log_arguments.get("roi") or [])
    coords = np.loadtxt(
        os.path.join(group_averages, "coords_for_fdt_matrix2"), dtype=np.int64
    )
    coords = coords.reshape(-1, coords.shape[-1]) if coords.ndim == 1 else coords
    rows_by_seed = seed_rows(coords)
    matrix = np.load(path, mmap_mode="r")
    error_and_exit(
        matrix.shape[0] == coords.shape[0],
        f"{path} has {matrix.shape[0]} rows but coords_for_fdt_matrix2 has {coords.shape[0]}",
    )
    columns = white_columns(
        os.path.join(group_averages, "lookup_tractspace_fdt_matrix2.nii.gz")
    )
    error_and_exit(
        columns.max() + 1 == matrix.shape[1],
        f"{path} has {matrix.shape[1]} columns but the tract space has {columns.max() + 1}",
    )
    n_comps = parts[0]["data"].shape[1]
    grey = np.zeros((matrix.shape[0], n_comps))
    covered = np.zeros(matrix.shape[0], dtype=bool)
    indices = []
    for part in parts:
        index = part_rows(part, seeds, rois, rows_by_seed, coords)
        in_seed = index >= 0
        grey[index[in_seed]] = part["data"][in_seed]
        covered[index[in_seed]] = True
        indices.append(index)
    error_and_exit(
        covered.all(),
        f"{(~covered).sum()} matrix rows are not in the grey matter components",
    )
    white_data = np.asarray(white_img.get_fdata()).reshape(-1, n_comps)
    in_tract = columns >= 0
    white = np.zeros((n_comps, matrix.shape[1]))
    white[:, columns[in_tract]] = white_data[in_tract].T
    row_noise, col_noise = residual_noise(matrix, grey, white)
    grey_noise = []
    for index in indices:
        noise = np.full(index.size, np.nan)
        noise[index >= 0] = row_noise[index[index >= 0]]
        grey_noise.append(noise)
    white_noise = np.full(columns.size, np.nan)
    white_noise[in_tract] = col_noise[columns[in_tract]]
    return {
        "grey": grey_noise,
        "white": white_noise,
        "grey_scale": regression_scale(white.T),
        "white_scale": regression_scale(grey),
    }
