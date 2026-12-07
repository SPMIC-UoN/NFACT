"""
Create statsmaps of merged components for PALM / randomise.

White matter is always a NIfTI volume. Grey matter can be a CIFTI dscalar,
GIFTI surfaces, NIfTI volumes, or a mix of GIFTI and NIfTI (one file per
seed). Each grey matter file is handled as a "part" and written back out in
the same format it came in.
"""

from NFACT.base.imagehandling import imaging_type, save_volume
from NFACT.base.utils import colours, error_and_exit
from glob import glob
import numpy as np
import re
import os


def subject_variability_map(group_comp: np.ndarray, sub_data: np.ndarray) -> np.ndarray:
    """
    Function to get calculate subject
    variability maps

    Parameters
    ----------
    group_comp: np.ndarray
        group components
    sub_data: np.ndarray
        subject components

    Returns
    -------
    np.ndarray: array
        array of subject variance
        from group
    """
    return (sub_data - np.mean(group_comp)) / np.std(group_comp)


def threshold_component(component: np.ndarray, mask: np.ndarray, zscore: float):
    """
    Function to threshold a single component
    in place. Values below mean + zscore * std
    (calculated within the mask) are set to zero.

    Parameters
    ----------
    component: np.ndarray
        component of any shape
    mask: np.ndarray
        boolean mask of same shape as component
        of elements to calculate the threshold from
    zscore: float
        z score to threshold at

    Returns
    -------
    component: np.ndarray
        thresholded component
    """
    values = component[mask]
    if values.size == 0:
        return component
    threshold = values.mean() + zscore * values.std()
    component[component < threshold] = 0.0
    return component


def merge_components(data_to_merge: np.ndarray, comp: list, threshold: float):
    """
    Function to threshold and then sum
    components. Components are the last axis of
    data_to_merge, so this works for both
    volumes (x, y, z, comp) and surfaces/grayordinates
    (vertex, comp).

    The threshold for each component is calculated over the
    elements that are non-zero in any component (i.e. within the
    seed/tract mask rather than the whole image background).
    A threshold of 0 means no thresholding.

    Parameters
    ----------
    data_to_merge: np.ndarray
        components to merge
    comp: list
        component indices to merge
    threshold: float
        z score threshold to apply to each component
        before merging.

    Returns
    -------
    np.ndarray: array
        merged components with the
        component axis removed
    """
    n_comps = data_to_merge.shape[-1]
    error_and_exit(
        all(0 <= component < n_comps for component in comp),
        f"Components {comp} out of range. Image has {n_comps} components (0 to {n_comps - 1})",
    )
    selected = np.array(data_to_merge[..., comp], dtype=np.float64)
    if threshold:
        mask = np.any(data_to_merge != 0, axis=-1)
        for idx in range(selected.shape[-1]):
            threshold_component(selected[..., idx], mask, threshold)
    return np.sum(selected, axis=-1)


def create_vol_map(vol_path: str, comp: list, threshold: float) -> np.ndarray:
    """
    Function to create a volume
    stat map

    Parameters
    ----------
    vol_path: str
        path to volume image
    comp: list
        components to merge on
    threshold: float
        threshold to apply to components before merging

    Returns
    -------
    np.ndarray: array
        array of merged components
    """
    import nibabel as nib

    return merge_components(nib.load(vol_path).get_fdata(), comp, threshold)


def merge_volumes(subjects: list, comp: list, threshold: float) -> np.ndarray:
    """
    Function to merge subjects volumes
    given component number(s)

    Parameters
    ----------
    subjects: list
        list of volume paths
    comp: list
        list of components
    threshold: float
        threshold to apply to components before merging

    Returns
    -------
    np.ndarray: array
        4D array of merged volumes,
        subjects in the 4th dimension
    """
    return np.stack(
        [create_vol_map(subj, comp, threshold) for subj in subjects], axis=3
    )


def dim_files(directory: str, prefix: str, dim: int) -> list:
    """
    Function to glob {prefix}_dim{dim} files
    without matching other dims
    (i.e dim5 must not match dim50)

    Parameters
    ----------
    directory: str
        directory to search
    prefix: str
        file prefix, i.e G_sub-01
    dim: int
        number of dimensions

    Returns
    -------
    list: list object
        sorted list of files
    """
    stem = os.path.join(directory, f"{prefix}_dim{dim}")
    return sorted(glob(f"{stem}.*") + glob(f"{stem}_*"))


def subject_files(subject_path: str, img_type: str, dim: int) -> list:
    """
    Function to get the files of one
    subject's dual regression output
    of a given image type

    Parameters
    ----------
    subject_path: str
        path to subject output, i.e
        nfact_dr/NMF/sub-01
    img_type: str
        W or G
    dim: int
        number of dimensions

    Returns
    -------
    list: list object
        sorted list of files. Normalised
        output (*_norm_dim*) is not included.
    """
    return dim_files(
        os.path.dirname(subject_path),
        f"{img_type}_{os.path.basename(subject_path)}",
        dim,
    )


def get_subjects(subject_paths: list, img_type: str, dim: int) -> list:
    """
    Function to get every subjects files
    of a given imaging type

    Parameters
    ----------
    subject_paths: list
        list of subject output paths
    img_type: str
        W or G
    dim: int
        number of dimensions

    Returns
    -------
    list: list object
        list (one per subject) of
        lists of files
    """
    files = [subject_files(sub, img_type, dim) for sub in subject_paths]
    missing = [sub for sub, sub_files in zip(subject_paths, files) if not sub_files]
    error_and_exit(
        not missing,
        f"Unable to find {img_type} dim{dim} files for: {', '.join(missing)}",
    )
    return files


def grey_part_name(path: str) -> str:
    """
    Function to name a grey matter file
    so the same seed can be matched between
    group and subjects. G_sub-01_dim50_left_seed.func.gii
    and G_NMF_dim50_left_seed.func.gii are both left_seed.

    Parameters
    ----------
    path: str
        path to grey matter file

    Returns
    -------
    str: string
        name of the seed, or cifti for
        a dscalar
    """
    if imaging_type(path) == "cifti":
        return "cifti"
    name = re.sub(r"(\.func|\.shape)?\.gii$|\.nii(\.gz)?$", "", os.path.basename(path))
    return re.sub(r"^.*?_dim\d+_?", "", name) or "grey"


def load_grey_part(path: str) -> np.ndarray:
    """
    Function to load a grey matter
    file with components as the last axis

    Parameters
    ----------
    path: str
        path to grey matter file

    Returns
    -------
    np.ndarray: array
        (grayordinates, comp) for cifti,
        (vertices, comp) for gifti,
        (x, y, z, comp) for nifti
    """
    import nibabel as nib

    img_type = imaging_type(path)
    if img_type == "cifti":
        return nib.load(path).get_fdata(dtype=np.float32).T
    if img_type == "gifti":
        return np.column_stack([darray.data for darray in nib.load(path).darrays])
    return nib.load(path).get_fdata()


def create_gm_maps(subjects: list, comp: list, threshold: float) -> dict:
    """
    Function to create grey matter maps

    Parameters
    ----------
    subjects: list
        list (one per subject) of lists
        of grey matter files
    comp: list
        components to merge on
    threshold: float
        threshold to apply to components before merging

    Returns
    -------
    dict: dictionary object
        dict of part name to dict of
        data (subjects as the last axis)
        and the reference file the part
        came from
    """
    part_names = [grey_part_name(path) for path in subjects[0]]
    gm_maps = {}
    for idx, name in enumerate(part_names):
        per_subject = []
        for sub_files in subjects:
            sub_parts = {grey_part_name(path): path for path in sub_files}
            error_and_exit(
                name in sub_parts,
                f"Grey matter {name} file missing from {', '.join(sub_files)}",
            )
            per_subject.append(
                merge_components(load_grey_part(sub_parts[name]), comp, threshold)
            )
        data = np.stack(per_subject, axis=-1)
        gm_maps[name] = {"data": data, "reference": subjects[0][idx]}
    return gm_maps


def sub_variance(group_map: np.ndarray, subject_map: np.ndarray) -> np.ndarray:
    """
    Function to calculate subject variance

    Parameters
    ----------
    group_map: np.ndarray
        group data
    subject_map: np.ndarray
        subject data

    Returns
    -------
    np.ndarray: array
        min-max normalised variance
    """
    val = (subject_map - group_map) * 2
    return normalization(val)


def normalization(data: np.ndarray) -> np.ndarray:
    """
    Function to normalise an array
    (min max normalization)

    Parameters
    ----------
    data: np.ndarray
        data to normalise

    Returns
    -------
    normalized: np.ndarray
        np.ndarray that is min-max normalised
    """
    normalized = np.zeros_like(data, dtype=np.float64)
    mask = data != 0
    if not mask.any():
        return normalized
    nonzero_vals = data[mask]
    vmin = nonzero_vals.min()
    vmax = nonzero_vals.max()
    range_val = vmax - vmin
    if range_val == 0:
        normalized[mask] = 1
    else:
        normalized[mask] = (nonzero_vals - vmin) / range_val

    return normalized


def get_variance_maps(group_data: np.ndarray, subject_data: np.ndarray) -> np.ndarray:
    """
    Function to get and stack variance maps

    Parameters
    ----------
    group_data: np.ndarray
        group level data
    subject_data: np.ndarray
        subject level data, subjects
        as the last axis

    Returns
    -------
    np.ndarray: array
        array of stacked variance maps,
        subjects as the last axis
    """
    return np.stack(
        [
            sub_variance(group_data, subject_data[..., sub])
            for sub in range(subject_data.shape[-1])
        ],
        axis=-1,
    )


def save_cifti_map(reference: str, data: np.ndarray, file_name: str) -> None:
    """
    Function to save a dscalar using the
    brain model of a reference cifti

    Parameters
    ----------
    reference: str
        path to cifti to take the brain model from
    data: np.ndarray
        (grayordinates, maps) data
    file_name: str
        path to save to

    Returns
    -------
    None
    """
    import nibabel as nib

    brain_model = nib.load(reference).header.get_axis(1)
    scalar = nib.cifti2.cifti2_axes.ScalarAxis(
        [f"map_{idx}" for idx in range(data.shape[-1])]
    )
    header = nib.cifti2.Cifti2Header.from_axes((scalar, brain_model))
    nib.save(
        nib.cifti2.Cifti2Image(data.T.astype(np.float32), header),
        f"{file_name}.dscalar.nii",
    )


def save_gifti_map(reference: str, data: np.ndarray, file_name: str) -> None:
    """
    Function to save a surface map
    as a func.gii, one darray per map

    Parameters
    ----------
    reference: str
        path to gifti to take the metadata from
    data: np.ndarray
        (vertices, maps) data
    file_name: str
        path to save to

    Returns
    -------
    None
    """
    import nibabel as nib

    meta = nib.load(reference).darrays[0].meta
    darrays = [
        nib.gifti.GiftiDataArray(
            data=np.asarray(col, dtype=np.float32),
            datatype="NIFTI_TYPE_FLOAT32",
            intent=2001,
            meta=meta,
        )
        for col in data.T
    ]
    nib.GiftiImage(darrays=darrays, meta=meta).to_filename(f"{file_name}.func.gii")


def save_nifti_map(reference: str, data: np.ndarray, file_name: str) -> None:
    """
    Function to save a volume map

    Parameters
    ----------
    reference: str
        path to nifti to take header/affine from
    data: np.ndarray
        (x, y, z, maps) data
    file_name: str
        path to save to

    Returns
    -------
    None
    """
    import nibabel as nib

    save_volume(nib.load(reference), data, f"{file_name}.nii.gz")


def save_gm_maps(gm_maps: dict, outdir: str, prefix: str) -> None:
    """
    Function to save grey matter maps
    in the same format they came in as

    Parameters
    ----------
    gm_maps: dict
        dict from create_gm_maps
    outdir: str
        output directory
    prefix: str
        file name prefix

    Returns
    -------
    None
    """
    savers = {
        "cifti": save_cifti_map,
        "gifti": save_gifti_map,
        "nifti": save_nifti_map,
    }
    for name, part in gm_maps.items():
        file_name = prefix if name == "cifti" else f"{prefix}_{name}"
        savers[imaging_type(part["reference"])](
            part["reference"], part["data"], os.path.join(outdir, file_name)
        )


def get_group_maps(group_w: str, group_g: list, comp: list, threshold: float) -> dict:
    """
    Function to get group maps

    Parameters
    ----------
    group_w: str
        path to group white matter
        volume
    group_g: list
        paths to group grey matter files
    comp: list
        components to merge on
    threshold: float
        threshold to apply to components before merging

    Returns
    -------
    dict: dictionary object
        dict of wm merged volume and
        gm merged parts
    """
    return {
        "wm": create_vol_map(group_w, comp, threshold),
        "gm": {
            name: part["data"][..., 0]
            for name, part in create_gm_maps([sorted(group_g)], comp, threshold).items()
        },
    }


def statsmap_main(args: dict) -> None:
    """
    Main statsmap function.
    Creates statsmap

    Parameters
    ----------
    args: dict
        cmdline dictionary
        arguments

    Returns
    -------
    None
    """
    col = colours()
    error_and_exit(args.get("components"), "Please provide components to merge (-c)")
    error_and_exit(args.get("dim") is not None, "Please provide dim (-d)")
    error_and_exit(
        os.path.exists(args["group_white"]) and args["group_grey"],
        f"Unable to find group level dim{args['dim']} components",
    )
    print(f"{col['darker_pink']}Merging components:{col['reset']}", *args["components"])
    group_mode = args.get("group-only", False)
    if args["map_name"] == "":
        args["map_name"] = "stat_map"

    if group_mode:
        subjects_w = [args["group_white"]]
        subjects_g = [sorted(args["group_grey"])]
    else:
        subjects_w = [
            files[0] for files in get_subjects(args["dr_output"], "W", args["dim"])
        ]
        subjects_g = get_subjects(args["dr_output"], "G", args["dim"])

    print(f"\n{col['plum']}Working on White matter{col['reset']}")
    print("-" * 100)
    subject_W_maps = merge_volumes(subjects_w, args["components"], args["threshold"])
    save_nifti_map(
        subjects_w[0],
        subject_W_maps,
        os.path.join(args["stats_dir"], f"W_{args['map_name']}"),
    )

    print(f"\n{col['plum']}Working on Grey matter files{col['reset']}")
    print("-" * 100)
    gm_data = create_gm_maps(subjects_g, args["components"], args["threshold"])
    save_gm_maps(gm_data, args["stats_dir"], f"G_{args['map_name']}")

    if group_mode or args["skip"]:
        return

    print(f"\n{col['plum']}Calculating variance maps{col['reset']}")
    group_maps = get_group_maps(
        args["group_white"],
        args["group_grey"],
        args["components"],
        args["threshold"],
    )
    save_nifti_map(
        subjects_w[0],
        get_variance_maps(group_maps["wm"], subject_W_maps),
        os.path.join(args["stats_dir"], f"variance_W_{args['map_name']}"),
    )
    gm_variance = {}
    for name, part in gm_data.items():
        error_and_exit(
            name in group_maps["gm"],
            f"Group grey matter has no {name} file to compare subjects to",
        )
        gm_variance[name] = {
            "data": get_variance_maps(group_maps["gm"][name], part["data"]),
            "reference": part["reference"],
        }
    save_gm_maps(gm_variance, args["stats_dir"], f"variance_G_{args['map_name']}")
