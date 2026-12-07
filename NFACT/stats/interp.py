"""
Interpret group components against an atlas.

Each group grey matter component is thresholded, binarised and compared
to every network/region of an atlas with the Dice coefficient. The atlas
is resampled into component space first: surfaces by nearest vertex
(when the resolutions differ), volumes by nearest neighbour onto the
component voxel grid. The result is saved as a csv of component by
network Dice scores with the best matching network for each component.
"""

from NFACT.base.imagehandling import get_cifti_data, imaging_type, rename_seed
from NFACT.base.matrix_handling import threshold_columns
from NFACT.base.utils import colours, error_and_exit, nprint
from NFACT.stats.statsmap import load_grey_part
import numpy as np
import os
import re


def calculate_dice(mask_1: np.ndarray, mask_2: np.ndarray) -> float:
    """
    Function to calculate the dice
    score of two binary arrays

    Parameters
    ----------
    mask_1: np.ndarray
        first mask
    mask_2: np.ndarray
        second mask

    Returns
    -------
    float: float
        dice score. 0 if both
        masks are empty
    """
    mask_1 = mask_1.astype(bool)
    mask_2 = mask_2.astype(bool)
    size_sum = mask_1.sum() + mask_2.sum()
    if size_sum == 0:
        return 0.0
    return float(2 * np.sum(mask_1 & mask_2) / size_sum)


def hemisphere(path: str) -> str:
    """
    Function to get the hemisphere of a
    surface file. Uses the gifti
    AnatomicalStructurePrimary metadata if set,
    otherwise the file name: left/right,
    FreeSurfer lh/rh or NFACT seed naming
    (i.e L.white.gii, left_seed)

    Parameters
    ----------
    path: str
        path to surface file

    Returns
    -------
    str: string
        L or R
    """
    import nibabel as nib

    structure = ""
    try:
        img = nib.load(path)
        metas = [img.meta] + [darray.meta for darray in img.darrays]
        structure = next(
            (
                meta["AnatomicalStructurePrimary"]
                for meta in metas
                if "AnatomicalStructurePrimary" in meta
            ),
            "",
        ).lower()
    except Exception:
        pass
    for side, hemi in (("left", "L"), ("right", "R")):
        if side in structure:
            return hemi
    name = os.path.basename(path).lower()
    for side, short, hemi in (("left", "lh", "L"), ("right", "rh", "R")):
        if side in name or re.search(rf"(^|[._-]){short}([._-]|$)", name):
            return hemi
    seed_name = rename_seed([path])[0]
    error_and_exit(
        seed_name in ("left_seed", "right_seed"),
        f"Unable to tell the hemisphere of {path}. Include L/R, lh/rh or left/right in the name",
    )
    return "L" if seed_name == "left_seed" else "R"


def read_label_names(path: str) -> dict:
    """
    Function to read label names from
    a label file (dlabel.nii or label.gii)

    Parameters
    ----------
    path: str
        path to atlas file

    Returns
    -------
    dict: dictionary
        dict of label value to name.
        Empty if the file has no label table
    """
    import nibabel as nib

    img_type = imaging_type(path)
    img = nib.load(path)
    if img_type == "cifti":
        axis = img.header.get_axis(0)
        if isinstance(axis, nib.cifti2.LabelAxis):
            return {int(key): name for key, (name, _) in axis.label[0].items()}
        return {}
    if img_type == "gifti" and img.labeltable is not None:
        return {
            int(key): name for key, name in img.labeltable.get_labels_as_dict().items()
        }
    return {}


def read_labels_csv(path: str) -> dict:
    """
    Function to read label names from
    a csv. The first column is the label
    value and the second the name
    (i.e Network Order,Network Name)

    Parameters
    ----------
    path: str
        path to csv

    Returns
    -------
    dict: dictionary
        dict of label value to name
    """
    import pandas as pd

    labels = pd.read_csv(path)
    error_and_exit(
        labels.shape[1] >= 2,
        f"{path} needs two columns: label value and label name",
    )
    return {
        int(value): str(name)
        for value, name in zip(labels.iloc[:, 0], labels.iloc[:, 1])
    }


def load_atlas(atlas_paths: list, labels_csv: str = None) -> dict:
    """
    Function to load an atlas made of a
    dlabel/dscalar cifti, L/R gifti label
    files and/or a nifti volume

    Parameters
    ----------
    atlas_paths: list
        list of atlas files
    labels_csv: str
        optional csv of label names.
        Overrides names in the atlas files

    Returns
    -------
    dict: dictionary
        L and R surface label arrays,
        vol nifti label image (any can be None)
        and names: dict of label value to name
    """
    import nibabel as nib

    atlas = {"L": None, "R": None, "vol": None, "names": {}}
    for path in atlas_paths:
        img_type = imaging_type(path)
        atlas["names"].update(read_label_names(path))
        if img_type == "cifti":
            cifti = get_cifti_data(path)
            for hemi in ("L", "R"):
                if cifti[f"{hemi}_surf"] is not None:
                    atlas[hemi] = np.rint(cifti[f"{hemi}_surf"][:, 0]).astype(int)
            if "vol" in cifti:
                vol = cifti["vol"]
                atlas["vol"] = nib.Nifti1Image(
                    np.rint(vol.get_fdata()[..., 0]).astype(np.int32), vol.affine
                )
        elif img_type == "gifti":
            atlas[hemisphere(path)] = np.rint(nib.load(path).darrays[0].data).astype(
                int
            )
        else:
            vol = nib.load(path)
            data = vol.get_fdata()
            if data.ndim == 4:
                data = data[..., 0]
            atlas["vol"] = nib.Nifti1Image(np.rint(data).astype(np.int32), vol.affine)
    if labels_csv:
        atlas["names"] = read_label_file(labels_csv)
    return atlas


def load_surface_coords(path: str) -> np.ndarray:
    """
    Function to load vertex
    co-ordinates of a surface

    Parameters
    ----------
    path: str
        path to surf.gii

    Returns
    -------
    np.ndarray: array
        n vertices by 3 array
    """
    import nibabel as nib

    return nib.load(path).agg_data("NIFTI_INTENT_POINTSET")


def nearest_vertex_resample(
    values: np.ndarray, source_surface: np.ndarray, target_surface: np.ndarray
) -> np.ndarray:
    """
    Function to resample surface data by
    giving each target vertex the value of
    the nearest source vertex. The surfaces
    must be in the same space (i.e both
    inflated or both midthickness of the
    same template).

    Parameters
    ----------
    values: np.ndarray
        data on the source surface
    source_surface: np.ndarray
        source vertex co-ordinates
    target_surface: np.ndarray
        target vertex co-ordinates

    Returns
    -------
    np.ndarray: array
        data on the target surface
    """
    from scipy.spatial import cKDTree

    _, indices = cKDTree(source_surface).query(target_surface, k=1)
    return values[indices]


def resample_volume_labels(atlas_vol: object, target_vol: object) -> np.ndarray:
    """
    Function to resample an atlas volume onto
    the voxel grid of a target volume using
    nearest neighbour interpolation

    Parameters
    ----------
    atlas_vol: nib.Nifti1Image
        atlas label volume
    target_vol: nib.Nifti1Image
        volume whose grid to resample to

    Returns
    -------
    np.ndarray: array
        3D array of labels on the target grid
    """
    from nibabel.processing import resample_from_to

    target_shape = target_vol.shape[:3]
    if atlas_vol.shape[:3] == target_shape and np.allclose(
        atlas_vol.affine, target_vol.affine
    ):
        return np.asarray(atlas_vol.dataobj)
    resampled = resample_from_to(atlas_vol, (target_shape, target_vol.affine), order=0)
    return np.rint(resampled.get_fdata()).astype(int)


def surface_labels(
    atlas: dict, hemi: str, n_vertices: int, surfaces: dict
) -> np.ndarray:
    """
    Function to get atlas labels for a
    component surface, resampling if
    the vertex numbers differ

    Parameters
    ----------
    atlas: dict
        atlas from load_atlas
    hemi: str
        L or R
    n_vertices: int
        number of vertices of the component surface
    surfaces: dict
        dict of atlas_L, atlas_R, component_L,
        component_R surface paths (can be None)

    Returns
    -------
    np.ndarray: array
        labels for each component vertex
    """
    labels = atlas[hemi]
    error_and_exit(labels is not None, f"Atlas has no {hemi} hemisphere surface")
    if labels.shape[0] == n_vertices:
        return labels
    atlas_surface = surfaces.get(f"atlas_{hemi}")
    component_surface = surfaces.get(f"component_{hemi}")
    error_and_exit(
        atlas_surface and component_surface,
        f"Atlas {hemi} surface has {labels.shape[0]} vertices but the components have "
        f"{n_vertices}. Provide --atlas_surfaces and --component_surfaces to resample",
    )
    return nearest_vertex_resample(
        labels,
        load_surface_coords(atlas_surface),
        load_surface_coords(component_surface),
    )


def component_space(group_grey: list) -> list:
    """
    Function to load the group grey matter
    components as parts (L, R surfaces and volumes)

    Parameters
    ----------
    group_grey: list
        list of group grey matter files

    Returns
    -------
    list: list object
        list of dicts with hemi (L, R or vol),
        data (n by components) and for volumes
        the image whose grid the data is on
    """
    import nibabel as nib

    parts = []
    for path in sorted(group_grey):
        img_type = imaging_type(path)
        if img_type == "cifti":
            cifti = get_cifti_data(path)
            for hemi in ("L", "R"):
                if cifti[f"{hemi}_surf"] is not None:
                    parts.append({"hemi": hemi, "data": cifti[f"{hemi}_surf"]})
            if "vol" in cifti:
                vol = cifti["vol"]
                data = vol.get_fdata()
                parts.append(
                    {
                        "hemi": "vol",
                        "data": data.reshape(-1, data.shape[-1]),
                        "image": vol,
                    }
                )
        elif img_type == "gifti":
            parts.append({"hemi": hemisphere(path), "data": load_grey_part(path)})
        else:
            vol = nib.load(path)
            data = load_grey_part(path)
            parts.append(
                {"hemi": "vol", "data": data.reshape(-1, data.shape[-1]), "image": vol}
            )
    return parts


PART_NAMES = {"L": "left hemisphere", "R": "right hemisphere", "vol": "volume"}


def parts_covered_by_atlas(parts: list, atlas: dict) -> list:
    """
    Function to keep only the component parts
    the atlas covers. i.e surface only atlas
    with surface and volume components only
    uses the surfaces. Exits if the atlas
    covers none of the components.

    Parameters
    ----------
    parts: list
        list of parts from component_space
    atlas: dict
        atlas from load_atlas

    Returns
    -------
    list: list object
        parts with atlas coverage
    """
    col = colours()
    covered = [part for part in parts if atlas[part["hemi"]] is not None]
    skipped = sorted(
        {PART_NAMES[part["hemi"]] for part in parts}
        - {PART_NAMES[part["hemi"]] for part in covered}
    )
    error_and_exit(
        covered,
        "The atlas does not cover any of the components. Components have: "
        + ", ".join(sorted({PART_NAMES[part["hemi"]] for part in parts}))
        + ". Atlas has: "
        + (
            ", ".join(PART_NAMES[key] for key in PART_NAMES if atlas[key] is not None)
            or "nothing"
        ),
    )
    if skipped:
        nprint(
            f"{col['red']}Atlas has no {', '.join(skipped)}. "
            f"Defining components on the rest only{col['reset']}"
        )
    return covered


def atlas_in_component_space(parts: list, atlas: dict, surfaces: dict) -> np.ndarray:
    """
    Function to get atlas labels for every
    element of the component parts

    Parameters
    ----------
    parts: list
        list of parts from component_space
    atlas: dict
        atlas from load_atlas
    surfaces: dict
        dict of surfaces for resampling

    Returns
    -------
    np.ndarray: array
        labels with the same length as the
        concatenated component data
    """
    labels = []
    for part in parts:
        if part["hemi"] == "vol":
            labels.append(
                resample_volume_labels(atlas["vol"], part["image"]).reshape(-1)
            )
        else:
            labels.append(
                surface_labels(atlas, part["hemi"], part["data"].shape[0], surfaces)
            )
    return np.concatenate(labels)


def network_masks_from_labels(labels: np.ndarray, names: dict) -> dict:
    """
    Function to turn an array of integer
    labels into one boolean mask per network

    Parameters
    ----------
    labels: np.ndarray
        label for each element
    names: dict
        dict of label value to name. Label 0
        is treated as unlabelled. If empty
        every non-zero label is used and named
        by its value

    Returns
    -------
    dict: dictionary
        network name to boolean mask
    """
    values = sorted(names) if names else sorted(np.unique(labels))
    return {
        names.get(value, str(value)): labels == value for value in values if value != 0
    }


def dice_definitions(
    components: np.ndarray, network_masks: dict, threshold: float
) -> object:
    """
    Function to calculate the dice score
    of every component with every network.

    Only elements in the seed (non-zero in any
    component) are used, so image background and
    medial wall do not count towards the networks.
    Components are thresholded at
    mean + threshold * std then binarised.

    Parameters
    ----------
    components: np.ndarray
        n by components array
    network_masks: dict
        network name to boolean mask of
        the n elements. Masks can overlap
    threshold: float
        z score threshold. 0 is no thresholding

    Returns
    -------
    pd.DataFrame: DataFrame
        component by network dice scores with the
        best matching network and its dice score
    """
    import pandas as pd

    seed = np.any(components != 0, axis=1)
    thresholded = threshold_columns(components[seed], threshold) > 0
    dice = pd.DataFrame(
        {
            name: [
                calculate_dice(thresholded[:, comp], mask[seed])
                for comp in range(thresholded.shape[1])
            ]
            for name, mask in network_masks.items()
        }
    )
    best = dice.idxmax(axis=1).where(dice.max(axis=1) > 0, "")
    dice.insert(0, "dice", dice.max(axis=1))
    dice.insert(0, "network", best)
    dice.insert(0, "component", range(thresholded.shape[1]))
    return dice


def define_components(
    components: np.ndarray, labels: np.ndarray, names: dict, threshold: float
) -> object:
    """
    Function to calculate the dice score
    of every component with every network
    of a label atlas.

    Parameters
    ----------
    components: np.ndarray
        n by components array
    labels: np.ndarray
        atlas label for each of the n elements
    names: dict
        dict of label value to name. Label 0
        is treated as unlabelled
    threshold: float
        z score threshold. 0 is no thresholding

    Returns
    -------
    pd.DataFrame: DataFrame
        component by network dice scores with the
        best matching network and its dice score
    """
    return dice_definitions(
        components, network_masks_from_labels(labels, names), threshold
    )


def read_fsl_atlas_xml(path: str) -> dict:
    """
    Function to read label names from an
    FSL atlas xml (i.e $FSLDIR/data/atlases/JHU-labels.xml).
    For label atlases the index is the voxel value,
    for probabilistic atlases it is the volume (0 based).

    Parameters
    ----------
    path: str
        path to xml

    Returns
    -------
    dict: dictionary
        dict of index to name
    """
    import xml.etree.ElementTree as ET

    labels = ET.parse(path).getroot().findall("./data/label")
    error_and_exit(labels, f"No labels found in {path}")
    return {int(label.attrib["index"]): label.text.strip() for label in labels}


def read_label_file(path: str) -> dict:
    """
    Function to read label names from
    a csv or an FSL atlas xml

    Parameters
    ----------
    path: str
        path to csv or xml

    Returns
    -------
    dict: dictionary
        dict of label value (or volume) to name
    """
    if path.lower().endswith(".xml"):
        return read_fsl_atlas_xml(path)
    return read_labels_csv(path)


def wm_atlas_masks(
    atlas_path: str, names: dict, target_vol: object, prob_threshold: float
) -> dict:
    """
    Function to get white matter atlas
    network masks on the component voxel grid.

    A 3D atlas is treated as integer labels and
    resampled with nearest neighbour. A 4D atlas is
    treated as probabilistic (one volume per tract,
    i.e XTRACT or JHU tracts): each volume is resampled
    with linear interpolation then thresholded at
    prob_threshold percent. Atlases with values
    from 0 to 1 are treated as proportions.

    Parameters
    ----------
    atlas_path: str
        path to atlas nifti
    names: dict
        label value (3D) or volume index (4D) to name.
        Can be empty
    target_vol: nib.Nifti1Image
        volume whose grid to resample to
    prob_threshold: float
        percentage to threshold probabilistic atlases at

    Returns
    -------
    dict: dictionary
        network name to flat boolean mask
    """
    import nibabel as nib
    from nibabel.processing import resample_from_to

    img = nib.load(atlas_path)
    if len(img.shape) == 3 or img.shape[3] == 1:
        data = np.asarray(img.dataobj).reshape(img.shape[:3])
        labels = resample_volume_labels(
            nib.Nifti1Image(np.rint(data).astype(np.int32), img.affine), target_vol
        )
        return network_masks_from_labels(labels.reshape(-1), names)

    target = (target_vol.shape[:3], target_vol.affine)
    volumes = [np.asarray(img.dataobj[..., idx]) for idx in range(img.shape[3])]
    scale = 100.0 if max(vol.max() for vol in volumes) <= 1 else 1.0
    masks = {}
    for idx, vol in enumerate(volumes):
        resampled = resample_from_to(
            nib.Nifti1Image(vol.astype(np.float32), img.affine), target, order=1
        ).get_fdata()
        masks[names.get(idx, f"volume_{idx}")] = (
            resampled * scale >= prob_threshold
        ).reshape(-1)
    return masks


def save_definitions(definitions: object, args: dict, prefix: str, name: str) -> None:
    """
    Function to save definitions as a csv

    Parameters
    ----------
    definitions: pd.DataFrame
        definitions to save
    args: dict
        cmdline arguments (stats_dir, algo, dim)
    prefix: str
        G or W
    name: str
        name of the atlas

    Returns
    -------
    None
    """
    col = colours()
    out_file = os.path.join(
        args["stats_dir"],
        f"{prefix}_{name}_{args['algo'].upper()}_dim{args['dim']}_definitions.csv",
    )
    definitions.to_csv(out_file, index=False)
    nprint(f"{col['pink']}Saved:{col['reset']} {out_file}")


def grey_matter_definitions(args: dict) -> None:
    """
    Function to define the grey matter
    components by a grey matter atlas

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
    error_and_exit(args["group_grey"], "Unable to find group grey matter components")
    surfaces = {}
    for key in ("atlas_surfaces", "component_surfaces"):
        if args.get(key):
            surfaces[f"{key.split('_')[0]}_L"] = args[key][0]
            surfaces[f"{key.split('_')[0]}_R"] = args[key][1]

    nprint(f"{col['pink']}Loading:{col['reset']} Grey matter atlas")
    atlas = load_atlas(args["atlas"], args.get("labels"))
    nprint(f"{col['pink']}Loading:{col['reset']} Group grey matter components")
    parts = parts_covered_by_atlas(component_space(args["group_grey"]), atlas)
    components = np.concatenate([part["data"] for part in parts], axis=0)
    labels = atlas_in_component_space(parts, atlas, surfaces)

    nprint(f"{col['pink']}Calculating:{col['reset']} Grey matter Dice scores")
    definitions = define_components(
        components, labels, atlas["names"], args["threshold"]
    )
    save_definitions(definitions, args, "G", args.get("name") or "atlas")


def white_matter_definitions(args: dict) -> None:
    """
    Function to define the white matter
    components by a white matter atlas

    Parameters
    ----------
    args: dict
        cmdline dictionary
        arguments

    Returns
    -------
    None
    """
    import nibabel as nib

    col = colours()
    error_and_exit(
        args.get("group_white") and os.path.exists(args["group_white"]),
        "Unable to find group white matter components",
    )
    nprint(f"{col['pink']}Loading:{col['reset']} Group white matter components")
    white = nib.load(args["group_white"])
    data = white.get_fdata()
    components = data.reshape(-1, data.shape[-1])

    nprint(f"{col['pink']}Loading:{col['reset']} White matter atlas")
    names = read_label_file(args["wm_labels"]) if args.get("wm_labels") else {}
    masks = wm_atlas_masks(
        args["wm_atlas"], names, white, args.get("wm_prob_threshold", 25)
    )

    nprint(f"{col['pink']}Calculating:{col['reset']} White matter Dice scores")
    definitions = dice_definitions(components, masks, args["threshold"])
    save_definitions(definitions, args, "W", args.get("wm_name") or "wm_atlas")


def interp_main(args: dict) -> None:
    """
    Main interp function. Defines grey matter
    components by a grey matter atlas and/or
    white matter components by a white matter atlas

    Parameters
    ----------
    args: dict
        cmdline dictionary
        arguments

    Returns
    -------
    None
    """
    error_and_exit(
        args.get("atlas") or args.get("wm_atlas"),
        "Please provide a grey matter (--atlas) and/or white matter (--wm_atlas) atlas",
    )
    if args.get("atlas"):
        grey_matter_definitions(args)
    if args.get("wm_atlas"):
        white_matter_definitions(args)
