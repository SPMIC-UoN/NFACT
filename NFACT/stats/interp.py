"""
Interpret group components with grey and/or white matter atlases.

Components are not thresholded. Instead, following FSL MELODIC:

1. Each grey and white matter component is noise normalised by the
   residual of the group average matrix (see residual_noise.py), when
   the matrix is available.
2. A Gaussian/Gamma mixture model is fitted to each component
   (see mixture_model.py). The posterior probability of each vertex or
   voxel belonging to the component is saved as a probability map, with
   the noise normalised maps and maps thresholded at --mm_thresh.
3. The composition of each component by the networks of a binary atlas
   is calculated from these probabilities (see composition.py): the share
   of the component in each network, its credible interval, the coverage
   of the network, the enrichment over chance and the probability that
   each network is the best description of the component.

The atlas is resampled into component space first: surfaces by nearest
vertex (when the resolutions differ), volumes by nearest neighbour onto the
component voxel grid.
"""

from NFACT.base.imagehandling import get_cifti_data, imaging_type, rename_seed
from NFACT.base.utils import colours, error_and_exit, nprint
from NFACT.stats.statsmap import load_grey_part
import numpy as np
import os
import re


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
        data (n by components), source (the file
        it came from) and for volumes the image
        whose grid the data is on
    """
    import nibabel as nib

    parts = []
    for path in sorted(group_grey):
        img_type = imaging_type(path)
        if img_type == "cifti":
            cifti = get_cifti_data(path)
            for hemi in ("L", "R"):
                if cifti[f"{hemi}_surf"] is not None:
                    parts.append(
                        {"hemi": hemi, "data": cifti[f"{hemi}_surf"], "source": path}
                    )
            if "vol" in cifti:
                vol = cifti["vol"]
                data = vol.get_fdata()
                parts.append(
                    {
                        "hemi": "vol",
                        "data": data.reshape(-1, data.shape[-1]),
                        "image": vol,
                        "source": path,
                    }
                )
        elif img_type == "gifti":
            parts.append(
                {"hemi": hemisphere(path), "data": load_grey_part(path), "source": path}
            )
        else:
            vol = nib.load(path)
            data = load_grey_part(path)
            parts.append(
                {
                    "hemi": "vol",
                    "data": data.reshape(-1, data.shape[-1]),
                    "image": vol,
                    "source": path,
                }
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


def normalise_grey(parts: list, noise: list, scale: np.ndarray = None) -> list:
    """
    Function to noise normalise the grey matter
    parts and get the seed mask of each part.

    Parameters
    ----------
    parts: list
        parts from component_space
    noise: list
        noise of each element per part (NaN outside
        the seed). None if not noise normalising
    scale: np.ndarray
        regression standard error scale of each
        component (ones if None)

    Returns
    -------
    list: list object
        parts with zstat (elements by components)
        and mask (seed elements) added
    """
    if noise is None:
        seed = [np.any(part["data"] != 0, axis=1) for part in parts]
        return [
            {**part, "zstat": np.array(part["data"], dtype=np.float64), "mask": mask}
            for part, mask in zip(parts, seed, strict=True)
        ]
    normalised = []
    for part, part_noise in zip(parts, noise, strict=True):
        mask = np.isfinite(part_noise)
        zstat = np.zeros(part["data"].shape)
        zstat[mask] = part["data"][mask] / (
            part_noise[mask, None] * (1.0 if scale is None else scale[None, :])
        )
        normalised.append({**part, "zstat": zstat, "mask": mask})
    return normalised


def mixture_model_parts(parts: list, args: dict) -> dict:
    """
    Function to fit the mixture model to every
    grey matter component across all its parts
    (the whole seed).

    Parameters
    ----------
    parts: list
        parts from normalise_grey
    args: dict
        cmdline arguments (algo, mm_thresh)

    Returns
    -------
    dict: dictionary
        parts with probability and thresholded maps
        added, and the mixture model fits
    """
    from NFACT.stats.mixture_model import mixture_model_components

    zstat = np.concatenate([part["zstat"] for part in parts], axis=0)
    mask = np.concatenate([part["mask"] for part in parts])
    mixture = mixture_model_components(
        zstat, mask, args["algo"].upper() == "ICA", args.get("mm_thresh", 0.5)
    )
    splits = np.cumsum([part["zstat"].shape[0] for part in parts])[:-1]
    probability = np.split(mixture["probability"], splits)
    thresholded = np.split(mixture["thresholded"], splits)
    return {
        "parts": [
            {**part, "probability": prob, "thresholded": thresh}
            for part, prob, thresh in zip(parts, probability, thresholded, strict=True)
        ],
        "fits": mixture["fits"],
    }


def mixture_file_name(source: str, label: str, directory: str) -> str:
    """
    Function to name a mixture model output after
    its component file: G_NMF_dim50_left_seed.func.gii
    becomes <directory>/G_probmap_NMF_dim50_left_seed

    Parameters
    ----------
    source: str
        component file
    label: str
        zstat, probmap or thresh_zstat
    directory: str
        output directory

    Returns
    -------
    str: string
        path without the extension
    """
    name = re.sub(
        r"(\.dscalar\.nii|\.func\.gii|\.shape\.gii|\.gii|\.nii\.gz|\.nii)$",
        "",
        os.path.basename(source),
    )
    name = re.sub(r"^([GW])_", rf"\1_{label}_", name)
    return os.path.join(directory, name)


def cifti_grayordinates(reference: str, parts: list, key: str) -> np.ndarray:
    """
    Function to put part maps back into the
    grayordinate order of a reference cifti

    Parameters
    ----------
    reference: str
        cifti the parts were loaded from
    parts: list
        parts of the cifti
    key: str
        which map of the parts to use

    Returns
    -------
    np.ndarray: array
        grayordinates by components
    """
    import nibabel as nib

    brain_models = nib.load(reference).header.get_axis(1)
    by_hemi = {part["hemi"]: part[key] for part in parts}
    n_comps = parts[0][key].shape[1]
    data = np.zeros((len(brain_models), n_comps))
    for name, indices, model in brain_models.iter_structures():
        if name == "CIFTI_STRUCTURE_CORTEX_LEFT" and "L" in by_hemi:
            data[indices] = by_hemi["L"][model.vertex]
        elif name == "CIFTI_STRUCTURE_CORTEX_RIGHT" and "R" in by_hemi:
            data[indices] = by_hemi["R"][model.vertex]
        elif "vol" in by_hemi and model.volume_mask.any():
            grid = by_hemi["vol"].reshape(model.volume_shape + (n_comps,))
            data[indices] = grid[tuple(model.voxel.T)]
    return data


def save_grey_mixture_maps(parts: list, directory: str) -> None:
    """
    Function to save the grey matter zstat, probability
    and thresholded maps in the format of the components

    Parameters
    ----------
    parts: list
        parts from mixture_model_parts
    directory: str
        output directory

    Returns
    -------
    None
    """
    from NFACT.stats.statsmap import save_cifti_map, save_gifti_map, save_nifti_map

    col = colours()
    sources = list(dict.fromkeys(part["source"] for part in parts))
    for source in sources:
        source_parts = [part for part in parts if part["source"] == source]
        img_type = imaging_type(source)
        for label, key in (
            ("zstat", "zstat"),
            ("probmap", "probability"),
            ("thresh_zstat", "thresholded"),
        ):
            file_name = mixture_file_name(source, label, directory)
            if img_type == "cifti":
                save_cifti_map(
                    source, cifti_grayordinates(source, source_parts, key), file_name
                )
            elif img_type == "gifti":
                save_gifti_map(source, source_parts[0][key], file_name)
            else:
                part = source_parts[0]
                save_nifti_map(
                    source,
                    part[key].reshape(part["image"].shape[:3] + (-1,)),
                    file_name,
                )
        nprint(
            f"{col['pink']}Saved:{col['reset']} mixture model maps of {os.path.basename(source)}"
        )


def part_resels(part: dict, surfaces: dict) -> np.ndarray:
    """
    Function to get the resels per element of
    each component of a part, from the smoothness
    of its probability map. Surfaces need the
    component surface mesh.

    Parameters
    ----------
    part: dict
        part with probability and mask
    surfaces: dict
        component_L and component_R surface paths

    Returns
    -------
    np.ndarray: array
        resels per element for each component,
        NaN when the smoothness can not be estimated
    """
    from NFACT.stats.composition import load_mesh, surface_resels, volume_resels

    n_comps = part["probability"].shape[1]
    n_elements = max(int(part["mask"].sum()), 1)
    if part["hemi"] == "vol":
        shape = part["image"].shape[:3]
        mask = part["mask"].reshape(shape)
        resels = [
            volume_resels(part["probability"][:, comp].reshape(shape), mask)
            for comp in range(n_comps)
        ]
        return np.array(resels) / n_elements
    surface = surfaces.get(f"component_{part['hemi']}")
    if not surface:
        return np.full(n_comps, np.nan)
    mesh = load_mesh(surface)
    error_and_exit(
        mesh["areas"].size == part["mask"].size,
        f"{surface} has {mesh['areas'].size} vertices but the components have "
        f"{part['mask'].size}",
    )
    resels = [
        surface_resels(part["probability"][:, comp], part["mask"], mesh)
        for comp in range(n_comps)
    ]
    return np.array(resels) / n_elements


def save_definitions(
    tables: tuple, args: dict, prefix: str, name: str, fits: list
) -> None:
    """
    Function to save the definitions and composition csvs

    Parameters
    ----------
    tables: tuple
        definitions and composition pd.DataFrames
    args: dict
        cmdline arguments (stats_dir, algo, dim)
    prefix: str
        G or W
    name: str
        name of the atlas
    fits: list
        mixture model fits

    Returns
    -------
    None
    """
    col = colours()
    definitions, composition = tables
    stem = os.path.join(
        args["stats_dir"], f"{prefix}_{name}_{args['algo'].upper()}_dim{args['dim']}"
    )
    definitions.to_csv(f"{stem}_definitions.csv", index=False)
    composition.to_csv(f"{stem}_composition.csv", index=False)
    nprint(f"{col['pink']}Saved:{col['reset']} {stem}_definitions.csv")
    nprint(f"{col['pink']}Saved:{col['reset']} {stem}_composition.csv")
    if definitions["effective_size"].isna().all():
        nprint(
            f"{col['red']}Credible intervals and probability_best need the smoothness of "
            f"the components. Give --component_surfaces for surface components{col['reset']}"
        )


def mixture_directory(args: dict) -> str:
    """
    Function to make the mixture model output folder

    Parameters
    ----------
    args: dict
        cmdline arguments (stats_dir)

    Returns
    -------
    str: string
        path to folder
    """
    directory = os.path.join(args["stats_dir"], "mixture_model")
    os.makedirs(directory, exist_ok=True)
    return directory


def grey_matter_definitions(
    args: dict, parts: list, noise: list, scale: np.ndarray = None
) -> None:
    """
    Function to define the grey matter
    components by a grey matter atlas

    Parameters
    ----------
    args: dict
        cmdline dictionary
        arguments
    parts: list
        grey matter parts from component_space
    noise: list
        noise of each part, or None

    Returns
    -------
    None
    """
    from NFACT.stats.composition import composition_tables

    col = colours()
    surfaces = {}
    for key in ("atlas_surfaces", "component_surfaces"):
        if args.get(key):
            surfaces[f"{key.split('_')[0]}_L"] = args[key][0]
            surfaces[f"{key.split('_')[0]}_R"] = args[key][1]

    nprint(f"{col['pink']}Mixture modelling:{col['reset']} Grey matter components")
    mixture = mixture_model_parts(normalise_grey(parts, noise, scale), args)
    save_grey_mixture_maps(mixture["parts"], mixture_directory(args))

    nprint(f"{col['pink']}Loading:{col['reset']} Grey matter atlas")
    atlas = load_atlas(args["atlas"], args.get("labels"))
    covered = parts_covered_by_atlas(mixture["parts"], atlas)
    labels = atlas_in_component_space(covered, atlas, surfaces)
    in_seed = np.concatenate([part["mask"] for part in covered])
    probability = np.concatenate([part["probability"] for part in covered])[in_seed]
    zstat = np.concatenate([part["zstat"] for part in covered])[in_seed]
    resels = np.concatenate(
        [
            np.repeat(part_resels(part, surfaces)[None, :], part["mask"].size, axis=0)
            for part in covered
        ]
    )[in_seed]
    masks = {
        name: mask[in_seed]
        for name, mask in network_masks_from_labels(labels, atlas["names"]).items()
    }
    nprint(f"{col['pink']}Calculating:{col['reset']} Grey matter composition")
    tables = composition_tables(
        probability,
        zstat,
        masks,
        resels,
        mixture["fits"],
        args.get("mm_thresh", 0.5),
        args.get("label_by", "cosine"),
        args["algo"].upper() == "ICA",
    )
    save_definitions(tables, args, "G", args.get("name") or "atlas", mixture["fits"])


def white_matter_definitions(
    args: dict, white: object, noise: np.ndarray, scale: np.ndarray = None
) -> None:
    """
    Function to define the white matter
    components by a white matter atlas

    Parameters
    ----------
    args: dict
        cmdline dictionary
        arguments
    white: nib.Nifti1Image
        white matter components
    noise: np.ndarray
        noise of each voxel (NaN outside the
        tract space), or None

    Returns
    -------
    None
    """
    from NFACT.base.imagehandling import save_volume
    from NFACT.stats.composition import composition_tables, volume_resels
    from NFACT.stats.mixture_model import mixture_model_components

    col = colours()
    data = white.get_fdata()
    shape = data.shape[:3]
    components = data.reshape(-1, data.shape[-1])
    if noise is None:
        mask = np.any(components != 0, axis=1)
        zstat = components
    else:
        mask = np.isfinite(noise)
        zstat = np.zeros(components.shape)
        zstat[mask] = components[mask] / (
            noise[mask, None] * (1.0 if scale is None else scale[None, :])
        )

    nprint(f"{col['pink']}Mixture modelling:{col['reset']} White matter components")
    mixture = mixture_model_components(
        zstat, mask, args["algo"].upper() == "ICA", args.get("mm_thresh", 0.5)
    )
    directory = mixture_directory(args)
    for label, maps in (
        ("zstat", zstat),
        ("probmap", mixture["probability"]),
        ("thresh_zstat", mixture["thresholded"]),
    ):
        save_volume(
            white,
            maps.reshape(shape + (-1,)),
            f"{mixture_file_name(args['group_white'], label, directory)}.nii.gz",
        )
    nprint(f"{col['pink']}Saved:{col['reset']} white matter mixture model maps")

    nprint(f"{col['pink']}Loading:{col['reset']} White matter atlas")
    names = read_label_file(args["wm_labels"]) if args.get("wm_labels") else {}
    masks = wm_atlas_masks(
        args["wm_atlas"], names, white, args.get("wm_prob_threshold", 25)
    )
    mask_grid = mask.reshape(shape)
    resels = np.array(
        [
            volume_resels(mixture["probability"][:, comp].reshape(shape), mask_grid)
            for comp in range(components.shape[1])
        ]
    ) / max(int(mask.sum()), 1)

    nprint(f"{col['pink']}Calculating:{col['reset']} White matter composition")
    tables = composition_tables(
        mixture["probability"][mask],
        zstat[mask],
        {name: network[mask] for name, network in masks.items()},
        np.repeat(resels[None, :], int(mask.sum()), axis=0),
        mixture["fits"],
        args.get("mm_thresh", 0.5),
        args.get("label_by", "cosine"),
        args["algo"].upper() == "ICA",
    )
    save_definitions(
        tables, args, "W", args.get("wm_name") or "wm_atlas", mixture["fits"]
    )


def interp_main(args: dict) -> None:
    """
    Main interp function. Noise normalises and mixture
    models the group components, then defines grey matter
    components by a grey matter atlas and/or white matter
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
    from NFACT.base.setup import process_input_imgs
    from NFACT.stats.residual_noise import decomp_log_arguments, noise_normalise

    col = colours()
    error_and_exit(
        args.get("atlas") or args.get("wm_atlas"),
        "Please provide a grey matter (--atlas) and/or white matter (--wm_atlas) atlas",
    )
    for key in ("seeds", "roi"):
        if args.get(key):
            args[key] = process_input_imgs(args[key])
    has_grey = bool(args.get("group_grey"))
    has_white = bool(args.get("group_white")) and os.path.exists(args["group_white"])
    error_and_exit(
        has_grey or not args.get("atlas"),
        "Unable to find group grey matter components",
    )
    error_and_exit(
        has_white or not args.get("wm_atlas"),
        "Unable to find group white matter components",
    )
    nprint(f"{col['pink']}Loading:{col['reset']} Group components")
    parts = component_space(args["group_grey"]) if has_grey else None
    white = nib.load(args["group_white"]) if has_white else None
    noise = None
    if parts is not None and args.get("nfact_decomp_dir"):
        log_arguments = decomp_log_arguments(
            args["nfact_decomp_dir"], args["algo"], args["dim"]
        )
        noise = noise_normalise(parts, white, args, log_arguments)
    noise = noise or {}
    if args.get("atlas"):
        grey_matter_definitions(args, parts, noise.get("grey"), noise.get("grey_scale"))
    if args.get("wm_atlas"):
        white_matter_definitions(
            args, white, noise.get("white"), noise.get("white_scale")
        )
