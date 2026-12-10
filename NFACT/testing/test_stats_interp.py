"""
Unit tests for nfact_stats interp (mixture modelling components and
defining them by their composition of atlas networks).
"""

from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd
import pytest

from NFACT.stats.interp import (
    interp_main,
    nearest_vertex_resample,
    resample_volume_labels,
)
from NFACT.stats.nfactstats import process_nfactstats_args
from NFACT.stats.stats_args import nfact_stats_modules

N_VERTS = 100
N_COMPS = 3
VOL_SHAPE = (4, 4, 4)
NETWORKS = {0: "???", 1: "NetA", 2: "NetB"}
DEFINITION_COLUMNS = [
    "component",
    "network",
    "label_by",
    "score",
    "probability_best",
    "runner_up",
    "runner_up_score",
    "cross_check_network",
    "containment",
    "coverage",
    "enrichment",
    "size",
    "active_elements",
    "effective_size",
    "mixture_model",
]


def _containment(composition_csv: Path) -> pd.DataFrame:
    """
    Function to get the containment of every component
    (rows) in every network (columns).

    Parameters
    ----------
    composition_csv: Path
        path to a _composition.csv

    Returns
    -------
    pd.DataFrame: dataframe
        components by networks containment
    """
    composition = pd.read_csv(composition_csv)
    return composition.pivot(index="component", columns="network", values="containment")


def test_nearest_vertex_resample() -> None:
    """
    Function to test nearest vertex resampling picks the closest source vertex.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    source = np.array([[0.0, 0, 0], [10, 0, 0], [20, 0, 0]])
    target = np.array([[1.0, 0, 0], [19, 0, 0], [9, 0, 0]])
    values = np.array([5, 6, 7])
    assert np.array_equal(nearest_vertex_resample(values, source, target), [5, 7, 6])


def test_resample_volume_labels() -> None:
    """
    Function to test volume label resampling onto a coarser grid
    keeps integer labels (nearest neighbour) and is a no-op on the same grid.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    fine = np.zeros((8, 8, 8), dtype=np.int32)
    fine[4:] = 2
    fine[:4] = 1
    atlas = nb.Nifti1Image(fine, np.diag([0.5, 0.5, 0.5, 1]))
    target = nb.Nifti1Image(np.zeros(VOL_SHAPE), np.eye(4))
    coarse = resample_volume_labels(atlas, target)
    assert coarse.shape == VOL_SHAPE
    assert set(np.unique(coarse)) == {1, 2}
    assert np.all(coarse[:2] == 1) and np.all(coarse[2:] == 2)
    assert np.array_equal(resample_volume_labels(atlas, atlas), fine)


def _surface(path: Path, coords: np.ndarray) -> str:
    """
    Function to save a surf.gii

    Parameters
    ----------
    path: Path
        file to save to
    coords: np.ndarray
        vertex co-ordinates

    Returns
    -------
    str: string
        path to surface
    """
    triangles = np.array([[0, 1, 2]], dtype=np.int32)
    nb.GiftiImage(
        darrays=[
            nb.gifti.GiftiDataArray(
                coords.astype(np.float32), intent="NIFTI_INTENT_POINTSET"
            ),
            nb.gifti.GiftiDataArray(triangles, intent="NIFTI_INTENT_TRIANGLE"),
        ]
    ).to_filename(str(path))
    return str(path)


def _expected_components() -> dict:
    """
    Function to make components that match the
    synthetic atlas: comp 0 is in NetA, comp 1 in NetB and
    comp 2 is only the left hemisphere part of NetA. Signal
    elements are 5 to 8, the background 0.001 to 0.2. Each
    component is about 10% signal, as real components are sparse.

    Parameters
    ----------
    None

    Returns
    -------
    dict: dictionary
        L, R (vertices, comps) and vol (x, y, z, comps)
    """
    rng = np.random.default_rng(1)
    signal = np.zeros((2 * N_VERTS + int(np.prod(VOL_SHAPE)), N_COMPS), dtype=bool)
    left, right, vol = np.split(signal, [N_VERTS, 2 * N_VERTS])
    left[:10, 0] = right[:10, 0] = True
    left[10:20, 1] = right[10:20, 1] = True
    left[:10, 2] = True
    vol_signal = vol.reshape(VOL_SHAPE + (N_COMPS,))
    vol_signal[:2, :2, :2, 0] = True
    vol_signal[2:, :2, :2, 1] = True
    values = np.where(
        signal,
        rng.uniform(5.0, 8.0, signal.shape),
        rng.uniform(0.001, 0.2, signal.shape),
    )
    left, right, vol = np.split(values, [N_VERTS, 2 * N_VERTS])
    return {"L": left, "R": right, "vol": vol.reshape(VOL_SHAPE + (N_COMPS,))}


def _atlas_surface_labels() -> np.ndarray:
    """
    Function to make atlas labels on the atlas resolution surface:
    the first N_VERTS vertices sit on the component vertices, the
    rest are a decoy labelled NetB that resampling must ignore.

    Parameters
    ----------
    None

    Returns
    -------
    np.ndarray: array
        labels for 2 * N_VERTS vertices
    """
    labels = np.full(2 * N_VERTS, 2, dtype=np.int32)
    labels[:10] = 1
    return labels


def _atlas_volume() -> nb.Nifti1Image:
    """
    Function to make an atlas volume at twice the component resolution

    Parameters
    ----------
    None

    Returns
    -------
    nb.Nifti1Image
        label volume
    """
    fine = np.zeros((8, 8, 8), dtype=np.int32)
    fine[:4] = 1
    fine[4:] = 2
    return nb.Nifti1Image(fine, np.diag([0.5, 0.5, 0.5, 1]))


def _surfaces(tmp_path: Path) -> dict:
    """
    Function to write component and atlas resolution surfaces

    Parameters
    ----------
    tmp_path: Path
        directory to write to

    Returns
    -------
    dict: dictionary
        atlas_surfaces and component_surfaces lists (L, R)
    """
    coords = np.random.default_rng(0).uniform(0, 100, (N_VERTS, 3))
    decoys = coords + 500
    paths = {"atlas_surfaces": [], "component_surfaces": []}
    for hemi in ("L", "R"):
        paths["component_surfaces"].append(
            _surface(tmp_path / f"{hemi}.comp.surf.gii", coords)
        )
        paths["atlas_surfaces"].append(
            _surface(
                tmp_path / f"{hemi}.atlas.surf.gii", np.concatenate([coords, decoys])
            )
        )
    return paths


def _write_cifti_components(directory: Path) -> list:
    """
    Function to write the expected components as a dscalar

    Parameters
    ----------
    directory: Path
        directory to write to

    Returns
    -------
    list: list object
        list with the dscalar path
    """
    from nibabel.cifti2 import BrainModelAxis, Cifti2Header, Cifti2Image, ScalarAxis

    comps = _expected_components()
    brain_model = (
        BrainModelAxis.from_mask(np.ones(N_VERTS, dtype=bool), name="CortexLeft")
        + BrainModelAxis.from_mask(np.ones(N_VERTS, dtype=bool), name="CortexRight")
        + BrainModelAxis.from_mask(
            np.ones(VOL_SHAPE, dtype=bool), affine=np.eye(4), name="thalamus_left"
        )
    )
    data = np.concatenate(
        [comps["L"], comps["R"], comps["vol"].reshape(-1, N_COMPS)], axis=0
    )
    header = Cifti2Header.from_axes(
        (ScalarAxis([f"c{idx}" for idx in range(N_COMPS)]), brain_model)
    )
    path = directory / "G_NMF_dim3.dscalar.nii"
    nb.save(Cifti2Image(data.T.astype(np.float32), header), str(path))
    return [str(path)]


def _write_dlabel_atlas(directory: Path) -> list:
    """
    Function to write a dlabel atlas at a higher resolution
    than the components

    Parameters
    ----------
    directory: Path
        directory to write to

    Returns
    -------
    list: list object
        list with the dlabel path
    """
    from nibabel.cifti2 import BrainModelAxis, Cifti2Header, Cifti2Image, LabelAxis

    vol = _atlas_volume()
    brain_model = (
        BrainModelAxis.from_mask(np.ones(2 * N_VERTS, dtype=bool), name="CortexLeft")
        + BrainModelAxis.from_mask(np.ones(2 * N_VERTS, dtype=bool), name="CortexRight")
        + BrainModelAxis.from_mask(
            np.ones(vol.shape, dtype=bool), affine=vol.affine, name="thalamus_left"
        )
    )
    labels = _atlas_surface_labels()
    data = np.concatenate([labels, labels, vol.get_fdata().reshape(-1)])
    label_table = {key: (name, (0.5, 0.5, 0.5, 1.0)) for key, name in NETWORKS.items()}
    header = Cifti2Header.from_axes(
        (LabelAxis(["networks"], [label_table]), brain_model)
    )
    path = directory / "atlas_LR.dlabel.nii"
    nb.save(Cifti2Image(data[None, :].astype(np.float32), header), str(path))
    return [str(path)]


def _write_gifti_nifti_components(directory: Path) -> list:
    """
    Function to write the expected components as L/R func.gii
    and a nifti volume seed

    Parameters
    ----------
    directory: Path
        directory to write to

    Returns
    -------
    list: list object
        list of component files
    """
    comps = _expected_components()
    paths = []
    for hemi, seed in (("L", "left_seed"), ("R", "right_seed")):
        path = directory / f"G_NMF_dim3_{seed}.func.gii"
        nb.GiftiImage(
            darrays=[
                nb.gifti.GiftiDataArray(col.astype(np.float32)) for col in comps[hemi].T
            ]
        ).to_filename(str(path))
        paths.append(str(path))
    path = directory / "G_NMF_dim3_thalamus.nii.gz"
    nb.save(nb.Nifti1Image(comps["vol"], np.eye(4)), str(path))
    paths.append(str(path))
    return paths


def _write_gifti_nifti_atlas(directory: Path) -> dict:
    """
    Function to write L/R label.gii and nifti atlases plus a labels csv

    Parameters
    ----------
    directory: Path
        directory to write to

    Returns
    -------
    dict: dictionary
        atlas file list and labels csv path
    """
    paths = []
    for hemi in ("L", "R"):
        path = directory / f"atlas.{hemi}.label.gii"
        nb.GiftiImage(
            darrays=[
                nb.gifti.GiftiDataArray(
                    _atlas_surface_labels(), intent="NIFTI_INTENT_LABEL"
                )
            ]
        ).to_filename(str(path))
        paths.append(str(path))
    path = directory / "atlas_subcortical.nii.gz"
    nb.save(_atlas_volume(), str(path))
    paths.append(str(path))
    csv = directory / "networks.csv"
    pd.DataFrame(
        {"Network Order": list(NETWORKS), "Network Name": list(NETWORKS.values())}
    ).to_csv(csv, index=False)
    return {"atlas": paths, "labels": str(csv)}


@pytest.mark.parametrize(
    "formats, label_by",
    [("cifti", "cosine"), ("gifti_nifti", "cosine"), ("cifti", "correlation")],
)
def test_interp_main(tmp_path: Path, formats: str, label_by: str) -> None:
    """
    Function to test interp end to end: atlas at a higher resolution
    than the components (surfaces and volume), CIFTI and GIFTI/NIfTI inputs,
    labelled by cosine or correlation.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.
    formats: str
        cifti (dscalar components, dlabel atlas) or gifti_nifti
        (func.gii + nifti components, label.gii + nifti atlas + csv)
    label_by: str
        cosine or correlation

    Returns
    -------
    None
    """
    comp_dir = tmp_path / "components"
    stats_dir = tmp_path / "stats"
    comp_dir.mkdir()
    stats_dir.mkdir()
    if formats == "cifti":
        group_grey = _write_cifti_components(comp_dir)
        atlas = {"atlas": _write_dlabel_atlas(tmp_path), "labels": None}
    else:
        group_grey = _write_gifti_nifti_components(comp_dir)
        atlas = _write_gifti_nifti_atlas(tmp_path)

    interp_main(
        {
            "group_grey": group_grey,
            "stats_dir": str(stats_dir),
            "algo": "nmf",
            "dim": "3",
            "name": "test",
            "label_by": label_by,
            **atlas,
            **_surfaces(tmp_path),
        }
    )
    definitions = pd.read_csv(stats_dir / "G_test_NMF_dim3_definitions.csv")
    assert set(definitions["label_by"]) == {label_by}
    assert list(definitions.columns) == DEFINITION_COLUMNS + ["NetA", "NetB"]
    assert list(definitions["network"]) == ["NetA", "NetB", "NetA"]
    assert list(definitions["cross_check_network"]) == ["NetA", "NetB", "NetA"]
    assert (definitions["score"] > definitions["runner_up_score"]).all()
    # all of each component's signal is in its network, including comp 2
    # which only has the left hemisphere part of NetA
    contained = _containment(stats_dir / "G_test_NMF_dim3_composition.csv")
    assert contained.loc[0, "NetA"] > 0.95
    assert contained.loc[1, "NetB"] > 0.95
    assert contained.loc[2, "NetA"] > 0.95
    assert contained.loc[2, "NetB"] < 0.05
    # comp 0 is 10 L + 10 R vertices + 8 voxels, comp 2 the 10 L vertices
    assert definitions.loc[0, "active_elements"] == 28
    assert definitions.loc[2, "active_elements"] == 10
    assert set(definitions["mixture_model"]) <= {"GGM", "GMM"}
    assert definitions["probability_best"].notna().all()
    composition = pd.read_csv(stats_dir / "G_test_NMF_dim3_composition.csv")
    assert len(composition) == N_COMPS * 2
    assert (composition["containment_lower"] <= composition["containment"]).all()
    assert (composition["containment"] <= composition["containment_upper"]).all()
    mixture_maps = sorted(path.name for path in (stats_dir / "mixture_model").iterdir())
    assert len(mixture_maps) == 3 * len(group_grey)
    assert any(name.startswith("G_probmap_NMF_dim3") for name in mixture_maps)


def test_interp_needs_surfaces_when_resolutions_differ(tmp_path: Path) -> None:
    """
    Function to test interp exits with a clear error when the atlas and
    components have different vertex numbers and no surfaces are given.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    with pytest.raises(SystemExit):
        interp_main(
            {
                "group_grey": _write_cifti_components(tmp_path),
                "stats_dir": str(tmp_path),
                "algo": "NMF",
                "dim": "3",
                "name": "test",
                "atlas": _write_dlabel_atlas(tmp_path),
            }
        )


def test_interp_cli_args(tmp_path: Path) -> None:
    """
    Function to test the interp subcommand parses and does not need
    a list of subjects.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    decomp = tmp_path / "nfact_decomp"
    comp_dir = decomp / "components" / "NMF" / "decomp"
    comp_dir.mkdir(parents=True)
    (decomp / "group_averages").mkdir()
    (decomp / "group_averages" / "coords").write_text("x")
    _write_cifti_components(comp_dir)

    args = vars(
        nfact_stats_modules().parse_args(
            [
                "interp",
                "-n",
                str(decomp),
                "-d",
                "3",
                "-o",
                str(tmp_path),
                "-a",
                "nmf",
                "-A",
                "atlas.dlabel.nii",
                "--atlas_surfaces",
                "L.surf.gii",
                "R.surf.gii",
            ]
        )
    )
    assert args["atlas"] == ["atlas.dlabel.nii"]
    assert args["atlas_surfaces"] == ["L.surf.gii", "R.surf.gii"]
    assert args["mm_thresh"] == 0.5
    assert args["label_by"] == "cosine"
    assert "threshold" not in args
    processed = process_nfactstats_args(args)
    # a lower case --algo must still find the upper case NFACT file names
    assert processed["algo"] == "NMF"
    assert processed["group_grey"] == [str(comp_dir / "G_NMF_dim3.dscalar.nii")]
    assert processed["group_white"] == str(comp_dir / "W_NMF_dim3.nii.gz")


def _write_volume_dlabel_atlas(directory: Path) -> list:
    """
    Function to write a dlabel atlas with only a volume (no surfaces)

    Parameters
    ----------
    directory: Path
        directory to write to

    Returns
    -------
    list: list object
        list with the dlabel path
    """
    from nibabel.cifti2 import BrainModelAxis, Cifti2Header, Cifti2Image, LabelAxis

    vol = _atlas_volume()
    brain_model = BrainModelAxis.from_mask(
        np.ones(vol.shape, dtype=bool), affine=vol.affine, name="thalamus_left"
    )
    label_table = {key: (name, (0.5, 0.5, 0.5, 1.0)) for key, name in NETWORKS.items()}
    header = Cifti2Header.from_axes(
        (LabelAxis(["networks"], [label_table]), brain_model)
    )
    path = directory / "atlas_volume.dlabel.nii"
    data = vol.get_fdata().reshape(1, -1).astype(np.float32)
    nb.save(Cifti2Image(data, header), str(path))
    return [str(path)]


def _freesurfer_named_atlas(directory: Path, gifti_atlas: dict) -> dict:
    """
    Function to copy the L/R label.gii atlas to
    FreeSurfer style lh./rh. names

    Parameters
    ----------
    directory: Path
        directory to write to
    gifti_atlas: dict
        output of _write_gifti_nifti_atlas

    Returns
    -------
    dict: dictionary
        atlas file list and labels csv path
    """
    paths = []
    for source, hemi in zip(gifti_atlas["atlas"][:2], ("lh", "rh")):
        target = directory / f"{hemi}.networks.label.gii"
        target.write_bytes(Path(source).read_bytes())
        paths.append(str(target))
    return {"atlas": paths, "labels": gifti_atlas["labels"]}


# comp 2 is the 10 left NetA vertices. Whether it has signal in the
# scored parts depends on which parts the atlas and components share.
COVERAGE_CASES = {
    "surface comps, surface atlas": ("surf", "surf", True),
    "volume comps, volume atlas": ("vol", "vol", False),
    "surface+volume comps, surface atlas": ("surf_vol", "surf", True),
    "surface+volume comps, volume atlas": ("surf_vol", "vol", False),
    "cifti comps, surface atlas": ("cifti", "surf", True),
    "cifti comps, volume-only dlabel": ("cifti", "vol_dlabel", False),
    "volume comps, volume-only dlabel": ("vol", "vol_dlabel", False),
    "left comps, L/R atlas": ("left", "surf", True),
    "L/R comps, left atlas": ("surf", "left", True),
    "surface comps, lh/rh named atlas": ("surf", "lh_rh", True),
}


@pytest.mark.parametrize("case", list(COVERAGE_CASES))
def test_interp_surface_or_volume_only(tmp_path: Path, case: str) -> None:
    """
    Function to test interp when the components and/or atlas only have
    surfaces, only have a volume or only one hemisphere: only the parts
    both cover are scored.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.
    case: str
        key of COVERAGE_CASES

    Returns
    -------
    None
    """
    comp_type, atlas_type, comp2_scored = COVERAGE_CASES[case]
    comp_dir = tmp_path / "components"
    comp_dir.mkdir()
    gifti_nifti = _write_gifti_nifti_components(comp_dir)
    group_grey = {
        "surf": gifti_nifti[:2],
        "vol": gifti_nifti[2:],
        "surf_vol": gifti_nifti,
        "left": gifti_nifti[:1],
        "cifti": None,
    }[comp_type]
    if comp_type == "cifti":
        cifti_dir = tmp_path / "cifti"
        cifti_dir.mkdir()
        group_grey = _write_cifti_components(cifti_dir)

    gifti_atlas = _write_gifti_nifti_atlas(tmp_path)
    atlas = {
        "surf": {"atlas": gifti_atlas["atlas"][:2], "labels": gifti_atlas["labels"]},
        "vol": {"atlas": gifti_atlas["atlas"][2:], "labels": gifti_atlas["labels"]},
        "left": {"atlas": gifti_atlas["atlas"][:1], "labels": gifti_atlas["labels"]},
        "vol_dlabel": {"atlas": _write_volume_dlabel_atlas(tmp_path), "labels": None},
        "lh_rh": _freesurfer_named_atlas(tmp_path, gifti_atlas),
    }[atlas_type]

    interp_main(
        {
            "group_grey": group_grey,
            "stats_dir": str(tmp_path),
            "algo": "NMF",
            "dim": "3",
            "name": "test",
            **atlas,
            **_surfaces(tmp_path),
        }
    )
    definitions = pd.read_csv(tmp_path / "G_test_NMF_dim3_definitions.csv")
    contained = _containment(tmp_path / "G_test_NMF_dim3_composition.csv")
    assert list(definitions.columns) == DEFINITION_COLUMNS + ["NetA", "NetB"]
    assert definitions.loc[0, "network"] == "NetA"
    assert contained.loc[0, "NetA"] > 0.95
    assert contained.loc[0, "NetB"] < 0.05
    if comp_type != "left" and atlas_type != "left":
        assert definitions.loc[1, "network"] == "NetB"
        assert contained.loc[1, "NetB"] > 0.95
    if comp2_scored:
        assert definitions.loc[2, "network"] == "NetA"
        assert contained.loc[2, "NetA"] > 0.95
    else:
        # comp 2 has only background in the scored parts, so it is
        # not confidently in NetA (NetA is half of the volume)
        assert not contained.loc[2, "NetA"] >= 0.9


def test_interp_exits_when_atlas_covers_nothing(tmp_path: Path) -> None:
    """
    Function to test a volume atlas with surface only
    components exits with a clear error.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    comp_dir = tmp_path / "components"
    comp_dir.mkdir()
    gifti_atlas = _write_gifti_nifti_atlas(tmp_path)
    with pytest.raises(SystemExit):
        interp_main(
            {
                "group_grey": _write_gifti_nifti_components(comp_dir)[:2],
                "stats_dir": str(tmp_path),
                "algo": "NMF",
                "dim": "3",
                "name": "test",
                "atlas": gifti_atlas["atlas"][2:],
                "labels": gifti_atlas["labels"],
            }
        )


# White matter: components on a 4 x 4 x 4 grid with a flipped x axis
# (as NFACT tract space), atlases on a 2x finer grid in the same space.
WM_AFFINE = np.array([[-2.0, 0, 0, 6], [0, 2.0, 0, 0], [0, 0, 2.0, 0], [0, 0, 0, 1]])
ATLAS_AFFINE = np.array(
    [[-1.0, 0, 0, 6.5], [0, 1.0, 0, -0.5], [0, 0, 1.0, -0.5], [0, 0, 0, 1]]
)


def _write_wm_components(directory: Path) -> str:
    """
    Function to write white matter components: comp 0 is a corner
    of the first two x slices (tract A), comp 1 of the last two
    (tract B) and comp 2 of a single slice of tract A (signal 5 to 8, background
    0.001 to 0.2). One corner voxel is outside the tract space (zero
    in every component).

    Parameters
    ----------
    directory: Path
        directory to write to

    Returns
    -------
    str: string
        path to W components
    """
    rng = np.random.default_rng(2)
    signal = np.zeros(VOL_SHAPE + (N_COMPS,), dtype=bool)
    signal[:2, :2, :2, 0] = True
    signal[2:, :2, :2, 1] = True
    signal[0, :2, :2, 2] = True
    comps = np.where(
        signal,
        rng.uniform(5.0, 8.0, signal.shape),
        rng.uniform(0.001, 0.2, signal.shape),
    )
    comps[3, 3, 3, :] = 0.0
    path = directory / "W_NMF_dim3.nii.gz"
    nb.save(nb.Nifti1Image(comps, WM_AFFINE), str(path))
    return str(path)


def _fine_tract_masks() -> tuple:
    """
    Function to make tract A (first half of x) and
    tract B (second half of x) on the 8 x 8 x 8 atlas grid

    Parameters
    ----------
    None

    Returns
    -------
    tuple: tuple
        boolean arrays for tract A and tract B
    """
    tract_a = np.zeros((8, 8, 8), dtype=bool)
    tract_a[:4] = True
    return tract_a, ~tract_a


def _write_fsl_xml(path: Path, atlas_type: str, labels: dict) -> str:
    """
    Function to write an FSL atlas xml

    Parameters
    ----------
    path: Path
        file to write
    atlas_type: str
        Label or Probabilistic
    labels: dict
        index to name

    Returns
    -------
    str: string
        path to xml
    """
    rows = "\n".join(
        f'<label index="{idx}" x="0" y="0" z="0">{name}</label>'
        for idx, name in labels.items()
    )
    path.write_text(
        '<?xml version="1.0" encoding="ISO-8859-1"?>\n<atlas version="1.0">\n'
        f"<header><name>test</name><type>{atlas_type}</type></header>\n"
        f"<data>\n{rows}\n</data>\n</atlas>\n"
    )
    return str(path)


def test_read_fsl_atlas_xml(tmp_path: Path) -> None:
    """
    Function to test reading label names from an FSL atlas xml.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    from NFACT.stats.interp import read_label_file

    xml = _write_fsl_xml(
        tmp_path / "atlas.xml", "Label", {0: "Unclassified", 1: " Tract A "}
    )
    assert read_label_file(xml) == {0: "Unclassified", 1: "Tract A"}


@pytest.mark.parametrize("atlas_kind", ["label", "prob_percent", "prob_proportion"])
def test_interp_white_matter(tmp_path: Path, atlas_kind: str) -> None:
    """
    Function to test white matter definitions with a label atlas and
    probabilistic atlases (percent and 0-1 proportion), resampled from a
    finer grid onto the components' flipped-x grid.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.
    atlas_kind: str
        label, prob_percent or prob_proportion

    Returns
    -------
    None
    """
    tract_a, tract_b = _fine_tract_masks()
    if atlas_kind == "label":
        data = np.where(tract_a, 1, 2).astype(np.int32)
        xml = _write_fsl_xml(
            tmp_path / "wm.xml",
            "Label",
            {0: "Unclassified", 1: "Tract A", 2: "Tract B"},
        )
    else:
        # Tract B also overlaps half of tract A at 20%, below the 25% threshold
        prob = np.stack([tract_a * 90.0, tract_b * 90.0], axis=-1)
        prob[:2, ..., 1] = 20.0
        if atlas_kind == "prob_proportion":
            prob = prob / 100.0
        data = prob.astype(np.float32)
        xml = _write_fsl_xml(
            tmp_path / "wm.xml", "Probabilistic", {0: "Tract A", 1: "Tract B"}
        )
    atlas_path = tmp_path / "wm_atlas.nii.gz"
    nb.save(nb.Nifti1Image(data, ATLAS_AFFINE), str(atlas_path))

    interp_main(
        {
            "group_white": _write_wm_components(tmp_path),
            "stats_dir": str(tmp_path),
            "algo": "nmf",
            "dim": "3",
            "wm_atlas": str(atlas_path),
            "wm_labels": xml,
            "wm_prob_threshold": 25,
            "wm_name": "tracts",
        }
    )
    definitions = pd.read_csv(tmp_path / "W_tracts_NMF_dim3_definitions.csv")
    assert list(definitions.columns) == DEFINITION_COLUMNS + ["Tract A", "Tract B"]
    assert list(definitions["network"]) == ["Tract A", "Tract B", "Tract A"]
    contained = _containment(tmp_path / "W_tracts_NMF_dim3_composition.csv")
    assert contained.loc[0, "Tract A"] > 0.95
    assert contained.loc[1, "Tract B"] > 0.95
    assert contained.loc[2, "Tract A"] > 0.95
    assert contained.loc[0, "Tract B"] < 0.05
    # comp 0 is 8 of the 32 tract A voxels, comp 2 is 4
    assert definitions.loc[0, "coverage"] == pytest.approx(0.25, abs=0.05)
    assert definitions.loc[2, "coverage"] == pytest.approx(0.125, abs=0.05)
    assert definitions.loc[1, "active_elements"] == 8
    assert (tmp_path / "mixture_model" / "W_probmap_NMF_dim3.nii.gz").exists()
    assert not (tmp_path / "G_atlas_NMF_dim3_definitions.csv").exists()


def test_interp_grey_and_white_matter_together(tmp_path: Path) -> None:
    """
    Function to test interp writes both G_ and W_ definitions
    when given grey and white matter atlases, and exits with neither.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    comp_dir = tmp_path / "components"
    comp_dir.mkdir()
    tract_a, _ = _fine_tract_masks()
    wm_atlas = tmp_path / "wm_atlas.nii.gz"
    nb.save(
        nb.Nifti1Image(np.where(tract_a, 1, 2).astype(np.int32), ATLAS_AFFINE),
        str(wm_atlas),
    )
    gifti_atlas = _write_gifti_nifti_atlas(tmp_path)
    args = {
        "group_grey": _write_gifti_nifti_components(comp_dir),
        "group_white": _write_wm_components(tmp_path),
        "stats_dir": str(tmp_path),
        "algo": "NMF",
        "dim": "3",
        "name": "cole",
        **gifti_atlas,
        **_surfaces(tmp_path),
        "wm_atlas": str(wm_atlas),
        "wm_name": "jhu",
    }
    interp_main(args)
    grey = pd.read_csv(tmp_path / "G_cole_NMF_dim3_definitions.csv")
    white = pd.read_csv(tmp_path / "W_jhu_NMF_dim3_definitions.csv")
    assert list(grey["network"]) == ["NetA", "NetB", "NetA"]
    # no names given, so white matter networks are named by label value
    assert list(white["network"].astype(str)) == ["1", "2", "1"]

    with pytest.raises(SystemExit):
        interp_main({**args, "atlas": None, "wm_atlas": None})
