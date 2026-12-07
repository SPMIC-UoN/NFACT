"""
Unit tests for NFACT statistics, component loadings, and statsmap modules.
"""

from pathlib import Path
import nibabel as nb
import numpy as np
import pandas as pd
import pytest
from NFACT.stats.nfactstats import (
    process_nfactstats_args,
)
from NFACT.stats.stats_args import (
    invalid_options,
    valid_options,
)
from NFACT.stats.stats_component_loadings import (
    Component_loading,
    save_components,
)
from NFACT.stats.statsmap import (
    create_vol_map,
    get_subjects,
    get_variance_maps,
    merge_components,
    merge_volumes,
    normalization,
    statsmap_main,
    sub_variance,
    subject_variability_map,
)


def test_stats_options_validation() -> None:
    """
    Function to test valid_options and invalid_options exit behavior.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    allowed_options = valid_options()
    assert "loadings" in allowed_options
    assert "statsmap" in allowed_options

    with pytest.raises(SystemExit) as exit_invalid:
        invalid_options("unknown_cmd", allowed_options)
    assert exit_invalid.value.code == 1


def test_stats_component_loadings_run(tmp_path: Path) -> None:
    """
    Function to test Component_loading correlation computation against group components.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    group_folder = tmp_path / "group_comps"
    group_folder.mkdir()

    number_components = 2
    affine_matrix = np.eye(4)

    group_wm_data = np.zeros((10, 10, 10, number_components), dtype=np.float32)
    group_wm_data[2:6, 2:6, 2:6, 0] = 1.0
    group_wm_data[2:6, 2:6, 2:6, 1] = 2.0
    group_wm_file = group_folder / "W_NMF_dim2.nii.gz"
    nb.save(nb.Nifti1Image(group_wm_data, affine_matrix), str(group_wm_file))

    group_gm_data = np.zeros((10, 10, 10, number_components), dtype=np.float32)
    group_gm_data[2:6, 2:6, 2:6, 0] = 3.0
    group_gm_data[2:6, 2:6, 2:6, 1] = 4.0
    group_gm_file = group_folder / "G_NMF_dim2.nii.gz"
    nb.save(nb.Nifti1Image(group_gm_data, affine_matrix), str(group_gm_file))

    subject_paths_dir = tmp_path / "subjects_dr"
    subject_paths_dir.mkdir()
    sub_wm_file = subject_paths_dir / "W_sub_01_dim2.nii.gz"
    sub_gm_file = subject_paths_dir / "G_sub_01_dim2.nii.gz"
    nb.save(nb.Nifti1Image(group_wm_data, affine_matrix), str(sub_wm_file))
    nb.save(nb.Nifti1Image(group_gm_data, affine_matrix), str(sub_gm_file))

    loading_calculator = Component_loading(
        white_group_component_path=str(group_wm_file),
        grey_group_component_path=[str(group_gm_file)],
        dim="2",
        threshold=0,
    )

    results = loading_calculator.run([str(subject_paths_dir / "sub_01")])
    assert "white_correlations" in results
    assert "grey_correlations" in results
    assert results["white_correlations"].shape == (1, number_components)
    assert np.allclose(results["white_correlations"][0], 1.0, atol=1e-2)
    assert np.allclose(results["grey_correlations"][0], 1.0, atol=1e-2)


def test_component_loadings_threshold_and_multiple_grey_files(tmp_path: Path) -> None:
    """
    Function to test component loadings with thresholding at a low dim and
    grey matter split over several files (L/R surfaces and a volume)
    given in a different order for the group and subjects.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    from NFACT.base.matrix_handling import threshold_columns

    rng = np.random.default_rng(0)
    n_comps = 3
    group_dir = tmp_path / "group"
    dr_dir = tmp_path / "dr"
    group_dir.mkdir()
    dr_dir.mkdir()

    white = np.zeros((8, 8, 8, n_comps))
    white[2:6, 2:6, 2:6] = rng.gamma(1.0, 1.0, (4, 4, 4, n_comps))
    left = rng.gamma(1.0, 1.0, (200, n_comps))
    right = rng.gamma(1.0, 1.0, (200, n_comps)) * 5
    thalamus = np.zeros((8, 8, 8, n_comps))
    thalamus[1:4, 1:4, 1:4] = rng.gamma(1.0, 1.0, (3, 3, 3, n_comps))

    def write(directory: Path, prefix: str) -> list:
        nb.save(
            nb.Nifti1Image(white, np.eye(4)),
            str(directory / f"W_{prefix}_dim{n_comps}.nii.gz"),
        )
        grey_files = []
        for seed, data in (("left_seed", left), ("right_seed", right)):
            path = directory / f"G_{prefix}_dim{n_comps}_{seed}.func.gii"
            darrays = [
                nb.gifti.GiftiDataArray(np.asarray(col, dtype=np.float32))
                for col in data.T
            ]
            nb.GiftiImage(darrays=darrays).to_filename(str(path))
            grey_files.append(str(path))
        path = directory / f"G_{prefix}_dim{n_comps}_thalamus.nii.gz"
        nb.save(nb.Nifti1Image(thalamus, np.eye(4)), str(path))
        grey_files.append(str(path))
        return grey_files

    group_grey = write(group_dir, "NMF")
    write(dr_dir, "sub-01")
    # files from another dim must not be picked up for the subject
    nb.save(
        nb.Nifti1Image(white[..., :1] * 0, np.eye(4)),
        str(dr_dir / "W_sub-01_dim30.nii.gz"),
    )

    loadings = Component_loading(
        white_group_component_path=str(group_dir / f"W_NMF_dim{n_comps}.nii.gz"),
        grey_group_component_path=group_grey[::-1],
        dim=str(n_comps),
        threshold=2,
    ).run([str(dr_dir / "sub-01")])

    # Subject == group, so every component should load at 1, provided the
    # grey files are stacked in the same order and thresholding keeps
    # voxels in every component.
    assert np.allclose(loadings["white_correlations"], 1.0)
    assert np.allclose(loadings["grey_correlations"], 1.0)

    # Thresholding is per component (column), within non-zero voxels
    flat_white = white.reshape(-1, n_comps)
    thresholded = threshold_columns(flat_white, 2)
    in_mask = flat_white.any(axis=1)
    for comp in range(n_comps):
        values = flat_white[in_mask, comp]
        cut_off = values.mean() + 2 * values.std()
        kept = thresholded[:, comp] != 0
        assert kept.any()
        assert np.all(flat_white[kept, comp] >= cut_off)
        assert np.all(flat_white[in_mask & ~kept, comp] < cut_off)
    assert np.array_equal(threshold_columns(flat_white, 0), flat_white)


def test_save_components_csv_and_npy(tmp_path: Path) -> None:
    """
    Function to test save_components writing .csv and .npy outputs.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    matrix_data = np.array([[0.95, 0.88], [0.72, 0.65]], dtype=np.float32)
    subject_names = ["/data/sub_01", "/data/sub_02"]

    save_components(
        matrix_data,
        "W_loadings",
        str(tmp_path),
        subject_names,
        no_csv=False,
    )
    csv_file = tmp_path / "W_loadings.csv"
    assert csv_file.exists()
    loaded_dataframe = pd.read_csv(csv_file)
    assert list(loaded_dataframe.columns) == ["subject", "comp_0", "comp_1"]
    assert len(loaded_dataframe) == 2

    save_components(
        matrix_data,
        "W_loadings_raw",
        str(tmp_path),
        subject_names,
        no_csv=True,
    )
    npy_file = tmp_path / "W_loadings_raw.npy"
    assert npy_file.exists()
    loaded_numpy = np.load(str(npy_file))
    assert np.allclose(loaded_numpy, matrix_data)


def test_statsmap_normalization_min_max() -> None:
    """
    Function to test statsmap min-max normalization behavior on non-zero arrays.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    constant_data = np.array([0.0, 3.0, 3.0, 0.0], dtype=np.float64)
    normalized_constant = normalization(constant_data)
    assert normalized_constant[0] == 0.0
    assert normalized_constant[1] == 1.0
    assert normalized_constant[2] == 1.0
    assert normalized_constant[3] == 0.0

    varied_data = np.array([0.0, 2.0, 4.0, 6.0], dtype=np.float64)
    normalized_varied = normalization(varied_data)
    assert normalized_varied[0] == 0.0
    assert normalized_varied[1] == 0.0
    assert normalized_varied[2] == 0.5
    assert normalized_varied[3] == 1.0


def test_subject_variability_and_variance_maps() -> None:
    """
    Function to test subject_variability_map and get_variance_maps stacking.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    group_components = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    subject_components = np.array([15.0, 25.0, 35.0], dtype=np.float64)
    variability = subject_variability_map(group_components, subject_components)
    expected_mean = np.mean(group_components)
    expected_std = np.std(group_components)
    expected_variability = (subject_components - expected_mean) / expected_std
    assert np.allclose(variability, expected_variability)

    group_map = np.ones((4, 4, 4), dtype=np.float64)
    subject_volume = np.stack([group_map * 1.5, group_map * 2.0], axis=3)
    variance_volumes = get_variance_maps(group_map, subject_volume)
    assert variance_volumes.shape == (4, 4, 4, 2)

    group_surface = np.ones(50, dtype=np.float64)
    subject_surface = np.stack([group_surface * 1.5, group_surface * 2.0], axis=1)
    variance_surfaces = get_variance_maps(group_surface, subject_surface)
    assert variance_surfaces.shape == (50, 2)

    direct_sub_variance = sub_variance(group_surface, subject_surface[:, 0])
    assert direct_sub_variance.shape == (50,)


def test_merge_components_and_create_vol_map(tmp_path: Path) -> None:
    """
    Function to test merge_components, create_vol_map, and merge_volumes.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    volume_4d = np.ones((5, 5, 5, 3), dtype=np.float32)
    merged_vol = merge_components(volume_4d, comp=[0, 1], threshold=0)
    assert merged_vol.shape == (5, 5, 5)

    surface_2d = np.ones((50, 3), dtype=np.float32)
    merged_surf = merge_components(surface_2d, comp=[0, 1], threshold=0)
    assert merged_surf.shape == (50,)
    assert np.allclose(merged_surf, 2.0)

    target_vol_path = tmp_path / "test_vol.nii.gz"
    nb.save(nb.Nifti1Image(volume_4d, np.eye(4)), str(target_vol_path))

    loaded_merged = create_vol_map(str(target_vol_path), comp=[0, 1], threshold=0)
    assert loaded_merged.shape == (5, 5, 5)

    merged_all_subjects = merge_volumes(
        [str(target_vol_path), str(target_vol_path)],
        comp=[0, 1],
        threshold=0,
    )
    assert merged_all_subjects.shape == (5, 5, 5, 2)


def test_get_subjects_and_nfactstats_args(tmp_path: Path) -> None:
    """
    Function to test get_subjects discovery and process_nfactstats_args validation.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    study_folder = tmp_path / "study_stats"
    study_folder.mkdir()
    for name in (
        "W_sub01_dim5.nii.gz",
        "W_sub01_dim50.nii.gz",
        "W_sub01_norm_dim5.nii.gz",
        "W_sub010_dim5.nii.gz",
        "W_sub02_dim5.nii.gz",
    ):
        (study_folder / name).write_text("w")

    discovered = get_subjects(
        [f"{study_folder}/sub01", f"{study_folder}/sub02"], "W", dim=5
    )
    # dim5 must not pick up dim50, sub01 must not pick up sub010,
    # and normalised output is ignored
    assert discovered == [
        [str(study_folder / "W_sub01_dim5.nii.gz")],
        [str(study_folder / "W_sub02_dim5.nii.gz")],
    ]
    with pytest.raises(SystemExit):
        get_subjects([f"{study_folder}/sub03"], "W", dim=5)

    incomplete_args = {
        "list_of_subjects": None,
        "nfact_folder": None,
        "outdir": str(tmp_path),
        "algo": "NMF",
    }
    with pytest.raises(SystemExit) as exit_missing_args:
        process_nfactstats_args(incomplete_args)
    assert exit_missing_args.value.code == 1


def test_merge_components_thresholds_within_mask() -> None:
    """
    Function to test that merge_components thresholds each component
    (using only non-zero elements) before summing, for volumes and surfaces.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    # 2 components over 4 in-mask voxels, rest of the volume is background
    volume = np.zeros((6, 6, 6, 2))
    in_mask = (slice(0, 1), slice(0, 1), slice(0, 4))
    volume[in_mask + (0,)] = [1.0, 1.0, 1.0, 10.0]
    volume[in_mask + (1,)] = [2.0, 2.0, 2.0, 2.0]
    merged = merge_components(volume, comp=[0, 1], threshold=1)

    # comp 0: mean 3.25, std ~3.9 -> only the 10 survives.
    # comp 1: constant, threshold == 2 so nothing is below it.
    assert np.allclose(merged[0, 0, :4], [2.0, 2.0, 2.0, 12.0])
    assert merged.sum() == pytest.approx(18.0)
    # original data must not be modified
    assert volume[0, 0, 0, 0] == 1.0

    surface = volume[0, 0, :, :]
    assert np.allclose(
        merge_components(surface, comp=[0, 1], threshold=1)[:4], [2, 2, 2, 12]
    )

    with pytest.raises(SystemExit):
        merge_components(surface, comp=[0, 5], threshold=0)


N_COMPS = 3
VOL_SHAPE = (4, 4, 4)
N_VERTS = 20


def _components(seed: int, shape: tuple) -> np.ndarray:
    """
    Function to make positive random components with
    the component axis last.

    Parameters
    ----------
    seed: int
        random seed
    shape: tuple
        shape without the component axis

    Returns
    -------
    np.ndarray: array
        random components
    """
    return np.random.default_rng(seed).uniform(0.5, 1.5, shape + (N_COMPS,))


def _save_gifti(data: np.ndarray, path: Path) -> None:
    """
    Function to save (vertices, comp) data as a func.gii

    Parameters
    ----------
    data: np.ndarray
        data to save
    path: Path
        file to save to

    Returns
    -------
    None
    """
    darrays = [
        nb.gifti.GiftiDataArray(np.asarray(col, dtype=np.float32), intent=2001)
        for col in data.T
    ]
    nb.GiftiImage(darrays=darrays).to_filename(str(path))


def _cifti_brain_model() -> object:
    """
    Function to make a small brain model axis
    of two cortices and a subcortical volume

    Parameters
    ----------
    None

    Returns
    -------
    BrainModelAxis
        brain model axis
    """
    from nibabel.cifti2 import BrainModelAxis

    vol_mask = np.zeros(VOL_SHAPE, dtype=bool)
    vol_mask[1:3, 1:3, 1:3] = True
    return (
        BrainModelAxis.from_mask(np.ones(N_VERTS, dtype=bool), name="CortexLeft")
        + BrainModelAxis.from_mask(np.ones(N_VERTS, dtype=bool), name="CortexRight")
        + BrainModelAxis.from_mask(vol_mask, affine=np.eye(4), name="thalamus_left")
    )


def _save_cifti(data: np.ndarray, path: Path) -> None:
    """
    Function to save (grayordinates, comp) data as a dscalar

    Parameters
    ----------
    data: np.ndarray
        data to save
    path: Path
        file to save to

    Returns
    -------
    None
    """
    from nibabel.cifti2 import Cifti2Header, Cifti2Image, ScalarAxis

    scalar = ScalarAxis([f"comp_{idx}" for idx in range(N_COMPS)])
    header = Cifti2Header.from_axes((scalar, _cifti_brain_model()))
    nb.save(Cifti2Image(data.T.astype(np.float32), header), str(path))


def _write_grey(directory: Path, prefix: str, grey_type: str, seed: int) -> dict:
    """
    Function to write one set of grey matter components

    Parameters
    ----------
    directory: Path
        directory to write to
    prefix: str
        i.e G_NMF_dim3 or G_sub-01_dim3
    grey_type: str
        cifti, gifti or nifti
    seed: int
        random seed

    Returns
    -------
    dict: dictionary
        part name to data written
    """
    if grey_type == "cifti":
        n_grayordinates = len(_cifti_brain_model())
        data = _components(seed, (n_grayordinates,))
        _save_cifti(data, directory / f"{prefix}.dscalar.nii")
        return {"cifti": data}
    if grey_type == "gifti":
        left = _components(seed, (N_VERTS,))
        right = _components(seed + 100, (N_VERTS,))
        _save_gifti(left, directory / f"{prefix}_left_seed.func.gii")
        _save_gifti(right, directory / f"{prefix}_right_seed.func.gii")
        return {"left_seed": left, "right_seed": right}
    data = _components(seed, VOL_SHAPE)
    nb.save(
        nb.Nifti1Image(data, np.eye(4)), str(directory / f"{prefix}_thalamus.nii.gz")
    )
    return {"thalamus": data}


def _load_map(path: Path) -> np.ndarray:
    """
    Function to load a saved statsmap with maps as the last axis

    Parameters
    ----------
    path: Path
        path to map

    Returns
    -------
    np.ndarray: array
        map data
    """
    img = nb.load(str(path))
    if str(path).endswith(".dscalar.nii"):
        return np.asarray(img.get_fdata()).T
    if str(path).endswith(".gii"):
        return np.column_stack([darray.data for darray in img.darrays])
    return img.get_fdata()


GREY_OUTPUTS = {
    "cifti": {"cifti": "{prefix}.dscalar.nii"},
    "gifti": {
        "left_seed": "{prefix}_left_seed.func.gii",
        "right_seed": "{prefix}_right_seed.func.gii",
    },
    "nifti": {"thalamus": "{prefix}_thalamus.nii.gz"},
}


@pytest.mark.parametrize("grey_type", ["cifti", "gifti", "nifti"])
def test_statsmap_main_subjects_and_variance(tmp_path: Path, grey_type: str) -> None:
    """
    Function to test statsmap end to end for each grey matter type:
    subject level maps, variance maps and group only maps.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.
    grey_type: str
        cifti, gifti or nifti grey matter

    Returns
    -------
    None
    """
    components = [0, 2]
    group_dir = tmp_path / "decomp"
    dr_dir = tmp_path / "dr"
    stats_dir = tmp_path / "stats"
    for folder in (group_dir, dr_dir, stats_dir):
        folder.mkdir()

    group_wm = _components(0, VOL_SHAPE)
    nb.save(nb.Nifti1Image(group_wm, np.eye(4)), str(group_dir / "W_NMF_dim3.nii.gz"))
    group_gm = _write_grey(group_dir, "G_NMF_dim3", grey_type, seed=1)

    subjects = ["sub-01", "sub-02"]
    sub_wm, sub_gm = [], []
    for idx, sub in enumerate(subjects):
        wm = _components(10 + idx, VOL_SHAPE)
        nb.save(nb.Nifti1Image(wm, np.eye(4)), str(dr_dir / f"W_{sub}_dim3.nii.gz"))
        sub_wm.append(wm)
        sub_gm.append(_write_grey(dr_dir, f"G_{sub}_dim3", grey_type, seed=20 + idx))

    args = {
        "group_white": str(group_dir / "W_NMF_dim3.nii.gz"),
        "group_grey": sorted(str(path) for path in group_dir.glob("G_*")),
        "dr_output": [str(dr_dir / sub) for sub in subjects],
        "dim": 3,
        "components": components,
        "threshold": 0,
        "map_name": "net",
        "group-only": False,
        "skip": False,
        "stats_dir": str(stats_dir),
    }
    statsmap_main(args)

    # White matter: 4D, one merged map per subject
    w_map = _load_map(stats_dir / "W_net.nii.gz")
    expected_w = np.stack([wm[..., components].sum(-1) for wm in sub_wm], axis=-1)
    assert np.allclose(w_map, expected_w)
    assert _load_map(stats_dir / "variance_W_net.nii.gz").shape == expected_w.shape

    # Grey matter: same format as the input, one map per subject
    for part, pattern in GREY_OUTPUTS[grey_type].items():
        g_map = _load_map(stats_dir / pattern.format(prefix="G_net"))
        expected_g = np.stack(
            [gm[part][..., components].sum(-1) for gm in sub_gm], axis=-1
        )
        assert np.allclose(g_map, expected_g, atol=1e-5)

        variance = _load_map(stats_dir / pattern.format(prefix="variance_G_net"))
        group_merged = group_gm[part][..., components].sum(-1)
        expected_variance = np.stack(
            [
                sub_variance(group_merged, expected_g[..., sub])
                for sub in range(len(subjects))
            ],
            axis=-1,
        )
        assert np.allclose(variance, expected_variance, atol=1e-5)

    # Group only: single map from the group components
    group_stats = tmp_path / "group_stats"
    group_stats.mkdir()
    statsmap_main(
        {**args, "group-only": True, "dr_output": None, "stats_dir": str(group_stats)}
    )
    assert np.allclose(
        _load_map(group_stats / "W_net.nii.gz")[..., 0],
        group_wm[..., components].sum(-1),
    )
    for part, pattern in GREY_OUTPUTS[grey_type].items():
        assert np.allclose(
            _load_map(group_stats / pattern.format(prefix="G_net"))[..., 0],
            group_gm[part][..., components].sum(-1),
            atol=1e-5,
        )
    assert not list(group_stats.glob("variance_*"))
