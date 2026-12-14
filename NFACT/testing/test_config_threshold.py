"""
Tests for nfact_config -t/--threshold, which saves thresholded
copies of nfact_decomp and nfact_dr component maps.
"""

import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from NFACT.base.imagehandling import save_grey_matter_components, save_white_matter
from NFACT.base.matrix_handling import thresholding_components
from NFACT.config import __main__ as config_main_module
from NFACT.config.nfact_config_functions import check_arguments
from NFACT.config.threshold_maps import (
    find_stage_folders,
    grey_files_for,
    threshold_label,
    threshold_nfact_maps,
)

DIM = 4
SEED_SHAPE = (8, 8, 8)


def file_hash(path: str) -> str:
    """
    Function to hash a file's contents.

    Parameters
    ----------
    path: str
        file path

    Returns
    -------
    str: string
        sha256 hex digest
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_log(logs_dir: Path, name: str, arguments: dict) -> None:
    """
    Function to write a log with an Input arguments
    block, as NFACT does.

    Parameters
    ----------
    logs_dir: Path
        logs folder
    name: str
        log file name
    arguments: dict
        arguments to log

    Returns
    -------
    None
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / name).write_text(
        "NFACT log\nInput arguments: "
        + json.dumps(arguments, indent=4)
        + "\nDECOMPOSING MATRIX\n"
    )


def volume_seed_study(root: Path) -> dict:
    """
    Function to make group averages for two volume seeds.

    Parameters
    ----------
    root: Path
        folder to write to

    Returns
    -------
    dict: dictionary
        seeds, rois, group averages folder and sizes
    """
    group_averages = root / "nfact_decomp" / "group_averages"
    group_averages.mkdir(parents=True)
    seeds = []
    coords = []
    for seed_index, (name, corner) in enumerate((("a_seed", 0), ("b_seed", 4))):
        seed_volume = np.zeros(SEED_SHAPE, dtype=np.float32)
        seed_volume[corner : corner + 3, corner : corner + 3, 1:4] = 1
        seed_path = root / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(seed_volume, np.eye(4)), str(seed_path))
        seeds.append(str(seed_path))
        for voxel in np.argwhere(seed_volume > 0):
            coords.append([*voxel, seed_index, len(coords)])
    np.savetxt(group_averages / "coords_for_fdt_matrix2", np.array(coords), fmt="%d")

    lookup = np.zeros(SEED_SHAPE, dtype=np.int32)
    tract_coords = []
    for voxel in np.argwhere(np.ones(SEED_SHAPE, dtype=bool))[::3]:
        tract_coords.append(voxel)
        lookup[tuple(voxel)] = len(tract_coords)
    nib.save(
        nib.Nifti1Image(lookup, np.eye(4)),
        str(group_averages / "lookup_tractspace_fdt_matrix2.nii.gz"),
    )
    np.savetxt(
        group_averages / "tract_space_coords_for_fdt_matrix2",
        np.array(tract_coords),
        fmt="%d",
    )
    return {
        "seeds": seeds,
        "roi": False,
        "group_averages": str(group_averages),
        "n_seed": len(coords),
        "n_tract": len(tract_coords),
    }


def random_components(study: dict, seed: int) -> dict:
    """
    Function to make sparse, skewed random components
    like NMF maps.

    Parameters
    ----------
    study: dict
        study description
    seed: int
        random seed

    Returns
    -------
    dict: dictionary
        grey and white components
    """
    rng = np.random.default_rng(seed)

    def sparse(shape: tuple) -> np.ndarray:
        values = rng.exponential(size=shape).astype(np.float32)
        values[rng.random(shape) < 0.4] = 0
        return values

    return {
        "white_components": sparse((DIM, study["n_tract"])),
        "grey_components": sparse((study["n_seed"], DIM)),
    }


def save_maps(components: dict, study: dict, folder: str, name: str) -> None:
    """
    Function to save maps as nfact_decomp/nfact_dr do.

    Parameters
    ----------
    components: dict
        grey and white components
    study: dict
        study description
    folder: str
        folder to save to
    name: str
        name in the file names

    Returns
    -------
    None
    """
    os.makedirs(folder, exist_ok=True)
    group_averages = study["group_averages"]
    save_white_matter(
        components["white_components"],
        os.path.join(group_averages, "lookup_tractspace_fdt_matrix2.nii.gz"),
        os.path.join(group_averages, "tract_space_coords_for_fdt_matrix2"),
        os.path.join(folder, f"W_{name}_dim{DIM}"),
    )
    save_grey_matter_components(
        components["grey_components"],
        folder,
        study["seeds"],
        "",
        DIM,
        os.path.join(group_averages, "coords_for_fdt_matrix2"),
        study["roi"],
        f"G_{name}",
        False,
    )


def reference_maps(
    components: dict, study: dict, zscore: float, folder: str, name: str
) -> None:
    """
    Function to save maps thresholded the way the
    removed nfact_decomp/nfact_dr -t option did:
    on the matrices, before saving.

    Parameters
    ----------
    components: dict
        grey and white components
    study: dict
        study description
    zscore: float
        z score
    folder: str
        folder to save to
    name: str
        name in the file names

    Returns
    -------
    None
    """
    thresholded = thresholding_components(
        zscore,
        os.path.join(study["group_averages"], "coords_for_fdt_matrix2"),
        study["seeds"],
        {key: value.copy() for key, value in components.items()},
    )
    save_maps(thresholded, study, folder, name)


def assert_same_images(reference_folder: str, new_folder: str) -> None:
    """
    Function to check two folders hold the same images.

    Parameters
    ----------
    reference_folder: str
        folder of reference images
    new_folder: str
        folder of new images

    Returns
    -------
    None
    """
    reference_files = sorted(os.listdir(reference_folder))
    assert reference_files == sorted(os.listdir(new_folder))
    for file_name in reference_files:
        reference = nib.load(os.path.join(reference_folder, file_name)).get_fdata()
        new = nib.load(os.path.join(new_folder, file_name)).get_fdata()
        np.testing.assert_allclose(new, reference, rtol=0, atol=1e-6)


def test_threshold_label() -> None:
    """
    Function to test threshold labels for file names.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    assert threshold_label(2) == "thr2"
    assert threshold_label(2.0) == "thr2"
    assert threshold_label(2.5) == "thr2p5"


def test_find_stage_folders(tmp_path: Path) -> None:
    """
    Function to test finding nfact_decomp and nfact_dr folders.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    (tmp_path / "nfact_decomp" / "components").mkdir(parents=True)
    (tmp_path / "nfact_dr").mkdir()
    both = find_stage_folders(str(tmp_path))
    assert both["nfact_decomp"] == str(tmp_path / "nfact_decomp")
    assert both["nfact_dr"] == str(tmp_path / "nfact_dr")
    assert find_stage_folders(str(tmp_path / "nfact_dr"))["nfact_decomp"] is None
    assert find_stage_folders(str(tmp_path / "nfact_decomp"))["nfact_dr"] is None
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit):
        find_stage_folders(str(tmp_path / "empty"))


def test_grey_files_for_does_not_mix_subjects(tmp_path: Path) -> None:
    """
    Function to test subject 1 does not pick up subject 10's maps.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    for name in (
        "G_1_dim4.dscalar.nii",
        "G_10_dim4.dscalar.nii",
        "G_1_dim40.dscalar.nii",
        "G_1_dim4_left_seed.func.gii",
    ):
        (tmp_path / name).write_text("")
    found = [os.path.basename(path) for path in grey_files_for(str(tmp_path), "1", 4)]
    assert found == ["G_1_dim4.dscalar.nii", "G_1_dim4_left_seed.func.gii"]


def test_threshold_matches_old_thresholding(tmp_path: Path) -> None:
    """
    Function to test thresholded copies match the removed
    -t thresholding for nfact_decomp and nfact_dr, with two
    volume seeds thresholded separately, and that the
    original maps are not changed.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    study = volume_seed_study(tmp_path)
    decomp_dir = tmp_path / "nfact_decomp"
    dr_dir = tmp_path / "nfact_dr"
    write_log(
        decomp_dir / "logs",
        "decomp_NMF_2026_01_01.log",
        {"dim": DIM, "seeds": study["seeds"], "roi": False},
    )
    write_log(
        dr_dir / "logs",
        "DR_NMF_2026_01_01.log",
        {"seeds": study["seeds"], "roi": False, "nfact_decomp_dir": str(decomp_dir)},
    )
    group = random_components(study, 0)
    save_maps(group, study, str(decomp_dir / "components" / "NMF" / "decomp"), "NMF")
    subjects = {"1": random_components(study, 1), "10": random_components(study, 2)}
    for subject, components in subjects.items():
        save_maps(components, study, str(dr_dir / "NMF"), subject)
    originals = {
        str(path): file_hash(path)
        for path in tmp_path.rglob("*.nii.gz")
        if "_dim" in path.name
    }

    written = threshold_nfact_maps(str(tmp_path), 2.5)

    assert written == [
        str(decomp_dir / "components" / "NMF" / "thresholded"),
        str(dr_dir / "NMF" / "thresholded"),
    ]
    reference = tmp_path / "reference"
    reference_maps(group, study, 2.5, str(reference / "decomp"), "NMF_thr2p5")
    for subject, components in subjects.items():
        reference_maps(
            components, study, 2.5, str(reference / "dr"), f"{subject}_thr2p5"
        )
    assert_same_images(str(reference / "decomp"), written[0])
    assert_same_images(str(reference / "dr"), written[1])
    for path, digest in originals.items():
        assert file_hash(path) == digest

    # The thresholds are per seed: each seed keeps some elements
    grey = nib.load(
        os.path.join(written[0], f"G_NMF_thr2p5_dim{DIM}_a_seed.nii.gz")
    ).get_fdata()
    assert 0 < np.count_nonzero(grey) < np.count_nonzero(group["grey_components"])


def test_threshold_surfaces_exclude_medial_wall(
    tmp_path: Path,
    synthetic_gifti_surface_and_roi: dict,
    synthetic_lookup_and_coords: dict,
) -> None:
    """
    Function to test GIFTI surface maps are thresholded per
    hemisphere over the vertices outside the medial wall,
    as the removed -t option did.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.
    synthetic_gifti_surface_and_roi: dict
        surfaces and rois (10 medial wall vertices each)
    synthetic_lookup_and_coords: dict
        lookup volume and tract coords

    Returns
    -------
    None
    """
    group_averages = tmp_path / "nfact_decomp" / "group_averages"
    group_averages.mkdir(parents=True)
    n_vertices = 40
    coords = [
        [vertex, 0, 0, hemisphere, 0]
        for hemisphere in (0, 1)
        for vertex in range(n_vertices)
    ]
    np.savetxt(group_averages / "coords_for_fdt_matrix2", np.array(coords), fmt="%d")
    for key, name in (
        ("lookup_volume", "lookup_tractspace_fdt_matrix2.nii.gz"),
        ("tract_coords", "tract_space_coords_for_fdt_matrix2"),
    ):
        (group_averages / name).write_bytes(
            Path(synthetic_lookup_and_coords[key]).read_bytes()
        )
    study = {
        "seeds": synthetic_gifti_surface_and_roi["seeds"],
        "roi": synthetic_gifti_surface_and_roi["rois"],
        "group_averages": str(group_averages),
        "n_seed": len(coords),
        "n_tract": synthetic_lookup_and_coords["num_tract_voxels"],
    }
    write_log(
        tmp_path / "nfact_decomp" / "logs",
        "decomp_NMF_2026_01_01.log",
        {"seeds": study["seeds"], "roi": study["roi"]},
    )
    group = random_components(study, 3)
    group["grey_components"][n_vertices:] *= 100
    decomp_maps = tmp_path / "nfact_decomp" / "components" / "NMF" / "decomp"
    save_maps(group, study, str(decomp_maps), "NMF")

    written = threshold_nfact_maps(str(tmp_path / "nfact_decomp"), 1)

    reference_maps(group, study, 1, str(tmp_path / "reference"), "NMF_thr1")
    for file_name in sorted(os.listdir(tmp_path / "reference")):
        reference = nib.load(str(tmp_path / "reference" / file_name))
        new = nib.load(os.path.join(written[0], file_name))
        if file_name.endswith(".func.gii"):
            reference = np.column_stack([array.data for array in reference.darrays])
            new = np.column_stack([array.data for array in new.darrays])
            # Both hemispheres keep vertices despite the 100x scale difference
            assert np.count_nonzero(new) > 0
        else:
            reference, new = reference.get_fdata(), new.get_fdata()
        np.testing.assert_allclose(new, reference, rtol=0, atol=1e-6)


def test_threshold_errors(tmp_path: Path) -> None:
    """
    Function to test bad z scores and missing logs stop the command.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    study = volume_seed_study(tmp_path)
    save_maps(
        random_components(study, 0),
        study,
        str(tmp_path / "nfact_decomp" / "components" / "NMF" / "decomp"),
        "NMF",
    )
    with pytest.raises(SystemExit):
        threshold_nfact_maps(str(tmp_path), 0)
    # No log to read the seeds from
    with pytest.raises(SystemExit):
        threshold_nfact_maps(str(tmp_path), 2)
    write_log(
        tmp_path / "nfact_decomp" / "logs",
        "decomp_NMF_2026_01_01.log",
        {"seeds": study["seeds"], "roi": False},
    )
    # A dimension that is not there
    with pytest.raises(SystemExit):
        threshold_nfact_maps(str(tmp_path), 2, dim=50)
    assert threshold_nfact_maps(str(tmp_path), 2, dim=DIM, algo="nmf")


def test_threshold_is_exclusive_with_other_modes() -> None:
    """
    Function to test -t cannot be combined with other modes.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    with pytest.raises(SystemExit):
        check_arguments(
            {
                "config": True,
                "decomp_only": False,
                "subject_list": False,
                "zip": False,
                "threshold": "/data",
            }
        )


def test_nfact_config_threshold_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """
    Function to test nfact_config -t from the command line
    with a JSON summary listing the thresholded files.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.
    monkeypatch: pytest.MonkeyPatch
        Pytest monkeypatch fixture.
    capsys: pytest.CaptureFixture
        Pytest capture fixture.

    Returns
    -------
    None
    """
    study = volume_seed_study(tmp_path)
    write_log(
        tmp_path / "nfact_decomp" / "logs",
        "decomp_NMF_2026_01_01.log",
        {"seeds": study["seeds"], "roi": False},
    )
    save_maps(
        random_components(study, 0),
        study,
        str(tmp_path / "nfact_decomp" / "components" / "NMF" / "decomp"),
        "NMF",
    )
    # --json sets NO_COLOR in os.environ; monkeypatch removes it afterwards
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(
        "sys.argv", ["nfact_config", "-t", str(tmp_path), "--zscore", "3", "--json"]
    )
    with pytest.raises(SystemExit) as exit_info:
        config_main_module.nfact_config_main()
    assert exit_info.value.code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "success"
    # The summary also lists files written in the second before the run,
    # which here includes the maps the test just saved
    thresholded = [
        os.path.basename(path)
        for path in summary["output_files"]
        if f"{os.sep}thresholded{os.sep}" in path
    ]
    assert sorted(thresholded) == [
        f"G_NMF_thr3_dim{DIM}_a_seed.nii.gz",
        f"G_NMF_thr3_dim{DIM}_b_seed.nii.gz",
        f"W_NMF_thr3_dim{DIM}.nii.gz",
    ]
