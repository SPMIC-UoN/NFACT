"""
Unit tests for how nfact_pp names seeds.
"""

import os
from pathlib import Path
import pytest
from NFACT.preprocess.nfactpp import check_same_file_names, process_surface


@pytest.mark.parametrize(
    "seeds, expected",
    [
        (
            [
                "100.L.white.32k_fs_LR.surf.gii",
                "100.R.white.32k_fs_LR.surf.gii",
                "CIFTI_STRUCTURE_THALAMUS_LEFT.nii.gz",
            ],
            [
                "left_seed_surf.asc",
                "right_seed_surf.asc",
                "CIFTI_STRUCTURE_THALAMUS_LEFT.nii.gz",
            ],
        ),
        (
            ["100.L.white.surf.gii", "100.R.white.surf.gii", "thal.L.nii.gz"],
            ["left_seed_surf.asc", "right_seed_surf.asc", "thal.L.nii.gz"],
        ),
        (
            ["100.L.white.surf.gii", "100.L.hipp.surf.gii"],
            ["100.L.white_surf.asc", "100.L.hipp_surf.asc"],
        ),
    ],
)
def test_process_surface_seed_names(
    monkeypatch: pytest.MonkeyPatch, seeds: list, expected: list
) -> None:
    """
    Function to test every seed is in seeds.txt under its own name, and
    surfaces are converted to the file named there.

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        Pytest monkeypatch fixture.
    seeds: list
        seed file names
    expected: list
        file names expected in seeds.txt

    Returns
    -------
    None
    """
    converted = []
    monkeypatch.setattr(
        "NFACT.preprocess.nfactpp.seeds_to_ascii",
        lambda surface, roi, output: converted.append(f"{output}.asc"),
    )
    seed_paths = [f"/out/files/{seed}" for seed in seeds]
    seed_text = process_surface("/out", seed_paths, seed_paths).split("\n")
    assert [os.path.basename(path) for path in seed_text] == expected
    assert converted == [path for path in seed_text if path.endswith(".asc")]


def test_check_same_file_names(tmp_path: Path) -> None:
    """
    Function to test different files with the same name stop nfact_pp, but
    the same file given twice, or identical copies, do not.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    paths = {}
    for folder, content in (("left", "a"), ("right", "b"), ("copy", "a")):
        (tmp_path / folder).mkdir()
        path = tmp_path / folder / "white.surf.gii"
        path.write_text(content)
        paths[folder] = str(path)
    check_same_file_names([paths["left"], paths["left"], paths["copy"]], "seeds")
    with pytest.raises(SystemExit) as exit_error:
        check_same_file_names([paths["left"], paths["right"]], "seeds")
    assert exit_error.value.code == 1
