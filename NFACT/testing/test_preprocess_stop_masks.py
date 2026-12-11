"""Tests for nfact_pp stop and wtstop masks, where the seeds are the default wtstop."""

import json
from pathlib import Path

import pytest

from NFACT.gui.command_builder import build_pp_command
from NFACT.preprocess.__main__ import stop_mask_description
from NFACT.preprocess.nfactpp_functions import (
    check_stop_mask,
    seeds_as_wtstop,
    stop_masks,
)
from NFACT.preprocess.probtrackx_functions import build_probtrackx2_arguments


def make_subject(tmp_path: Path) -> dict:
    """
    Function to make a subject folder, an nfact_pp
    subject folder and a seeds.txt listing an
    .asc surface seed and a volume seed.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    dict: dictionary object
        paths to the subject, nfact_pp subject
        folder, seeds file and seeds
    """
    subject = tmp_path / "sub-01"
    subject.mkdir()
    nfactpp_subject = tmp_path / "out" / "nfact_pp" / "sub-01"
    (nfactpp_subject / "files").mkdir(parents=True)
    surface_seed = nfactpp_subject / "files" / "L_white_surf.asc"
    volume_seed = nfactpp_subject / "files" / "thalamus.nii.gz"
    surface_seed.write_text("asc")
    volume_seed.write_text("nii")
    seeds_file = nfactpp_subject / "seeds.txt"
    seeds_file.write_text(f"{surface_seed}\n{volume_seed}\n")
    return {
        "subject": subject,
        "nfactpp_subject": nfactpp_subject,
        "seeds_file": seeds_file,
        "seeds": [str(surface_seed), str(volume_seed)],
    }


def run_stop_masks(paths: dict, stop: object, file_tree: object = False) -> list:
    """
    Function to call stop_masks for the test subject.

    Parameters
    ----------
    paths: dict
        paths from make_subject
    stop: object
        value of the --stop argument
    file_tree: object
        file tree or False

    Returns
    -------
    list: list object
        probtrackx stop arguments
    """
    return stop_masks(
        {"stop": stop, "file_tree": file_tree},
        str(paths["nfactpp_subject"]),
        str(paths["subject"]),
        "sub-01",
        str(paths["seeds_file"]),
    )


def read_mask_list(paths: dict, name: str) -> list:
    """
    Function to read a written stop or wtstop list.

    Parameters
    ----------
    paths: dict
        paths from make_subject
    name: str
        stop or wtstop

    Returns
    -------
    list: list object
        mask paths
    """
    return (paths["nfactpp_subject"] / "files" / name).read_text().split()


def test_seeds_are_default_wtstop(tmp_path: Path) -> None:
    """
    By default the seeds in seeds.txt (the .asc surfaces
    for surface seeds) are the wtstop masks and there is
    no stop mask.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    paths = make_subject(tmp_path)
    ptx_arguments = run_stop_masks(paths, False)
    wtstop_file = paths["nfactpp_subject"] / "files" / "wtstop"
    assert ptx_arguments == [f"--wtstop={wtstop_file}"]
    assert read_mask_list(paths, "wtstop") == paths["seeds"]
    assert seeds_as_wtstop(str(paths["seeds_file"])) == paths["seeds"]
    assert not (paths["nfactpp_subject"] / "files" / "stop").exists()


def test_json_stop_keeps_seed_wtstop(tmp_path: Path) -> None:
    """
    A JSON with only stopping_mask adds --stop and
    keeps the seeds as wtstop.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    paths = make_subject(tmp_path)
    (paths["subject"] / "pial.L.asc").write_text("asc")
    stop_json = tmp_path / "stop.json"
    stop_json.write_text(json.dumps({"stopping_mask": ["pial.L.asc"]}))
    ptx_arguments = run_stop_masks(paths, str(stop_json))
    assert [argument.split("=")[0] for argument in ptx_arguments] == [
        "--stop",
        "--wtstop",
    ]
    assert read_mask_list(paths, "stop") == [str(paths["subject"] / "pial.L.asc")]
    assert read_mask_list(paths, "wtstop") == paths["seeds"]


def test_json_wtstop_replaces_or_disables_seeds(tmp_path: Path) -> None:
    """
    A JSON wtstop_mask replaces the seeds, and an empty
    wtstop_mask list turns wtstop off.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    paths = make_subject(tmp_path)
    (paths["subject"] / "white.L.asc").write_text("asc")
    stop_json = tmp_path / "stop.json"
    stop_json.write_text(json.dumps({"wtstop_mask": ["white.L.asc"]}))
    run_stop_masks(paths, str(stop_json))
    assert read_mask_list(paths, "wtstop") == [str(paths["subject"] / "white.L.asc")]

    (paths["nfactpp_subject"] / "files" / "wtstop").unlink()
    stop_json.write_text(json.dumps({"wtstop_mask": []}))
    assert run_stop_masks(paths, str(stop_json)) == []
    assert not (paths["nfactpp_subject"] / "files" / "wtstop").exists()


def test_json_without_mask_keys_errors(tmp_path: Path) -> None:
    """
    A JSON without stopping_mask or wtstop_mask exits.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    paths = make_subject(tmp_path)
    stop_json = tmp_path / "stop.json"
    stop_json.write_text(json.dumps({"stop": ["pial.L.asc"]}))
    with pytest.raises(SystemExit) as exit_info:
        run_stop_masks(paths, str(stop_json))
    assert exit_info.value.code == 1


def test_filetree_stop_masks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    -S with a filetree uses the tree's masks, and falls
    back to the seeds when the tree has no wtstop.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.
    monkeypatch: pytest.MonkeyPatch
        Pytest monkeypatch fixture.

    Returns
    -------
    None
    """
    import NFACT.preprocess.nfactpp_functions as nfactpp_functions

    paths = make_subject(tmp_path)
    (paths["subject"] / "pial.L.asc").write_text("asc")
    (paths["subject"] / "white.L.asc").write_text("asc")
    tree_masks = {"stopping_mask": ["pial.L.asc"], "wtstop_mask": ["white.L.asc"]}
    monkeypatch.setattr(
        nfactpp_functions,
        "get_stop_files_filestree",
        lambda files_tree, subject: dict(tree_masks),
    )
    run_stop_masks(paths, True, file_tree="tree")
    assert read_mask_list(paths, "wtstop") == [str(paths["subject"] / "white.L.asc")]

    tree_masks["wtstop_mask"] = []
    run_stop_masks(paths, True, file_tree="tree")
    assert read_mask_list(paths, "wtstop") == paths["seeds"]
    assert read_mask_list(paths, "stop") == [str(paths["subject"] / "pial.L.asc")]


@pytest.mark.parametrize(
    "mask_name", ["lh.white", "L.white.32k_fs_LR.surf.gii", "missing.nii.gz"]
)
def test_bad_masks_error(tmp_path: Path, mask_name: str) -> None:
    """
    Surface masks that are not .asc, and masks
    that do not exist, exit with an error.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.
    mask_name: str
        mask file name

    Returns
    -------
    None
    """
    mask_path = tmp_path / mask_name
    if mask_name != "missing.nii.gz":
        mask_path.write_text("surface")
    with pytest.raises(SystemExit) as exit_info:
        check_stop_mask(str(mask_path))
    assert exit_info.value.code == 1


def test_probtrackx_command_stop_default_and_no_stop(
    mock_fsldir: Path, tmp_path: Path
) -> None:
    """
    The probtrackx2 command has --wtstop by default
    and no stop arguments with --no_stop.

    Parameters
    ----------
    mock_fsldir: Path
        Path to synthetic FSLDIR.
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    paths = make_subject(tmp_path)
    bpx_folder = paths["subject"] / "bpx"
    bpx_folder.mkdir()
    (bpx_folder / "nodif_brain_mask.nii.gz").write_text("mask")
    arguments = {
        "warps": ["std2diff.nii.gz"],
        "bpx_path": "bpx",
        "outdir": str(tmp_path / "out"),
        "seedref": "ref.nii.gz",
        "target2": None,
        "nsamples": 1000,
        "gpu": False,
        "exclusion": None,
        "stop": False,
        "no_stop": False,
        "file_tree": False,
        "dont_save_fdt_img": False,
    }
    command = build_probtrackx2_arguments(arguments, str(paths["subject"]))
    assert f"--wtstop={paths['nfactpp_subject'] / 'files' / 'wtstop'}" in command
    assert not any(argument.startswith("--stop=") for argument in command)

    arguments["no_stop"] = True
    command = build_probtrackx2_arguments(arguments, str(paths["subject"]))
    assert not any("stop=" in argument for argument in command)


def test_stop_mask_description_and_gui() -> None:
    """
    The run description and the GUI command reflect
    the stop mask options.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    assert stop_mask_description({"no_stop": True, "stop": False}) == "none"
    assert stop_mask_description({"no_stop": False, "stop": False}) == (
        "seeds as wtstop"
    )
    assert "filetree" in stop_mask_description({"no_stop": False, "stop": True})
    command = build_pp_command(
        {"list_of_subjects": "/subs.txt", "outdir": "/out", "no_stop": True}
    )
    assert "--no_stop" in command
    command = build_pp_command({"list_of_subjects": "/subs.txt", "outdir": "/out"})
    assert "--no_stop" not in command
