"""Tests for nfact_pp stop masks: the seeds as wtstop and pial surfaces as stop."""

import sys
from pathlib import Path

import pytest

import NFACT.preprocess.nfactpp as nfactpp
from NFACT.gui.command_builder import build_pp_command
from NFACT.preprocess.__main__ import check_stop_arguments, stop_mask_description
from NFACT.preprocess.img_processing import surface_side
from NFACT.preprocess.nfactpp_args import nfact_pp_args
from NFACT.preprocess.nfactpp_functions import (
    check_stop_mask,
    process_filetree_args,
    seeds_as_wtstop,
    stop_masks,
)
from NFACT.preprocess.probtrackx_functions import build_probtrackx2_arguments


def make_subject(tmp_path: Path) -> dict:
    """
    Function to make a subject folder, an nfact_pp
    subject folder and a seeds.txt listing two .asc
    surface seeds and a volume seed.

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
    files = nfactpp_subject / "files"
    files.mkdir(parents=True)
    seeds = [
        files / "left_seed_surf.asc",
        files / "right_seed_surf.asc",
        files / "thalamus.nii.gz",
    ]
    [seed.write_text("seed") for seed in seeds]
    seeds_file = nfactpp_subject / "seeds.txt"
    seeds_file.write_text("\n".join(str(seed) for seed in seeds) + "\n")
    return {
        "subject": subject,
        "nfactpp_subject": nfactpp_subject,
        "files": files,
        "seeds_file": seeds_file,
        "seeds": [str(seed) for seed in seeds],
    }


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
    return (paths["files"] / name).read_text().split()


def test_seeds_are_wtstop_without_pial(tmp_path: Path) -> None:
    """
    With no pial surfaces the seeds are the wtstop
    masks and there is no stop mask.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    paths = make_subject(tmp_path)
    ptx_arguments = stop_masks(
        str(paths["nfactpp_subject"]), str(paths["seeds_file"]), []
    )
    assert ptx_arguments == [f"--wtstop={paths['files'] / 'wtstop'}"]
    assert read_mask_list(paths, "wtstop") == paths["seeds"]
    assert seeds_as_wtstop(str(paths["seeds_file"])) == paths["seeds"]
    assert not (paths["files"] / "stop").exists()


def test_pial_surfaces_are_stop(tmp_path: Path) -> None:
    """
    Pial .asc surfaces are written as the stop masks
    alongside the seeds as wtstop.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    paths = make_subject(tmp_path)
    pial = [
        paths["files"] / "left_seed_pial.asc",
        paths["files"] / "right_seed_pial.asc",
    ]
    [surface.write_text("pial") for surface in pial]
    ptx_arguments = stop_masks(
        str(paths["nfactpp_subject"]),
        str(paths["seeds_file"]),
        [str(surface) for surface in pial],
    )
    assert ptx_arguments == [
        f"--stop={paths['files'] / 'stop'}",
        f"--wtstop={paths['files'] / 'wtstop'}",
    ]
    assert read_mask_list(paths, "stop") == [str(surface) for surface in pial]
    assert read_mask_list(paths, "wtstop") == paths["seeds"]


@pytest.mark.parametrize(
    "mask_name", ["lh.pial", "L.pial.32k_fs_LR.surf.gii", "missing.nii.gz"]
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


def fake_seeds_to_ascii(surface: str, roi: str, output: str) -> None:
    """
    Stand-in for surf2surf that writes the inputs to output.asc.

    Parameters
    ----------
    surface: str
        input surface
    roi: str
        roi given as values
    output: str
        output path without .asc

    Returns
    -------
    None
    """
    Path(f"{output}.asc").write_text(f"{surface}\n{roi}\n")


def make_surface_inputs(tmp_path: Path) -> dict:
    """
    Function to make seeds, rois and pial surfaces
    for process_pial.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    dict: dictionary object
        nfact_pp subject folder, seeds, rois, pials
    """
    subject = tmp_path / "sub-01"
    subject.mkdir()
    nfactpp_subject = tmp_path / "out" / "nfact_pp" / "sub-01"
    files = nfactpp_subject / "files"
    files.mkdir(parents=True)
    seeds = [
        str(files / "sub-01.L.white.32k_fs_LR.surf.gii"),
        str(files / "sub-01.R.white.32k_fs_LR.surf.gii"),
        str(files / "thalamus.nii.gz"),
    ]
    rois = [str(files / "L.roi.shape.gii"), str(files / "R.roi.shape.gii")]
    pials = []
    for side in ("L", "R"):
        pial = subject / f"sub-01.{side}.pial.32k_fs_LR.surf.gii"
        pial.write_text(f"pial {side}")
        pials.append(str(pial))
    return {
        "subject": str(subject),
        "nfactpp_subject": str(nfactpp_subject),
        "files": files,
        "seeds": seeds,
        "rois": rois,
        "pials": pials,
    }


def test_process_pial_copies_and_converts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Without downsampling each pial is copied and converted
    to .asc with the ROI of the seed it is paired with.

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
    monkeypatch.setattr(nfactpp, "seeds_to_ascii", fake_seeds_to_ascii)
    inputs = make_surface_inputs(tmp_path)
    pial_surfaces = nfactpp.process_pial(
        inputs["nfactpp_subject"],
        inputs["seeds"],
        inputs["rois"],
        inputs["pials"],
        {"downsample": False, "file_tree": False},
        inputs["subject"],
    )
    assert pial_surfaces == [
        str(inputs["files"] / "left_seed_pial.asc"),
        str(inputs["files"] / "right_seed_pial.asc"),
    ]
    for pial, roi, output in zip(inputs["pials"], inputs["rois"], pial_surfaces):
        copied = inputs["files"] / Path(pial).name
        assert copied.read_text() == Path(pial).read_text()
        assert Path(output).read_text().split() == [str(copied), roi]


def test_process_pial_downsamples_with_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    With --downsample each pial is resampled with the
    sphere of the seed it is paired with.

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
    monkeypatch.setattr(nfactpp, "seeds_to_ascii", fake_seeds_to_ascii)
    calls = []

    def fake_downsample_pial(
        pial: str, seed: str, seed_directory: str, filetree: object, sub: str
    ) -> None:
        """Record the call and write the downsampled pial."""
        calls.append((Path(pial).name, Path(seed).name))
        (Path(seed_directory) / Path(pial).name).write_text("downsampled")

    monkeypatch.setattr(nfactpp, "downsample_pial", fake_downsample_pial)
    inputs = make_surface_inputs(tmp_path)
    nfactpp.process_pial(
        inputs["nfactpp_subject"],
        inputs["seeds"],
        inputs["rois"],
        inputs["pials"],
        {"downsample": True, "file_tree": "tree"},
        inputs["subject"],
    )
    assert calls == [
        ("sub-01.L.pial.32k_fs_LR.surf.gii", "sub-01.L.white.32k_fs_LR.surf.gii"),
        ("sub-01.R.pial.32k_fs_LR.surf.gii", "sub-01.R.white.32k_fs_LR.surf.gii"),
    ]
    assert (inputs["files"] / "sub-01.L.pial.32k_fs_LR.surf.gii").read_text() == (
        "downsampled"
    )


def test_process_pial_count_must_match(tmp_path: Path) -> None:
    """
    The number of pial surfaces must match the
    number of surface seeds.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    inputs = make_surface_inputs(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        nfactpp.process_pial(
            inputs["nfactpp_subject"],
            inputs["seeds"],
            inputs["rois"],
            inputs["pials"][:1],
            {"downsample": False, "file_tree": False},
            inputs["subject"],
        )
    assert exit_info.value.code == 1


def test_surface_side() -> None:
    """
    The hemisphere comes from the L/R part of the file name.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    assert surface_side("/a/sub.L.pial.32k_fs_LR.surf.gii") == "L"
    assert surface_side("/a/sub.R.white.surf.gii") == "R"
    with pytest.raises(SystemExit):
        surface_side("/a/lh.pial.surf.gii")


class FakeTree:
    """Minimal stand-in for a file_tree FileTree."""

    def __init__(self, keys: list) -> None:
        self.keys = keys
        self.hemi = None

    def template_keys(self) -> list:
        """Return the template keys."""
        return self.keys

    def update(self, sub: str, hemi: str) -> "FakeTree":
        """Remember the hemisphere."""
        self.hemi = hemi
        return self

    def get(self, key: str) -> str:
        """Return a path for the key."""
        return f"{key}.{self.hemi}.surf.gii"


@pytest.mark.parametrize("no_stop", [False, True])
def test_filetree_pial(no_stop: bool) -> None:
    """
    A filetree with (pial) sets the pial surfaces,
    unless --no_stop is given.

    Parameters
    ----------
    no_stop: bool
        value of --no_stop

    Returns
    -------
    None
    """
    tree = FakeTree(["seed", "roi", "pial", "std2diff", "diff2std", "bedpostX"])
    arg = {"file_tree": tree, "seed": [], "surface": True, "no_stop": no_stop}
    arg["pial"] = False
    arg = process_filetree_args(arg, "sub-01")
    if no_stop:
        assert arg["pial"] is False
    else:
        assert arg["pial"] == ["pial.L.surf.gii", "pial.R.surf.gii"]


def test_probtrackx_command_stop_masks(mock_fsldir: Path, tmp_path: Path) -> None:
    """
    The probtrackx2 command has --wtstop by default,
    --stop with pial surfaces, and neither with --no_stop.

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
    pial = paths["files"] / "left_seed_pial.asc"
    pial.write_text("pial")
    arguments = {
        "warps": ["std2diff.nii.gz"],
        "bpx_path": "bpx",
        "outdir": str(tmp_path / "out"),
        "seedref": "ref.nii.gz",
        "target2": None,
        "nsamples": 1000,
        "gpu": False,
        "exclusion": None,
        "no_stop": False,
        "dont_save_fdt_img": False,
    }
    wtstop = f"--wtstop={paths['files'] / 'wtstop'}"
    stop = f"--stop={paths['files'] / 'stop'}"
    command = build_probtrackx2_arguments(arguments, str(paths["subject"]))
    assert wtstop in command and stop not in command

    command = build_probtrackx2_arguments(
        arguments, str(paths["subject"]), pial_surfaces=[str(pial)]
    )
    assert wtstop in command and stop in command

    arguments["no_stop"] = True
    command = build_probtrackx2_arguments(
        arguments, str(paths["subject"]), pial_surfaces=[str(pial)]
    )
    assert not any("stop=" in argument for argument in command)


def test_check_stop_arguments() -> None:
    """
    --pial cannot be combined with --no_stop or --file_tree,
    and an old --stop value exits with a message.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    arg = check_stop_arguments({"file_tree": False})
    assert arg["pial"] is False and arg["no_stop"] is False
    assert stop_mask_description(arg) == "seeds as wtstop"
    arg = check_stop_arguments({"file_tree": False, "pial": ["L.pial.surf.gii"]})
    assert stop_mask_description(arg) == "seeds as wtstop, pial surfaces as stop"
    assert stop_mask_description({"no_stop": True, "pial": False}) == "none"
    for bad in (
        {"file_tree": False, "pial": ["a.surf.gii"], "no_stop": True},
        {"file_tree": "hcp", "pial": ["a.surf.gii"]},
        {"file_tree": False, "stop": "stop.json"},
    ):
        with pytest.raises(SystemExit) as exit_info:
            check_stop_arguments(bad)
        assert exit_info.value.code == 1


def test_pial_and_ptx_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    -p is --pial and -ptx is --ptx_options, on the command
    line and in commands built by the GUI.

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        Pytest monkeypatch fixture.

    Returns
    -------
    None
    """
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nfact_pp",
            "-l",
            "subs",
            "-o",
            "out",
            "-p",
            "L.gii",
            "R.gii",
            "-ptx",
            "o.txt",
        ],
    )
    arg = nfact_pp_args()
    assert arg["pial"] == ["L.gii", "R.gii"]
    assert arg["ptx_options"] == "o.txt"
    assert arg["no_stop"] is False

    command = build_pp_command(
        {
            "list_of_subjects": "/subs.txt",
            "outdir": "/out",
            "pial": "L.pial.surf.gii R.pial.surf.gii",
            "ptx_options": "opts.txt",
            "no_stop": True,
        }
    )
    pial_index = command.index("-p")
    assert command[pial_index + 1 : pial_index + 3] == [
        "L.pial.surf.gii",
        "R.pial.surf.gii",
    ]
    assert command[command.index("-ptx") + 1] == "opts.txt"
    assert "--no_stop" in command
