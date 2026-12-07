"""
Tests for the agent-friendly command line features:
NO_COLOR, --json run summaries and nfact_inspect.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

from NFACT.base import cli_output
from NFACT.base.cli_output import (
    cli_entry,
    files_written_since,
    flag_value,
    pop_flag,
    register_outdir,
    strip_ansi,
)
from NFACT.base.utils import colours, error_and_exit
from NFACT.inspector.__main__ import format_report, nfact_inspect_main
from NFACT.inspector.inspect_functions import (
    inspect_path,
    parse_component_name,
    read_log_arguments,
    split_extension,
)

N_VERTS = 6
N_COMPS = 3


@pytest.fixture(autouse=True)
def clean_environment():
    """
    Start every test without NO_COLOR or NFACT_JSON and restore
    them afterwards. cli_entry sets NO_COLOR itself, which
    monkeypatch.delenv would not undo when it was unset to begin with.
    """
    names = ("NO_COLOR", "NFACT_JSON")
    saved = {name: os.environ.pop(name, None) for name in names}
    yield
    for name, value in saved.items():
        os.environ.pop(name, None)
        if value is not None:
            os.environ[name] = value


def run_command(func, argv: list, monkeypatch, capfd) -> tuple:
    """
    Run a decorated main function with a given
    sys.argv and return (exit code, stdout, stderr).
    """
    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    code = 0
    try:
        func()
    except SystemExit as exc:
        code = exc.code
    out, err = capfd.readouterr()
    return code, out, err


# --------------------------------------------------------------------------
# NO_COLOR
# --------------------------------------------------------------------------


def test_colours_on_by_default() -> None:
    """
    Colours are ANSI codes by default.
    """
    col = colours()
    assert col["red"].startswith("\033[")
    assert col["reset"]


def test_no_color_empties_colours(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    NO_COLOR makes every colour an empty string.
    """
    monkeypatch.setenv("NO_COLOR", "1")
    col = colours()
    assert set(col.values()) == {""}
    assert "red" in col


def test_empty_no_color_keeps_colours(monkeypatch: pytest.MonkeyPatch) -> None:
    # https://no-color.org: only a non-empty value turns colours off
    """
    An empty NO_COLOR keeps colours on.
    """
    monkeypatch.setenv("NO_COLOR", "")
    assert colours()["red"]


def test_strip_ansi() -> None:
    """
    strip_ansi removes escape codes.
    """
    assert strip_ansi("\033[1;31mboom\033[0;0m") == "boom"


def test_no_color_flag_sets_environment(monkeypatch, capfd) -> None:
    """
    --no-color turns colours off and is removed from sys.argv.
    """

    @cli_entry("dummy")
    def main():
        print(f"{colours()['red']}hello{colours()['reset']}")

    code, out, _ = run_command(main, ["--no-color"], monkeypatch, capfd)
    assert code == 0
    assert out.strip() == "hello"
    assert "--no-color" not in sys.argv


# --------------------------------------------------------------------------
# Argument helpers
# --------------------------------------------------------------------------


def test_pop_flag_removes_every_copy() -> None:
    """
    pop_flag removes every copy of a flag.
    """
    argv = ["-a", "--json", "b", "--json"]
    assert pop_flag(argv, "--json")
    assert argv == ["-a", "b"]
    assert not pop_flag(argv, "--json")


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["-o", "/out", "-d", "5"], "/out"),
        (["--outdir=/out"], "/out"),
        (["--output_dir", "/out"], "/out"),
        (["-d", "5"], None),
        (["-o"], None),
    ],
)
def test_flag_value(argv: list, expected: str) -> None:
    """
    flag_value reads both '-o value' and '--outdir=value'.
    """
    assert flag_value(argv, ("-o", "--outdir", "--output_dir")) == expected


def test_files_written_since(tmp_path: Path) -> None:
    """
    files_written_since lists new files, optionally only at the top level.
    """
    (tmp_path / "sub").mkdir()
    (tmp_path / "top.txt").write_text("x")
    (tmp_path / "sub" / "nested.txt").write_text("x")
    everything = files_written_since(str(tmp_path), 0)
    assert [Path(path).name for path in everything] == ["nested.txt", "top.txt"]
    top_only = files_written_since(str(tmp_path), 0, recursive=False)
    assert [Path(path).name for path in top_only] == ["top.txt"]
    assert files_written_since(str(tmp_path / "missing"), 0) == []


# --------------------------------------------------------------------------
# --json run summaries
# --------------------------------------------------------------------------


def test_without_json_runs_normally(monkeypatch, capfd) -> None:
    """
    Without --json the command runs unchanged.
    """

    @cli_entry("dummy")
    def main():
        print("normal output")
        return 42

    monkeypatch.setattr(sys, "argv", ["prog"])
    assert main() == 42
    out, _ = capfd.readouterr()
    assert out == "normal output\n"


def test_json_summary_on_success(tmp_path: Path, monkeypatch, capfd) -> None:
    """
    --json prints a success summary on stdout and other output on stderr.
    """

    @cli_entry("dummy")
    def main():
        print("progress message")
        (tmp_path / "result.csv").write_text("a,b\n")

    code, out, err = run_command(
        main, ["-o", str(tmp_path), "--json"], monkeypatch, capfd
    )
    summary = json.loads(out)
    assert code == 0
    assert summary["command"] == "dummy"
    assert summary["status"] == "success"
    assert summary["exit_code"] == 0
    assert summary["error"] is None
    assert summary["arguments"] == ["-o", str(tmp_path)]
    assert summary["outdir"] == str(tmp_path)
    assert summary["output_files"] == [str(tmp_path / "result.csv")]
    assert "progress message" in err


def test_json_summary_on_error(monkeypatch, capfd) -> None:
    """
    error_and_exit still exits with code 1 and the summary carries the message.
    """

    @cli_entry("dummy")
    def main():
        error_and_exit(False, "Something went wrong", False)

    code, out, err = run_command(main, ["--json"], monkeypatch, capfd)
    summary = json.loads(out)
    assert code == 1
    assert summary["status"] == "error"
    assert summary["exit_code"] == 1
    assert summary["error"] == "Something went wrong"
    # the human-readable message is still printed, without colour
    assert "Something went wrong" in err
    assert "\033[" not in err


def test_json_summary_reports_argparse_errors(monkeypatch, capfd) -> None:
    """
    argparse errors are reported in the summary.
    """

    @cli_entry("dummy")
    def main():
        parser = argparse.ArgumentParser(prog="dummy")
        parser.add_argument("-d")
        parser.parse_args()

    code, out, _ = run_command(main, ["--bad", "--json"], monkeypatch, capfd)
    summary = json.loads(out)
    assert code == 2
    assert "unrecognized arguments: --bad" in summary["error"]


def test_json_summary_reports_exceptions(monkeypatch, capfd) -> None:
    """
    Uncaught exceptions are reported in the summary.
    """

    @cli_entry("dummy")
    def main():
        raise ValueError("bad value")

    code, out, err = run_command(main, ["--json"], monkeypatch, capfd)
    summary = json.loads(out)
    assert code == 1
    assert summary["error"] == "ValueError: bad value"
    assert "Traceback" in err


def test_nfact_json_environment_variable(monkeypatch, capfd) -> None:
    """
    NFACT_JSON=1 works like --json.
    """

    @cli_entry("dummy")
    def main():
        pass

    monkeypatch.setenv("NFACT_JSON", "1")
    code, out, _ = run_command(main, [], monkeypatch, capfd)
    assert code == 0
    assert json.loads(out)["status"] == "success"


def test_registered_outdir_wins_and_nesting_gives_one_summary(
    tmp_path: Path, monkeypatch, capfd
) -> None:
    """
    register_outdir sets the output folder and nested commands give one summary.
    """
    stage = tmp_path / "nfact_stage"
    stage.mkdir()

    @cli_entry("inner")
    def inner(args: dict):
        register_outdir(args["dir"])
        (stage / "inner.txt").write_text("x")

    @cli_entry("outer")
    def outer():
        register_outdir(str(stage))
        inner({"dir": str(tmp_path)})
        (tmp_path / "outside.txt").write_text("x")

    code, out, _ = run_command(outer, ["--json"], monkeypatch, capfd)
    summary = json.loads(out)
    assert code == 0
    assert out.count('"command"') == 1
    assert summary["command"] == "outer"
    assert summary["outdir"] == str(stage)
    assert summary["output_files"] == [str(stage / "inner.txt")]
    assert cli_output._STATE["active"] is False


def test_subprocess_output_goes_to_stderr(monkeypatch, capfd) -> None:
    """
    Output from subprocesses goes to stderr, keeping stdout pure JSON.
    """
    import subprocess

    @cli_entry("dummy")
    def main():
        subprocess.run([sys.executable, "-c", "print('from a subprocess')"])

    code, out, err = run_command(main, ["--json"], monkeypatch, capfd)
    assert code == 0
    assert json.loads(out)["status"] == "success"
    assert "from a subprocess" in err


# --------------------------------------------------------------------------
# nfact_inspect
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("G_NMF_dim100.dscalar.nii", ("grey", "NMF", 100, None)),
        ("W_NMF_norm_dim50.nii.gz", ("white", "NMF_norm", 50, None)),
        ("W_NMF_WTA_dim50.nii.gz", ("white", "NMF_WTA", 50, None)),
        ("G_sub-01_dim20_left_seed.func.gii", ("grey", "sub-01", 20, "left_seed")),
        ("G_yeo7_NMF_dim100_definitions.csv", ("grey", "yeo7_NMF", 100, "definitions")),
    ],
)
def test_parse_component_name(filename: str, expected: tuple) -> None:
    """
    NFACT component file names are parsed.
    """
    parsed = parse_component_name(filename)
    assert (parsed["matter"], parsed["name"], parsed["dim"], parsed["suffix"]) == (
        expected
    )


def test_parse_component_name_rejects_other_files() -> None:
    """
    Other files are not taken as component files.
    """
    assert parse_component_name("coords_for_fdt_matrix2") is None
    assert parse_component_name("hitmap_W_NMF_dim75.nii.gz") is None


def test_split_extension() -> None:
    """
    Compound imaging extensions stay together.
    """
    assert split_extension("G_NMF_dim5.dscalar.nii") == ("G_NMF_dim5", ".dscalar.nii")
    assert split_extension("W.nii.gz") == ("W", ".nii.gz")
    assert split_extension("fdt_matrix2.dot") == ("fdt_matrix2", ".dot")


def _write_cifti(path: Path, n_maps: int) -> None:
    """
    Write a small cifti file for the tests.
    """
    from nibabel.cifti2 import BrainModelAxis, Cifti2Header, Cifti2Image, ScalarAxis

    volume_mask = np.zeros((4, 4, 4), dtype=bool)
    volume_mask[1, 1, 1:3] = True
    models = (
        BrainModelAxis.from_mask(np.ones(N_VERTS, dtype=bool), name="CortexLeft")
        + BrainModelAxis.from_mask(np.ones(N_VERTS, dtype=bool), name="CortexRight")
        + BrainModelAxis.from_mask(
            volume_mask, name="ThalamusLeft", affine=np.diag([2, 2, 2, 1])
        )
    )
    maps = ScalarAxis([f"comp_{idx}" for idx in range(n_maps)])
    header = Cifti2Header.from_axes((maps, models))
    data = np.zeros((n_maps, len(models)), dtype=np.float32)
    nb.save(Cifti2Image(data, header), str(path))


def _write_nifti(path: Path, n_maps: int) -> None:
    """
    Write a small nifti file for the tests.
    """
    data = np.zeros((91, 109, 91, n_maps), dtype=np.float32)
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    nb.save(nb.Nifti1Image(data, affine), str(path))


def _write_gifti(path: Path, n_maps: int) -> None:
    """
    Write a small gifti file for the tests.
    """
    arrays = [
        nb.gifti.GiftiDataArray(np.zeros(N_VERTS, dtype=np.float32))
        for _ in range(n_maps)
    ]
    nb.save(nb.gifti.GiftiImage(darrays=arrays), str(path))


LOG_TEXT = (
    "\033[1;35m NFACT \033[0;0m\n"
    "\033[0;35mInput arguments: \033[0;0m{\n"
    '    "dim": 3,\n'
    '    "algo": "nmf",\n'
    '    "seeds": ["/a/L.white.surf.gii", "/a/R.white.surf.gii"]\n'
    "}\n"
    "more log text\n"
)


@pytest.fixture
def nfact_folder(tmp_path: Path) -> Path:
    """
    A small NFACT output folder with every stage.
    """
    root = tmp_path / "study"
    decomp = root / "nfact_decomp"
    for variant in ("decomp", "normalised"):
        (decomp / "components" / "NMF" / variant).mkdir(parents=True)
    _write_cifti(decomp / "components/NMF/decomp/G_NMF_dim3.dscalar.nii", N_COMPS)
    _write_nifti(decomp / "components/NMF/decomp/W_NMF_dim3.nii.gz", N_COMPS)
    _write_nifti(decomp / "components/NMF/normalised/W_NMF_norm_dim3.nii.gz", N_COMPS)
    (decomp / "components" / "ICA" / "decomp").mkdir(parents=True)
    (decomp / "group_averages").mkdir()
    (decomp / "group_averages" / "coords_for_fdt_matrix2").write_text("")
    (decomp / "logs").mkdir()
    (decomp / "logs" / "decomp_NMF_2026_01_01_00_00_00.log").write_text(LOG_TEXT)

    dr = root / "nfact_dr" / "NMF"
    dr.mkdir(parents=True)
    _write_gifti(dr / "G_sub1_dim3_left_seed.func.gii", N_COMPS)
    _write_nifti(dr / "W_sub1_dim3.nii.gz", N_COMPS)
    _write_nifti(dr / "W_sub2_dim3.nii.gz", N_COMPS)

    pp = root / "nfact_pp"
    for subject in ("sub1", "sub2"):
        (pp / subject / "omatrix2").mkdir(parents=True)
        (pp / subject / "seeds.txt").write_text(
            "/x/L.white.surf.gii\n/x/R.white.surf.gii\n"
        )
    for name in (
        "fdt_matrix2.dot",
        "coords_for_fdt_matrix2",
        "tract_space_coords_for_fdt_matrix2",
        "lookup_tractspace_fdt_matrix2.nii.gz",
    ):
        (pp / "sub1" / "omatrix2" / name).write_text("")

    stats = root / "nfact_stats"
    stats.mkdir()
    (stats / "G_yeo7_NMF_dim3_definitions.csv").write_text(
        "component,network,dice\n0,Visual,0.4\n1,Default,0.3\n2,Visual,0.2\n"
    )
    (root / "nfact_config.sublist").write_text("/a/sub1\n/a/sub2\n")
    return root


def test_read_log_arguments(tmp_path: Path) -> None:
    """
    Input arguments are read from a coloured log file.
    """
    log = tmp_path / "decomp.log"
    log.write_text(LOG_TEXT)
    assert read_log_arguments(str(log))["algo"] == "nmf"
    log.write_text("no arguments here")
    assert read_log_arguments(str(log)) is None


def test_inspect_nfact_folder(nfact_folder: Path) -> None:
    """
    Every stage of an NFACT folder is described.
    """
    report = inspect_path(str(nfact_folder))
    assert report["type"] == "nfact_directory"
    assert set(report["stages"]) == {
        "nfact_pp",
        "nfact_decomp",
        "nfact_dr",
        "nfact_stats",
    }
    assert report["config_files"] == [{"file": "nfact_config.sublist", "n_subjects": 2}]

    decomp = report["stages"]["nfact_decomp"]
    assert decomp["algorithms"]["NMF"]["dims"] == [3]
    assert decomp["algorithms"]["ICA"]["dims"] == []
    grey, white = decomp["algorithms"]["NMF"]["outputs"]["decomp"]
    assert grey["format"] == "cifti" and grey["matter"] == "grey"
    assert grey["n_maps"] == N_COMPS
    assert grey["n_vertices"] == 2 * N_VERTS
    assert grey["n_voxels"] == 2
    assert grey["structures"]["CORTEX_LEFT"] == {
        "type": "surface",
        "vertices": N_VERTS,
        "surface_vertices": N_VERTS,
    }
    assert grey["volume_shape"] == [4, 4, 4]
    assert white["format"] == "nifti" and white["matter"] == "white"
    assert white["shape"] == [91, 109, 91, N_COMPS]
    assert white["grid"] == "MNI152 2mm"
    assert decomp["group_averages"] == ["coords_for_fdt_matrix2"]
    assert decomp["logs"]["arguments"]["dim"] == 3

    dr = report["stages"]["nfact_dr"]["algorithms"]["NMF"]
    assert dr["subjects"] == ["sub1", "sub2"]
    assert dr["dims"] == [3]
    assert dr["missing_grey"] == ["sub2"]
    assert dr["missing_white"] == []
    assert dr["example"]["grey"]["format"] == "gifti"
    assert dr["example"]["grey"]["n_maps"] == N_COMPS
    assert dr["example"]["grey"]["n_vertices"] == N_VERTS

    pp = report["stages"]["nfact_pp"]
    assert pp["complete"] == ["sub1"]
    assert "fdt_matrix2.dot" in pp["incomplete"]["sub2"]
    assert pp["seeds"] == ["L.white.surf.gii", "R.white.surf.gii"]

    definitions = report["stages"]["nfact_stats"]["definitions"][0]
    assert definitions["columns"] == ["component", "network", "dice"]
    assert definitions["n_rows"] == N_COMPS


def test_inspect_inside_a_stage_folder(nfact_folder: Path) -> None:
    """
    A folder inside a stage reports the enclosing stage.
    """
    report = inspect_path(str(nfact_folder / "nfact_dr" / "NMF"))
    assert report["type"] == "stage"
    assert list(report["stages"]) == ["nfact_dr"]


def test_inspect_single_file(nfact_folder: Path) -> None:
    """
    A single file is described from its header.
    """
    path = nfact_folder / "nfact_dr" / "NMF" / "W_sub1_dim3.nii.gz"
    report = inspect_path(str(path))
    assert report["type"] == "file"
    assert report["n_maps"] == N_COMPS


def test_inspect_reports_unreadable_files(tmp_path: Path) -> None:
    """
    Unreadable files are reported, not raised.
    """
    broken = tmp_path / "W_NMF_dim3.nii.gz"
    broken.write_text("not an image")
    report = inspect_path(str(broken))
    assert "error" in report


def test_format_report_is_plain_with_no_color(
    nfact_folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The human-readable report has no escape codes with NO_COLOR.
    """
    monkeypatch.setenv("NO_COLOR", "1")
    text = format_report(inspect_path(str(nfact_folder)))
    assert "\033[" not in text
    assert "G_NMF_dim3.dscalar.nii  cifti | 3 maps" in text
    assert "missing grey:" in text
    assert "1/2 with a complete omatrix2" in text


def test_inspect_main_json(nfact_folder: Path, capsys) -> None:
    """
    nfact_inspect --json prints the report as JSON.
    """
    nfact_inspect_main({"path": str(nfact_folder), "json": True})
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "success"
    assert "nfact_decomp" in report["stages"]


def test_inspect_main_json_error(tmp_path: Path, capsys) -> None:
    """
    nfact_inspect --json prints a JSON error and exits with code 1.
    """
    with pytest.raises(SystemExit) as exc:
        nfact_inspect_main({"path": str(tmp_path), "json": True})
    assert exc.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "error"
    assert "No NFACT outputs found" in report["error"]
