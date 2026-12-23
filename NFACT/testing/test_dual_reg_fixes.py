"""
Tests for the nfact_dr fixes: ICA dual regression, float group white
matter, --dim selection, the float32 GPU NNLS solver and NNLS batching.
"""

from pathlib import Path

import numpy as np
import pytest

from NFACT.dual_reg.dual_regression.dual_regression_methods import (
    NNLS,
    ica_dual_regression,
    nnls_non_parallel,
    nnls_parallel,
    run_decomp,
)
from NFACT.dual_reg.dual_regression import set_up_dual_regression
from NFACT.dual_reg.dual_regression.set_up_dual_regression import (
    build_cluster_command,
    cluster_uses_gpu,
)
from NFACT.dual_reg.nfact_dr_functions import (
    component_files,
    dims_in_file_names,
    white_component,
)


def small_problem() -> dict:
    """
    Non-negative group components and a matrix built from them.

    Parameters
    ----------
    None

    Returns
    -------
    dict
        grey_components (seeds x k), white_components (k x tract)
        and connectivity matrix (seeds x tract)
    """
    generator = np.random.default_rng(0)
    grey = generator.gamma(1.0, size=(40, 3))
    white = generator.gamma(0.5, size=(3, 60))
    matrix = grey @ white + generator.uniform(0, 0.01, size=(40, 60))
    return {"grey_components": grey, "white_components": white, "matrix": matrix}


def test_ica_dual_regression_runs_through_run_decomp() -> None:
    """run_decomp passes use_gpu to every method; ICA must accept it."""
    problem = small_problem()
    components = {
        "grey_components": problem["grey_components"],
        "white_components": problem["white_components"],
    }
    result = run_decomp(
        ica_dual_regression, components, problem["matrix"], None, use_gpu=True
    )
    assert result["grey_components"].shape == (40, 3)
    assert result["white_components"].shape == (3, 60)


def write_white_matter(folder: Path, name: str, values: np.ndarray) -> None:
    """
    Write a tiny white matter component volume and its lookup.

    Parameters
    ----------
    folder: Path
        folder to write to
    name: str
        component file name
    values: np.ndarray
        components x voxels values

    Returns
    -------
    None
    """
    import nibabel as nb

    n_components, n_voxels = values.shape
    lookup = np.zeros((4, 4, 4), dtype=np.int32)
    lookup.flat[:n_voxels] = np.arange(1, n_voxels + 1)
    volume = np.zeros((4, 4, 4, n_components), dtype=np.float32)
    volume.reshape(-1, n_components)[:n_voxels] = values.T
    nb.save(nb.Nifti1Image(lookup, np.eye(4)), folder / "lookup.nii.gz")
    (folder / "lookup.nii.gz").rename(folder / "lookup_tractspace_fdt_matrix2.nii.gz")
    nb.save(nb.Nifti1Image(volume, np.eye(4)), folder / name)


def test_white_component_keeps_fractional_values(tmp_path: Path) -> None:
    """
    The group white matter keeps its float values (was cast to int32).

    Parameters
    ----------
    tmp_path: Path
        pytest temporary folder

    Returns
    -------
    None
    """
    values = np.array([[0.25, 1.75, 3.5], [0.9, 0.0, 2.2]], dtype=np.float32)
    write_white_matter(tmp_path, "W_ICA_dim2.nii.gz", values)
    loaded = white_component(str(tmp_path), str(tmp_path))
    np.testing.assert_allclose(loaded, values, rtol=1e-6)


def touch_components(folder: Path, names: list) -> None:
    """
    Create empty component files.

    Parameters
    ----------
    folder: Path
        folder to write to
    names: list
        file names

    Returns
    -------
    None
    """
    for name in names:
        (folder / name).write_text("")


def test_component_files_with_dim(tmp_path: Path) -> None:
    """
    --dim picks only that dimension, not dims that start with it.

    Parameters
    ----------
    tmp_path: Path
        pytest temporary folder

    Returns
    -------
    None
    """
    touch_components(
        tmp_path,
        [
            "W_NMF_dim5.nii.gz",
            "W_NMF_dim50.nii.gz",
            "W_NMF_dim500.nii.gz",
            "G_NMF_dim50_left_seed.func.gii",
            "G_NMF_dim50_right_seed.func.gii",
            "G_NMF_dim500_left_seed.func.gii",
        ],
    )
    white = component_files(str(tmp_path), "W", 50)
    grey = component_files(str(tmp_path), "G", 50)
    assert [Path(path).name for path in white] == ["W_NMF_dim50.nii.gz"]
    assert sorted(Path(path).name for path in grey) == [
        "G_NMF_dim50_left_seed.func.gii",
        "G_NMF_dim50_right_seed.func.gii",
    ]
    assert dims_in_file_names(white + grey) == [50]


def test_component_files_without_dim_keeps_glob_and_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """
    Without --dim the old glob is used, with a warning
    when more than one dimension is present.

    Parameters
    ----------
    tmp_path: Path
        pytest temporary folder
    capsys: pytest.CaptureFixture
        captured output

    Returns
    -------
    None
    """
    touch_components(tmp_path, ["W_NMF_dim50.nii.gz", "W_NMF_dim100.nii.gz"])
    files = component_files(str(tmp_path), "W")
    assert len(files) == 2
    assert "Give --dim" in capsys.readouterr().out

    single = tmp_path / "single"
    single.mkdir()
    touch_components(single, ["W_NMF_dim50.nii.gz"])
    assert len(component_files(str(single), "W")) == 1
    assert "Give --dim" not in capsys.readouterr().out


def test_component_files_missing_dim_exits(tmp_path: Path) -> None:
    """
    An unknown --dim stops with an error listing the dims found.

    Parameters
    ----------
    tmp_path: Path
        pytest temporary folder

    Returns
    -------
    None
    """
    touch_components(tmp_path, ["W_NMF_dim50.nii.gz"])
    with pytest.raises(SystemExit):
        component_files(str(tmp_path), "W", 75)


def test_gpu_nnls_solver_matches_scipy() -> None:
    """The float32 projected gradient solver reaches the exact NNLS answer."""
    pytest.importorskip("torch")
    from scipy.optimize import nnls

    from NFACT.dual_reg.dual_regression import dual_regression_methods

    problem = small_problem()
    monkey_chunk = dual_regression_methods.GPU_ROW_CHUNK
    dual_regression_methods.GPU_ROW_CHUNK = 7  # exercise the row blocks
    try:
        solved = dual_regression_methods._nnls_solver(
            problem["grey_components"], problem["matrix"], 20000, 1e-8, device="cpu"
        )
    finally:
        dual_regression_methods.GPU_ROW_CHUNK = monkey_chunk
    exact = np.array(
        [
            nnls(problem["grey_components"], problem["matrix"][:, column])[0]
            for column in range(problem["matrix"].shape[1])
        ]
    ).T
    np.testing.assert_allclose(solved, exact, rtol=1e-3, atol=1e-4)


def test_nnls_parallel_matches_serial() -> None:
    """Parallel NNLS gives the serial answer and labels its batches."""
    problem = small_problem()
    components = {
        "grey_components": problem["grey_components"],
        "white_components": problem["white_components"],
    }
    serial = nnls_non_parallel(components, problem["matrix"])
    parallel = nnls_parallel(components, problem["matrix"], 2)
    np.testing.assert_allclose(parallel["white_components"], serial["white_components"])
    np.testing.assert_allclose(parallel["grey_components"], serial["grey_components"])
    labelled = NNLS(problem["grey_components"], problem["matrix"], 2, "WM")
    assert labelled.data_type == "WM"
    assert labelled.batch_size >= 10


def test_build_cluster_command_passes_dim() -> None:
    """Cluster jobs get --dim only when it is given."""
    arguments = [
        "/sub",
        "/out",
        "/comp",
        "/avg",
        "nmf",
        ["seed.nii.gz"],
        "sub1",
        ["roi.nii.gz"],
        1,
        False,
        False,
    ]
    with_dim = build_cluster_command(*arguments, dim=100)
    assert with_dim[-2:] == ["--dim", "100"]
    assert "--dim" not in build_cluster_command(*arguments)


def test_pipeline_passes_decomp_dim_to_dr() -> None:
    """The nfact pipeline regresses the dimension it just decomposed."""
    from NFACT.pipeline.nfact_pipeline_functions import assign_nfact_dr

    args = {
        "global_input": {"outdir": "/out", "folder_name": "", "overwrite": False},
        "nfact_decomp": {
            "algo": "nmf",
            "dim": 75,
            "seeds": ["seed"],
            "list_of_subjects": "subs",
        },
        "nfact_dr": {},
        "cluster": {},
    }
    assign_nfact_dr(args)
    assert args["nfact_dr"]["dim"] == 75


def test_gui_dr_command_includes_dim() -> None:
    """The GUI adds --dim only when the field is filled in."""
    from NFACT.gui.command_builder import build_dr_command

    state = {"list_of_subjects": "subs", "outdir": "/out", "nfact_decomp_dir": "/d"}
    assert "--dim" not in build_dr_command(state)
    command = build_dr_command({**state, "dim": " 100 "})
    assert command[command.index("--dim") + 1] == "100"


def test_build_cluster_command_passes_gpu() -> None:
    """Cluster jobs get --gpu only when asked."""
    arguments = ["/sub", "/out", "/comp", "/avg", "nmf", ["seed"], "sub1", ["roi"]]
    arguments += ["0", 1, False, False]
    assert build_cluster_command(*arguments, gpu=True)[-1] == "--gpu"
    assert "--gpu" not in build_cluster_command(*arguments)


@pytest.mark.parametrize(
    "gpu, algo, expected",
    [
        (True, "nmf", True),
        (True, "NMF", True),
        (True, "ica", False),
        (False, "nmf", False),
    ],
)
def test_cluster_uses_gpu(gpu: bool, algo: str, expected: bool) -> None:
    """
    Only NMF jobs ask for a GPU.

    Parameters
    ----------
    gpu: bool
        --gpu given
    algo: str
        algorithm
    expected: bool
        whether the job should use a GPU

    Returns
    -------
    None
    """
    assert cluster_uses_gpu({"gpu": gpu, "algo": algo}) is expected


def test_submit_to_cluster_requests_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    nfact_dr -C -G asks fsl_sub for a GPU and passes --gpu to the job.

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest fixture

    Returns
    -------
    None
    """
    submitted = []

    def fake_submission(command: list, *args: tuple, **kwargs: dict) -> str:
        submitted.append({"command": command, "gpu": kwargs.get("gpu")})
        return "1"

    monkeypatch.setattr(set_up_dual_regression, "cluster_submission", fake_submission)
    args = {
        "ptxdir": ["/data/sub1/omatrix2"],
        "outdir": "/out",
        "algo": "nmf",
        "seeds": ["seed"],
        "roi": ["roi"],
        "n_cores": False,
        "normalise": False,
        "cifti": False,
        "gpu": True,
        "cluster_time": 60,
        "cluster_ram": 16,
        "cluster_queue": None,
        "cluster_qos": None,
    }
    paths = {"component_path": "/comp", "group_average_path": "/avg"}
    set_up_dual_regression.submit_to_cluster(args, paths)
    assert submitted[0]["gpu"] is True
    assert "--gpu" in submitted[0]["command"]

    submitted.clear()
    set_up_dual_regression.submit_to_cluster({**args, "algo": "ica"}, paths)
    assert submitted[0]["gpu"] is False
    assert "--gpu" not in submitted[0]["command"]

    # Volume seeds have no ROI
    submitted.clear()
    set_up_dual_regression.submit_to_cluster({**args, "roi": False}, paths)
    assert "--roi" not in submitted[0]["command"]
