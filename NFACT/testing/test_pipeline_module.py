"""
Unit tests for NFACT top-level pipeline functions, config validation, and main coordinator.
"""

import json
from pathlib import Path
import pytest
from NFACT.config.nfact_config_functions import create_config
from NFACT.decomp.setup.arg_check import process_command_args
from NFACT.pipeline import __main__ as pipeline_main_module
from NFACT.pipeline.nfact_pipeline_functions import (
    assign_nfact_decomp,
    assign_nfact_dr,
    assign_nfactpp,
    assign_outdir,
    build_args,
    build_module_arguments,
    compulsory_args_for_config,
    get_compulsory_arguments,
    non_compulsory_arguments,
    pipeline_args_check,
    roi_file,
    update_nfact_args,
)


def test_non_compulsory_arguments() -> None:
    """
    Function to test default non-compulsory argument list and extension.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    default_non_compulsory = non_compulsory_arguments()
    expected_defaults = [
        "target2",
        "config",
        "pp_skip",
        "dr_skip",
        "file_tree",
        "overwrite",
        "qc_skip",
    ]
    for flag_name in expected_defaults:
        assert flag_name in default_non_compulsory

    extended_list = non_compulsory_arguments(["extra_flag_1", "extra_flag_2"])
    assert "extra_flag_1" in extended_list
    assert "extra_flag_2" in extended_list


def test_get_compulsory_arguments() -> None:
    """
    Function to test which arguments are not compulsory by default,
    with --pp_skip and with --file_tree.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    standard_args = {
        "cluster": {"cluster_time": "100", "cluster_ram": "20"},
        "input": {"pp_skip": False},
        "pre_process": {"file_tree": False},
    }
    compulsory_list = get_compulsory_arguments(standard_args)
    assert "cluster_time" in compulsory_list
    assert "roi" in compulsory_list
    assert "seedref" in compulsory_list
    for nfact_pp_input in ("bpx_path", "warps", "seed"):
        assert nfact_pp_input not in compulsory_list

    for pp_skip, file_tree in ((True, False), (False, "hcp"), (True, "hcp")):
        optional_arguments = get_compulsory_arguments(
            {
                "cluster": {"cluster_time": "100"},
                "input": {"pp_skip": pp_skip},
                "pre_process": {"file_tree": file_tree},
            }
        )
        for argument in ("bpx_path", "warps", "seed", "cluster_time", "roi"):
            assert argument in optional_arguments
        assert "dim" not in optional_arguments


def test_pipeline_args_check() -> None:
    """
    Function to test pipeline_args_check validation and missing argument failure.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    valid_pipeline_args = {
        "cluster": {"cluster_time": "100", "cluster_ram": "20"},
        "input": {"pp_skip": False, "config": None, "target2": None},
        "pre_process": {"file_tree": False, "bpx_path": "/data/bpx", "warps": ["w1"]},
        "decomp": {"algo": "NMF", "dim": 10},
    }
    assert pipeline_args_check(valid_pipeline_args) is None

    invalid_pipeline_args = {
        "cluster": {"cluster_time": "100"},
        "input": {"pp_skip": False},
        "pre_process": {"file_tree": False},
        "decomp": {"algo": None},
    }
    with pytest.raises(SystemExit) as exit_error:
        pipeline_args_check(invalid_pipeline_args)
    assert exit_error.value.code == 1


def test_build_args_and_build_module_arguments() -> None:
    """
    Function to test build_args and build_module_arguments copying.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    source_args = {"learning_rate": 0.01, "batch_size": 32, "ignored_key": 99}
    target_module = {"learning_rate": None, "batch_size": None, "epochs": 10}

    updated_module = build_args(source_args, target_module)
    assert updated_module["learning_rate"] == 0.01
    assert updated_module["batch_size"] == 32
    assert updated_module["epochs"] == 10
    assert "ignored_key" not in updated_module

    nested_pipeline_args = {
        "input": {"outdir": "/tmp/out", "overwrite": True},
        "decomp": {"dim": 50, "algo": "NMF"},
    }
    base_decomp_target = {"outdir": None, "dim": None, "algo": None}
    built_arguments = build_module_arguments(
        base_decomp_target, nested_pipeline_args, "decomp"
    )
    assert built_arguments["outdir"] == "/tmp/out"
    assert built_arguments["dim"] == 50
    assert built_arguments["algo"] == "NMF"


def test_compulsory_args_for_config() -> None:
    """
    Function to test compulsory_args_for_config validation on config dictionaries.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    valid_config = {
        "global_input": {"seed": ["left.surf.gii"]},
        "nfact_pp": {"file_tree": False},
        "nfact_decomp": {"dim": 10},
    }
    assert compulsory_args_for_config(valid_config) is None

    config_missing_seed = {
        "global_input": {"seed": ["Required unless file_tree specified"]},
        "nfact_pp": {"file_tree": False},
    }
    with pytest.raises(SystemExit) as exit_seed_missing:
        compulsory_args_for_config(config_missing_seed)
    assert exit_seed_missing.value.code == 1

    for empty_seed in ([], False, None):
        file_tree_config = {
            "global_input": {"seed": empty_seed},
            "nfact_pp": {"file_tree": "hcp_cifti"},
            "nfact_decomp": {"dim": 10},
        }
        assert compulsory_args_for_config(file_tree_config) is None
        assert file_tree_config["global_input"]["seed"] == []
        with pytest.raises(SystemExit):
            compulsory_args_for_config(
                {"global_input": {"seed": empty_seed}, "nfact_pp": {"file_tree": False}}
            )

    config_with_required_placeholder = {
        "global_input": {"seed": ["left.surf.gii"]},
        "nfact_pp": {"file_tree": False},
        "nfact_decomp": {"dim": "Required"},
    }
    with pytest.raises(SystemExit) as exit_required_missing:
        compulsory_args_for_config(config_with_required_placeholder)
    assert exit_required_missing.value.code == 1


def test_pipeline_argument_assignment_helpers() -> None:
    """
    Function to test assign_outdir, assign_nfactpp, assign_nfact_decomp, assign_nfact_dr, and roi_file.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    test_pipeline_state = {
        "global_input": {
            "outdir": "/data/study",
            "folder_name": "run_01",
            "seed": ["seed1.nii.gz"],
            "list_of_subjects": "/data/sub.txt",
            "overwrite": True,
        },
        "cluster": {"cluster_time": "120"},
        "nfact_pp": {"roi": None, "file_tree": False},
        "nfact_decomp": {"roi": None, "algo": "NMF"},
        "nfact_dr": {},
    }

    assign_outdir(test_pipeline_state)
    expected_outdir = "/data/study/run_01"
    assert test_pipeline_state["nfact_pp"]["outdir"] == expected_outdir
    assert test_pipeline_state["nfact_decomp"]["outdir"] == expected_outdir
    assert test_pipeline_state["nfact_dr"]["outdir"] == expected_outdir

    assign_nfactpp(test_pipeline_state)
    assert test_pipeline_state["nfact_pp"]["seed"] == ["seed1.nii.gz"]
    assert test_pipeline_state["nfact_pp"]["cluster_time"] == "120"

    assign_nfact_decomp(test_pipeline_state)
    assert test_pipeline_state["nfact_decomp"]["overwrite"] is True

    assign_nfact_dr(test_pipeline_state)
    assert test_pipeline_state["nfact_dr"]["algo"] == "NMF"

    roi_file(test_pipeline_state)
    assert test_pipeline_state["nfact_dr"]["roi"] is False

    test_pipeline_state_roi = {
        "global_input": {
            "outdir": "/data/study",
            "folder_name": "run_01",
            "seed": ["seed1.nii.gz"],
            "list_of_subjects": "/data/sub.txt",
            "overwrite": True,
        },
        "cluster": {},
        "nfact_pp": {"roi": ["roi1.gii"], "file_tree": False},
        "nfact_decomp": {"roi": None, "algo": "NMF"},
        "nfact_dr": {},
    }
    roi_file(test_pipeline_state_roi)
    expected_roi_path = "/data/study/run_01/nfact_pp/roi_for_decomp.txt"
    assert test_pipeline_state_roi["nfact_decomp"]["roi"] == expected_roi_path
    assert test_pipeline_state_roi["nfact_dr"]["roi"] == expected_roi_path

    fresh_pipeline_state = {
        "global_input": {
            "outdir": "/data/study",
            "folder_name": "run_01",
            "seed": ["seed1.nii.gz"],
            "list_of_subjects": "/data/sub.txt",
            "overwrite": True,
        },
        "cluster": {},
        "nfact_pp": {"roi": None, "file_tree": False},
        "nfact_decomp": {"roi": None, "algo": "NMF"},
        "nfact_dr": {},
    }
    update_nfact_args(fresh_pipeline_state)
    assert fresh_pipeline_state["nfact_pp"]["outdir"] == expected_outdir


def test_nfact_pipeline_main_end_to_end_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Function to test nfact_pipeline_main coordinator execution with mocked module runners.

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
    study_output_dir = tmp_path / "study_output"
    study_output_dir.mkdir()

    subjects_file = tmp_path / "subjects.sublist"
    subjects_file.write_text("/data/sub-01\n/data/sub-02\n")

    pipeline_config = {
        "global_input": {
            "list_of_subjects": str(subjects_file),
            "outdir": str(study_output_dir),
            "folder_name": "nfact_run",
            "seed": ["left.surf.gii", "right.surf.gii"],
            "overwrite": True,
            "pp_skip": True,
            "dr_skip": False,
            "qc_skip": False,
        },
        "cluster": {
            "cluster_ram": "30",
            "cluster_time": "120",
            "cluster_qos": None,
            "cluster_queue": None,
            "gpu": False,
        },
        "nfact_pp": {
            "file_tree": False,
            "roi": ["left.roi.gii", "right.roi.gii"],
            "warps": ["std2diff.nii.gz"],
            "bpx_path": "bpx",
            "n_cores": False,
        },
        "nfact_decomp": {
            "dim": 10,
            "algo": "NMF",
            "roi": False,
        },
        "nfact_dr": {
            "n_cores": False,
        },
        "nfact_qc": {
            "threshold": 2,
        },
    }
    config_file_path = tmp_path / "pipeline.config"
    config_file_path.write_text(json.dumps(pipeline_config))

    mock_cli_args = {
        "input": {
            "config": str(config_file_path),
            "pp_skip": True,
            "dr_skip": False,
            "qc_skip": False,
            "overwrite": True,
        }
    }
    monkeypatch.setattr("NFACT.pipeline.__main__.nfact_args", lambda: mock_cli_args)

    pp_called = []
    decomp_called = []
    qc_called = []
    dr_called = []

    monkeypatch.setattr(
        "NFACT.pipeline.__main__.nfact_pp_main",
        lambda args: pp_called.append(True),
    )
    monkeypatch.setattr(
        "NFACT.pipeline.__main__.nfact_decomp_main",
        lambda args: decomp_called.append(True),
    )
    monkeypatch.setattr(
        "NFACT.pipeline.__main__.nfactQc_main",
        lambda args: qc_called.append(True),
    )
    monkeypatch.setattr(
        "NFACT.pipeline.__main__.nfact_dr_main",
        lambda args: dr_called.append(True),
    )

    nfact_pp_stage_dir = study_output_dir / "nfact_run" / "nfact_pp"
    nfact_pp_stage_dir.mkdir(parents=True)

    with pytest.raises(SystemExit) as exit_pipeline:
        pipeline_main_module.nfact_pipeline_main()
    assert exit_pipeline.value.code == 0

    assert len(pp_called) == 0  # pp_skip is True
    assert len(decomp_called) == 1
    assert len(qc_called) == 1
    assert len(dr_called) == 1


def run_command_line_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_arguments: list
) -> dict:
    """
    Function to run nfact from command line arguments with the stages mocked.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.
    monkeypatch: pytest.MonkeyPatch
        Pytest monkeypatch fixture.
    extra_arguments: list
        Arguments to add to the subject list, outdir and dim.

    Returns
    -------
    dict: dictionary
        Arguments each stage that ran was called with.
    """
    subjects_file = tmp_path / "subjects.sublist"
    subjects_file.write_text("/data/sub-01\n/data/sub-02\n")
    (tmp_path / "nfact" / "nfact_pp").mkdir(parents=True)
    command = ["nfact", "-l", str(subjects_file), "-o", str(tmp_path), "-d", "10"]
    monkeypatch.setattr("sys.argv", command + extra_arguments)

    stage_arguments = {}
    for stage in ("nfact_pp", "nfact_decomp", "nfactQc", "nfact_dr"):
        monkeypatch.setattr(
            f"NFACT.pipeline.__main__.{stage}_main",
            lambda args, stage=stage: stage_arguments.update({stage: args}),
        )
    with pytest.raises(SystemExit) as exit_pipeline:
        pipeline_main_module.nfact_pipeline_main()
    stage_arguments["exit_code"] = exit_pipeline.value.code
    return stage_arguments


def test_command_line_pp_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Function to test nfact --pp_skip runs from the command line without nfact_pp inputs.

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
    stages = run_command_line_pipeline(tmp_path, monkeypatch, ["--pp_skip"])
    assert stages["exit_code"] == 0
    assert "nfact_pp" not in stages
    assert stages["nfact_decomp"]["dim"] == "10"
    assert stages["nfactQc"]["threshold"] == [1, 2]
    assert stages["nfact_decomp"]["roi"] is False
    assert stages["nfact_dr"]["n_cores"] is False


def test_command_line_volume_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Function to test nfact runs from the command line with volume seeds and no ROI.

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
    nfact_pp_inputs = ["-s", "seed.nii.gz", "-w", "std2diff.nii.gz", "-b", "bedpostX"]
    stages = run_command_line_pipeline(tmp_path, monkeypatch, nfact_pp_inputs)
    assert stages["exit_code"] == 0
    assert stages["nfact_pp"]["seed"] == ["seed.nii.gz"]
    assert stages["nfact_decomp"]["roi"] is False


def test_decomp_number_arguments_as_strings() -> None:
    """
    Function to test nfact_decomp takes the number defaults the pipeline and
    config files give as strings.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    decomp_args = {**create_config()["nfact_decomp"], "dim": "10", "algo": "nmf"}
    processed_args = process_command_args(decomp_args)
    assert processed_args["iterations"] == 20
    assert processed_args["n_cores"] == 1
    with pytest.raises(SystemExit) as exit_error:
        process_command_args({**decomp_args, "n_cores": "many"})
    assert exit_error.value.code == 1


def test_command_line_file_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Function to test nfact --file_tree runs from the command line without seeds,
    warps or bedpostX.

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
    stages = run_command_line_pipeline(tmp_path, monkeypatch, ["--file_tree", "hcp"])
    assert stages["exit_code"] == 0
    assert stages["nfact_pp"]["file_tree"] == "hcp"
    # Probtrackx calls int() on n_cores
    assert int(stages["nfact_pp"]["n_cores"]) == 0
    expected_roi = str(tmp_path / "nfact" / "nfact_pp" / "roi_for_decomp.txt")
    assert stages["nfact_decomp"]["roi"] == expected_roi


def test_command_line_still_needs_pp_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Function to test nfact without seeds, a filetree or --pp_skip still errors.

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
    assert run_command_line_pipeline(tmp_path, monkeypatch, []) == {"exit_code": 1}


def test_command_line_qc_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Function to test nfact --threshold reaches nfact_Qc.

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
    stages = run_command_line_pipeline(
        tmp_path, monkeypatch, ["--pp_skip", "--threshold", "1.5", "3"]
    )
    assert stages["nfactQc"]["threshold"] == [1.5, 3]


def test_command_line_bad_qc_threshold_stops_before_decomp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Function to test an unusable threshold errors before any stage runs.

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
    stages = run_command_line_pipeline(
        tmp_path, monkeypatch, ["--pp_skip", "--threshold", "1", "nan"]
    )
    assert stages == {"exit_code": 1}


def test_command_line_cluster_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Function to test nfact passes the cluster arguments on the
    command line to nfact_pp and nfact_dr.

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
    nfact_pp_inputs = ["-s", "seed.nii.gz", "-w", "std2diff.nii.gz", "-b", "bedpostX"]
    cluster_arguments = ["-C", "-cq", "gpuq", "-cr", "30", "-ct", "90", "-cqos", "fast"]
    stages = run_command_line_pipeline(
        tmp_path, monkeypatch, nfact_pp_inputs + cluster_arguments
    )
    assert stages["exit_code"] == 0
    for stage in ("nfact_pp", "nfact_dr"):
        assert stages[stage]["cluster"] is True
        assert stages[stage]["cluster_queue"] == "gpuq"
        assert stages[stage]["cluster_ram"] == "30"
        assert stages[stage]["cluster_time"] == "90"
        assert stages[stage]["cluster_qos"] == "fast"


def test_command_line_no_cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Function to test nfact runs locally, with no queue, when no
    cluster arguments are given.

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
    stages = run_command_line_pipeline(tmp_path, monkeypatch, ["--pp_skip"])
    assert stages["nfact_dr"]["cluster"] is False
    assert stages["nfact_dr"]["cluster_queue"] is None


@pytest.mark.parametrize(
    "nfact_pp_inputs",
    [
        ["--pp_skip"],
        ["--pp_skip", "-r", "medial_wall.gii"],
        ["-f", "hcp"],
        ["-s", "seed.gii", "-w", "warp.nii.gz", "-b", "bpx", "-r", "medial_wall.gii"],
    ],
)
def test_command_line_rf_decomp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nfact_pp_inputs: list
) -> None:
    """
    Function to test --rf_decomp is the ROI file nfact_decomp and nfact_dr use
    and does not change the nfact_pp ROIs.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.
    monkeypatch: pytest.MonkeyPatch
        Pytest monkeypatch fixture.
    nfact_pp_inputs: list
        nfact_pp arguments.

    Returns
    -------
    None
    """
    roi_path = tmp_path / "my_rois.txt"
    roi_path.write_text("/data/medial_wall.gii\n")
    stages = run_command_line_pipeline(
        tmp_path, monkeypatch, nfact_pp_inputs + ["-rf", str(roi_path)]
    )
    assert stages["exit_code"] == 0
    assert stages["nfact_decomp"]["roi"] == str(roi_path)
    assert stages["nfact_dr"]["roi"] == str(roi_path)
    if "nfact_pp" in stages:
        expected = ["medial_wall.gii"] if "-r" in nfact_pp_inputs else False
        assert stages["nfact_pp"]["roi"] == expected


def test_command_line_rf_decomp_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Function to test a missing --rf_decomp file stops nfact
    before any stage runs.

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
    stages = run_command_line_pipeline(
        tmp_path, monkeypatch, ["-f", "hcp", "-rf", str(tmp_path / "missing.txt")]
    )
    assert stages == {"exit_code": 1}


@pytest.mark.parametrize("gpu", [True, False])
def test_command_line_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gpu: bool
) -> None:
    """
    Function to test nfact --gpu reaches every stage that can use a GPU.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.
    monkeypatch: pytest.MonkeyPatch
        Pytest monkeypatch fixture.
    gpu: bool
        If --gpu is given.

    Returns
    -------
    None
    """
    nfact_pp_inputs = ["-s", "seed.nii.gz", "-w", "std2diff.nii.gz", "-b", "bedpostX"]
    stages = run_command_line_pipeline(
        tmp_path, monkeypatch, nfact_pp_inputs + (["--gpu"] if gpu else [])
    )
    assert stages["exit_code"] == 0
    for stage in ("nfact_pp", "nfact_decomp", "nfact_dr"):
        assert stages[stage]["gpu"] is gpu
