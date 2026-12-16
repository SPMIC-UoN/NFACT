"""
Tests for keeping the group average matrix sparse through NMF.
"""

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps

from NFACT.base.setup import previous_matrix
from NFACT.decomp.decomposition.matrix_handling import (
    SPARSE_DENSITY_LIMIT,
    average_matrix_file,
    avg_fdt,
    load_previous_matrix,
    prepare_matrix,
    save_average_matrix,
    saved_averaging,
)
from NFACT.decomp.decomposition.nmf_runs import nmf_decomp
from NFACT.decomp.decomposition.sso.nmfsso import NMFsso
from NFACT.decomp.decomposition.sso.sso_functions import cumulative_variance

SHAPE = (4, 5)


def write_subject(folder: Path, elements: dict, waytotal: float) -> str:
    """
    Function to write a probtrackx style fdt_matrix2.dot
    (1-indexed row col value, then a shape line) and waytotal.

    Parameters
    ----------
    folder: Path
        subject folder
    elements: dict
        {(row, col): streamline count}, 0-indexed
    waytotal: float
        waytotal for the subject

    Returns
    -------
    str: string
        path to fdt_matrix2.dot
    """
    folder.mkdir(parents=True)
    lines = [f"{row + 1} {col + 1} {value}" for (row, col), value in elements.items()]
    lines.append(f"{SHAPE[0]} {SHAPE[1]} 0")
    (folder / "fdt_matrix2.dot").write_text("\n".join(lines) + "\n")
    (folder / "waytotal").write_text(f"{waytotal}\n")
    return str(folder / "fdt_matrix2.dot")


@pytest.fixture
def three_subjects(tmp_path: Path) -> list:
    """
    Three subjects with overlapping elements: (0, 0) in all
    three, (1, 1) in two, (2, 2) in one only.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    list: list object
        paths to the fdt_matrix2.dot files
    """
    return [
        write_subject(tmp_path / "sub-1", {(0, 0): 10, (1, 1): 4, (2, 2): 1}, 1e8),
        write_subject(tmp_path / "sub-2", {(0, 0): 20, (1, 1): 6}, 2e8),
        write_subject(tmp_path / "sub-3", {(0, 0): 30}, 1e8),
    ]


def test_average_keeps_union(three_subjects: list) -> None:
    """
    Every element seen in any subject is kept, each
    scaled by 1e8/waytotal then averaged.

    Parameters
    ----------
    three_subjects: list
        paths to the subjects' matrices

    Returns
    -------
    None
    """
    average = avg_fdt(three_subjects, "mean")
    assert sps.isspmatrix_csr(average) and average.dtype == np.float32
    expected = np.zeros(SHAPE)
    expected[0, 0] = (10 + 20 / 2 + 30) / 3
    expected[1, 1] = (4 + 6 / 2) / 3
    expected[2, 2] = 1 / 3
    np.testing.assert_allclose(average.toarray(), expected, rtol=1e-6)


def test_weighted_average_scales_by_subject_fraction(three_subjects: list) -> None:
    """
    Weighted averaging multiplies each element's mean by the
    fraction of subjects with a non-zero value there, keeps
    the same non-zeros as the mean and sets none to zero.

    Parameters
    ----------
    three_subjects: list
        paths to the subjects' matrices

    Returns
    -------
    None
    """
    mean_average = avg_fdt(three_subjects, "mean")
    weighted = avg_fdt(three_subjects)
    assert sps.isspmatrix_csr(weighted) and weighted.dtype == np.float32
    expected = np.zeros(SHAPE)
    expected[0, 0] = (10 + 20 / 2 + 30) / 3 * 3 / 3
    expected[1, 1] = (4 + 6 / 2) / 3 * 2 / 3
    expected[2, 2] = 1 / 3 * 1 / 3
    np.testing.assert_allclose(weighted.toarray(), expected, rtol=1e-6)
    assert weighted.nnz == mean_average.nnz == 3


def test_unknown_averaging_exits(three_subjects: list) -> None:
    """
    An averaging method other than mean or weight exits.

    Parameters
    ----------
    three_subjects: list
        paths to the subjects' matrices

    Returns
    -------
    None
    """
    with pytest.raises(SystemExit):
        avg_fdt(three_subjects, "median")


def test_saved_averaging_is_recorded(tmp_path: Path) -> None:
    """
    The averaging method is saved next to the matrix (weight
    by default), and a folder without the record (older runs)
    reads as mean.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    assert saved_averaging(str(tmp_path)) == "mean"
    average = sps.random(
        10, 8, density=0.2, format="csr", random_state=3, dtype=np.float32
    )
    save_average_matrix(average, str(tmp_path), "mean")
    assert saved_averaging(str(tmp_path)) == "mean"
    save_average_matrix(average, str(tmp_path))
    assert saved_averaging(str(tmp_path)) == "weight"


def test_prepare_matrix_chooses_sparse_or_dense() -> None:
    """
    Matrices at most SPARSE_DENSITY_LIMIT dense stay sparse,
    denser ones become dense float32 arrays.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    generator = np.random.default_rng(0)
    sparse_input = sps.random(
        100, 80, density=SPARSE_DENSITY_LIMIT / 2, format="csr", random_state=1
    )
    prepared = prepare_matrix(sparse_input)
    assert sps.isspmatrix_csr(prepared) and prepared.dtype == np.float32

    dense_input = sps.csr_matrix(generator.random((100, 80)))
    prepared = prepare_matrix(dense_input)
    assert isinstance(prepared, np.ndarray) and prepared.dtype == np.float32
    np.testing.assert_allclose(prepared, dense_input.toarray(), rtol=1e-6)


def test_save_and_load_average(tmp_path: Path) -> None:
    """
    Sparse averages save as .npz and dense as .npy; saving
    one format removes the other so only one is ever loaded.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    sparse_average = sps.random(
        30, 20, density=0.1, format="csr", random_state=2, dtype=np.float32
    )
    save_average_matrix(sparse_average, str(tmp_path))
    assert average_matrix_file(str(tmp_path)).endswith("average_matrix2.npz")
    loaded = load_previous_matrix(average_matrix_file(str(tmp_path)))
    assert sps.isspmatrix_csr(loaded)
    np.testing.assert_array_equal(loaded.toarray(), sparse_average.toarray())
    assert previous_matrix(str(tmp_path))[1].endswith("average_matrix2.npz")

    dense_average = sparse_average.toarray()
    save_average_matrix(dense_average, str(tmp_path))
    assert not (tmp_path / "average_matrix2.npz").exists()
    assert average_matrix_file(str(tmp_path)).endswith("average_matrix2.npy")
    np.testing.assert_array_equal(
        load_previous_matrix(average_matrix_file(str(tmp_path))), dense_average
    )


def sparse_low_rank(density: float = 0.15) -> sps.csr_matrix:
    """
    Non-negative low rank matrix with most elements set to zero.

    Parameters
    ----------
    density: float
        fraction of elements kept

    Returns
    -------
    sps.csr_matrix
        float32 sparse matrix
    """
    generator = np.random.default_rng(3)
    low_rank = generator.gamma(1.0, size=(150, 4)) @ generator.gamma(0.5, size=(4, 120))
    mask = generator.random(low_rank.shape) < density
    return sps.csr_matrix(low_rank * mask, dtype=np.float32)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not pytest.importorskip("torch").cuda.is_available(),
                reason="no CUDA device",
            ),
        ),
    ],
)
def test_gpu_solver_sparse_matches_dense(device: str) -> None:
    """
    The GPU solver gives the same factors from a sparse
    matrix as from the same matrix dense.

    Parameters
    ----------
    device: str
        torch device

    Returns
    -------
    None
    """
    pytest.importorskip("torch")
    from NFACT.decomp.decomposition.gpu_nmf import float32_gpu_nmf

    matrix = sparse_low_rank()
    generator = np.random.default_rng(4)
    grey_init = generator.random((matrix.shape[0], 4)).astype(np.float32)
    white_init = generator.random((4, matrix.shape[1])).astype(np.float32)
    results = [
        float32_gpu_nmf(
            data,
            n_components=4,
            l1_penalty=0.01,
            l2_penalty=0.01,
            max_iter=50,
            tol=0,
            grey_init=grey_init,
            white_init=white_init,
            device=device,
        )
        for data in (matrix, matrix.toarray())
    ]
    for key in ("grey_components", "white_components"):
        np.testing.assert_allclose(
            results[0][key], results[1][key], rtol=1e-3, atol=1e-5
        )
    assert results[0]["n_iter"] == results[1]["n_iter"]


def test_cumulative_variance_sparse_matches_dense() -> None:
    """
    Variance explained is the same for a sparse matrix
    and the same matrix dense.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    matrix = sparse_low_rank()
    generator = np.random.default_rng(5)
    grey = generator.random((matrix.shape[0], 4)).astype(np.float32)
    white = generator.random((4, matrix.shape[1])).astype(np.float32)
    sparse_result = cumulative_variance(matrix, grey, white)
    dense_result = cumulative_variance(matrix.toarray(), grey, white)
    np.testing.assert_allclose(
        sparse_result["cumulative_r2"], dense_result["cumulative_r2"], rtol=1e-4
    )


def test_cpu_nmf_and_parallel_sso_accept_sparse() -> None:
    """
    scikit-learn NMF and the parallel NMF-sso run on a
    sparse matrix.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    matrix = sparse_low_rank()
    parameters = {
        "n_components": 4,
        "init": "random",
        "alpha_W": 0.0,
        "l1_ratio": 1,
        "max_iter": 50,
        "random_state": 0,
    }
    result = nmf_decomp(parameters, matrix)
    assert result["grey_components"].shape == (matrix.shape[0], 4)
    assert result["white_components"].shape == (4, matrix.shape[1])

    sso_results = NMFsso(matrix, 2, parameters, n_jobs=2).run()
    assert len(sso_results["grey"]) == 2
    assert sso_results["white"][0].shape == (4, matrix.shape[1])
