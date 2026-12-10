"""
Tests for the float32 GPU NMF solver (NFACT/decomp/decomposition/gpu_nmf.py).

The solver is plain torch, so these run on the CPU device and need no GPU.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from NFACT.decomp.decomposition import nmf_runs  # noqa: E402
from NFACT.decomp.decomposition.gpu_nmf import (  # noqa: E402
    float32_gpu_nmf,
    frobenius_loss,
    matrix_squared_norm,
)


def low_rank_matrix(
    n_seeds: int = 120, n_tracts: int = 90, rank: int = 5
) -> np.ndarray:
    """
    Non-negative low rank matrix plus a little noise.

    Parameters
    ----------
    n_seeds: int
        number of rows
    n_tracts: int
        number of columns
    rank: int
        true rank

    Returns
    -------
    np.ndarray
        float32 matrix
    """
    generator = np.random.default_rng(0)
    grey = generator.gamma(1.0, size=(n_seeds, rank))
    white = generator.gamma(0.5, size=(rank, n_tracts))
    noise = generator.uniform(0, 0.01, size=(n_seeds, n_tracts))
    return (grey @ white + noise).astype(np.float32)


def test_matrix_squared_norm_matches_numpy() -> None:
    """Chunked float64 norm equals the direct sum of squares."""
    matrix = low_rank_matrix()
    expected = float(np.sum(matrix.astype(np.float64) ** 2))
    assert matrix_squared_norm(torch.from_numpy(matrix)) == pytest.approx(
        expected, rel=1e-10
    )


def test_frobenius_loss_matches_direct_residual() -> None:
    """The trace identity gives the same residual norm as forming G W^T."""
    matrix = low_rank_matrix()
    generator = np.random.default_rng(1)
    grey = generator.random((matrix.shape[0], 4)).astype(np.float32)
    white = generator.random((matrix.shape[1], 4)).astype(np.float32)
    data = torch.from_numpy(matrix)
    loss = frobenius_loss(
        matrix_squared_norm(data),
        data @ torch.from_numpy(white),
        torch.from_numpy(grey),
        torch.from_numpy(white),
    )
    direct = np.linalg.norm(matrix.astype(np.float64) - grey @ white.T)
    assert loss == pytest.approx(direct, rel=1e-5)


def test_solver_fits_low_rank_matrix() -> None:
    """Shapes, non-negativity, dtype and a good fit on rank-5 data."""
    matrix = low_rank_matrix()
    torch.manual_seed(0)
    result = float32_gpu_nmf(
        matrix, n_components=5, l1_penalty=0.0, max_iter=500, tol=1e-8, device="cpu"
    )
    grey, white = result["grey_components"], result["white_components"]
    assert grey.shape == (120, 5)
    assert white.shape == (5, 90)
    assert grey.dtype == np.float32 and white.dtype == np.float32
    assert grey.min() >= 0 and white.min() >= 0
    relative_error = np.linalg.norm(matrix - grey @ white) / np.linalg.norm(matrix)
    assert relative_error < 0.05
    assert 1 <= result["n_iter"] <= 500


def test_solver_uses_given_initialisation() -> None:
    """With max_iter 0 the initialisation comes back unchanged."""
    matrix = low_rank_matrix()
    generator = np.random.default_rng(2)
    grey_init = generator.random((matrix.shape[0], 3)).astype(np.float32)
    white_init = generator.random((3, matrix.shape[1])).astype(np.float32)
    result = float32_gpu_nmf(
        matrix,
        n_components=3,
        l1_penalty=0.1,
        max_iter=0,
        grey_init=grey_init,
        white_init=white_init,
        device="cpu",
    )
    np.testing.assert_array_equal(result["grey_components"], grey_init)
    np.testing.assert_array_equal(result["white_components"], white_init)
    assert result["n_iter"] == 0


def test_one_update_matches_numpy() -> None:
    """One iteration equals the multiplicative update written out in numpy."""
    matrix = low_rank_matrix().astype(np.float64)
    generator = np.random.default_rng(4)
    grey = generator.random((matrix.shape[0], 3)) + 0.1
    white = generator.random((matrix.shape[1], 3)) + 0.1
    l1_penalty, l2_penalty = 0.3, 0.2
    eps = float(np.finfo(np.float32).eps)

    white_expected = white * (matrix.T @ grey + eps)
    white_expected /= white @ (grey.T @ grey) + eps + l1_penalty + l2_penalty * white
    grey_expected = grey * (matrix @ white_expected + eps)
    grey_expected /= (
        grey @ (white_expected.T @ white_expected)
        + eps
        + l1_penalty
        + l2_penalty * grey
    )

    result = float32_gpu_nmf(
        matrix,
        n_components=3,
        l1_penalty=l1_penalty,
        l2_penalty=l2_penalty,
        max_iter=1,
        grey_init=grey,
        white_init=white.T,
        device="cpu",
    )
    np.testing.assert_allclose(result["white_components"], white_expected.T, rtol=1e-4)
    np.testing.assert_allclose(result["grey_components"], grey_expected, rtol=1e-4)
    assert result["n_iter"] == 1


@pytest.mark.parametrize("l1_ratio", [1.0, 0.5])
def test_solver_matches_torchnmf(l1_ratio: float) -> None:
    """
    Same seed, same updates: matches torchnmf's NMF.fit in
    float32, including the random initialisation and stopping.

    Parameters
    ----------
    l1_ratio: float
        L1 share of the penalty (0.5 also tests the L2 term)

    Returns
    -------
    None
    """
    torchnmf = pytest.importorskip("torchnmf.nmf")
    matrix = low_rank_matrix()
    alpha, n_components = 0.1, 5

    torch.manual_seed(3)
    reference = torchnmf.NMF(
        W=(matrix.shape[1], n_components), H=(matrix.shape[0], n_components)
    )
    reference_iterations = reference.fit(
        torch.from_numpy(matrix), beta=2, alpha=alpha, l1_ratio=l1_ratio
    )

    torch.manual_seed(3)
    result = float32_gpu_nmf(
        matrix,
        n_components=n_components,
        l1_penalty=alpha * l1_ratio,
        l2_penalty=alpha * (1 - l1_ratio),
        device="cpu",
    )
    assert result["n_iter"] == reference_iterations
    np.testing.assert_allclose(
        result["grey_components"], reference.H.detach().numpy(), rtol=1e-3, atol=1e-5
    )
    np.testing.assert_allclose(
        result["white_components"],
        reference.W.detach().numpy().T,
        rtol=1e-3,
        atol=1e-5,
    )


def test_nmf_gpu_run_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    No free GPU: nmf_gpu_run hands over to the scikit-learn solver.

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest fixture

    Returns
    -------
    None
    """
    monkeypatch.setattr(nmf_runs, "find_free_gpu_uuid", lambda: None)
    called = {}

    def fake_cpu_nmf(
        parameters: dict,
        fdt_matrix: np.ndarray,
        W_mat: np.ndarray = None,
        H_mat: np.ndarray = None,
    ) -> dict:
        called["cpu"] = True
        return {"grey_components": None, "white_components": None}

    monkeypatch.setattr(nmf_runs, "nmf_decomp", fake_cpu_nmf)
    nmf_runs.nmf_gpu_run(
        {"n_components": 2, "alpha_W": 0.1, "l1_ratio": 1}, low_rank_matrix()
    )
    assert called["cpu"]


def test_nmf_gpu_run_passes_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    nmf_gpu_run maps the scikit-learn style parameters onto the solver.

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest fixture

    Returns
    -------
    None
    """
    from NFACT.decomp.decomposition import gpu_nmf

    monkeypatch.setattr(nmf_runs, "find_free_gpu_uuid", lambda: "GPU-test")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    received = {}

    def fake_solver(matrix: np.ndarray, **kwargs: dict) -> dict:
        received.update(kwargs)
        return {"grey_components": 1, "white_components": 2, "n_iter": 7}

    monkeypatch.setattr(gpu_nmf, "float32_gpu_nmf", fake_solver)
    parameters = {
        "n_components": 4,
        "alpha_W": 0.2,
        "l1_ratio": 0.75,
        "max_iter": 50,
        "tol": 1e-5,
    }
    out = nmf_runs.nmf_gpu_run(parameters, low_rank_matrix())
    assert out == {"grey_components": 1, "white_components": 2}
    assert received["n_components"] == 4
    assert received["l1_penalty"] == pytest.approx(0.15)
    assert received["l2_penalty"] == pytest.approx(0.05)
    assert received["max_iter"] == 50 and received["tol"] == 1e-5


def test_gpu_default_max_iter() -> None:
    """Default NMF parameters run 1000 iterations on the GPU, 200 on the CPU."""
    from NFACT.decomp.decomposition.matrix_decomposition import (
        GPU_NMF_MAX_ITER,
        get_parameters,
    )

    assert GPU_NMF_MAX_ITER == 1000
    assert get_parameters(None, "nmf", 10, gpu=True)["max_iter"] == 1000
    assert get_parameters(None, "nmf", 10, gpu=False)["max_iter"] == 200
    assert get_parameters(None, "nmf", 10)["max_iter"] == 200


def test_config_max_iter_wins_on_gpu() -> None:
    """A decomp config's max_iter is kept on the GPU."""
    from NFACT.decomp.decomposition.matrix_decomposition import get_parameters

    config = {"alpha_W": 0.1, "l1_ratio": 1, "max_iter": 300}
    assert get_parameters(config, "nmf", 10, gpu=True)["max_iter"] == 300
