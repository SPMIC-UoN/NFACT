"""
Non-negative matrix factorisation on the GPU in float32.

This replaces torchnmf's NMF.fit for NFACT's model (Frobenius loss with
L1/L2 penalties). The algorithm is the same: random |N(0, 1)|
initialisation, multiplicative updates of the white matter factor then
the grey matter factor, and a loss check every 10 iterations. The
difference is memory. torchnmf builds the full seeds x tract
reconstruction on every update, which does not fit in float32 on a
20 GB GPU for a typical NFACT matrix, so NFACT ran it in bfloat16.
bfloat16 has an 8-bit mantissa, which made the loss change in coarse
steps and stopped the fit early with less reproducible components.

Here the reconstruction is never formed. The updates only need
matrix @ white, matrix.T @ grey and two rank x rank Gram matrices, and
the Frobenius loss uses the trace identity
||V - G W||^2 = ||V||^2 - 2 tr(G^T V W^T) + tr((G^T G)(W W^T)),
so the GPU holds the matrix in float32 plus the two factors.

A SciPy sparse matrix is held on the GPU in CSR form, together with its
transpose so both products are sparse @ dense. This uses 16 bytes per
non-zero (float32 values and int32 column indices, twice), which is less
than the dense 4 bytes per element when under a quarter of the matrix is
non-zero.
"""

import numpy as np

BYTES_PER_NORM_CHUNK = 2**28


def matrix_squared_norm(matrix_tensor: object) -> float:
    """
    Squared Frobenius norm of a GPU matrix, summed
    in float64 over blocks of rows to bound memory.

    Parameters
    ----------
    matrix_tensor: torch.Tensor
        2D float32 tensor

    Returns
    -------
    float
        sum of squared elements
    """
    import torch

    n_rows, n_cols = matrix_tensor.shape
    rows_per_chunk = max(1, BYTES_PER_NORM_CHUNK // (8 * max(n_cols, 1)))
    total = torch.zeros((), dtype=torch.float64, device=matrix_tensor.device)
    for start in range(0, n_rows, rows_per_chunk):
        block = matrix_tensor[start : start + rows_per_chunk].double()
        total += torch.sum(block.square_())
    return float(total)


def sparse_to_torch(sparse_matrix: object, device: str) -> object:
    """
    Copy a SciPy sparse matrix to a torch CSR
    tensor in float32, with int32 indices when
    they fit.

    Parameters
    ----------
    sparse_matrix: scipy.sparse matrix
        matrix to copy
    device: str
        torch device

    Returns
    -------
    torch.Tensor
        sparse CSR tensor
    """
    import warnings
    import torch
    import scipy.sparse as sps

    warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
    csr = sps.csr_matrix(sparse_matrix, dtype=np.float32)
    csr.sum_duplicates()
    index_dtype = torch.int32 if csr.nnz < 2**31 - 1 else torch.int64
    return torch.sparse_csr_tensor(
        torch.as_tensor(csr.indptr).to(index_dtype),
        torch.as_tensor(csr.indices).to(index_dtype),
        torch.as_tensor(csr.data),
        size=csr.shape,
        dtype=torch.float32,
        device=device,
    )


def matrix_on_device(matrix: object, device: str) -> tuple:
    """
    Put the matrix on the device for NMF.

    Parameters
    ----------
    matrix: np.ndarray or scipy.sparse matrix
        seeds x tract connectivity matrix
    device: str
        torch device

    Returns
    -------
    tuple
        the matrix, its transpose (for
        matrix.T @ grey) and its squared
        Frobenius norm
    """
    import torch
    import scipy.sparse as sps

    if sps.issparse(matrix):
        values = np.asarray(sps.csr_matrix(matrix).data, dtype=np.float64)
        return (
            sparse_to_torch(matrix, device),
            sparse_to_torch(sps.csr_matrix(matrix).T, device),
            float(np.dot(values, values)),
        )
    data = torch.as_tensor(matrix, dtype=torch.float32).to(device)
    return data, data.T, matrix_squared_norm(data)


def frobenius_loss(
    matrix_norm: float,
    matrix_times_white: object,
    grey_factor: object,
    white_factor: object,
) -> float:
    """
    Frobenius norm of the residual, ||V - G W^T||,
    without forming the reconstruction.

    Parameters
    ----------
    matrix_norm: float
        squared Frobenius norm of the matrix
    matrix_times_white: torch.Tensor
        matrix @ white_factor (seeds x rank)
    grey_factor: torch.Tensor
        seeds x rank grey matter factor
    white_factor: torch.Tensor
        tract x rank white matter factor

    Returns
    -------
    float
        residual Frobenius norm
    """
    import torch

    cross_term = torch.sum(grey_factor * matrix_times_white, dtype=torch.float64)
    gram_term = torch.sum(
        (grey_factor.T @ grey_factor) * (white_factor.T @ white_factor),
        dtype=torch.float64,
    )
    squared_residual = matrix_norm - 2 * float(cross_term) + float(gram_term)
    return float(np.sqrt(max(squared_residual, 0.0)))


def float32_gpu_nmf(
    matrix: np.ndarray,
    n_components: int,
    l1_penalty: float,
    l2_penalty: float = 0.0,
    max_iter: int = 200,
    tol: float = 1e-4,
    grey_init: np.ndarray = None,
    white_init: np.ndarray = None,
    device: str = "cuda",
) -> dict:
    """
    Frobenius NMF with L1/L2 penalties by multiplicative
    updates, in float32 on the GPU.

    Matches torchnmf's NMF.fit(beta=2, alpha, l1_ratio):
    |randn| initialisation (white matter factor drawn first),
    white then grey update each iteration, the penalties added
    to the update denominator, float32 eps, and a stop when the
    relative fall in loss over 10 iterations is below tol.

    Parameters
    ----------
    matrix: np.ndarray or scipy.sparse matrix
        seeds x tract connectivity matrix (non-negative).
        A sparse matrix stays sparse on the GPU.
    n_components: int
        number of components
    l1_penalty: float
        L1 penalty on both factors (alpha * l1_ratio)
    l2_penalty: float
        L2 penalty on both factors (alpha * (1 - l1_ratio))
    max_iter: int
        maximum number of iterations
    tol: float
        relative loss change that counts as converged
    grey_init: np.ndarray
        seeds x n_components initial grey matter factor.
        Random when None.
    white_init: np.ndarray
        n_components x tract initial white matter factor.
        Random when None.
    device: str
        torch device to run on

    Returns
    -------
    dict
        grey_components (seeds x n_components),
        white_components (n_components x tract)
        and n_iter
    """
    import torch

    eps = torch.finfo(torch.float32).eps
    n_seeds, n_tracts = matrix.shape
    if grey_init is None or white_init is None:
        white_factor = torch.randn(n_tracts, n_components).abs()
        grey_factor = torch.randn(n_seeds, n_components).abs()
    else:
        # Copy, so the in-place updates never write into the caller's arrays
        white_factor = torch.tensor(np.asarray(white_init).T)
        grey_factor = torch.tensor(np.asarray(grey_init))
    white_factor = white_factor.to(device=device, dtype=torch.float32).contiguous()
    grey_factor = grey_factor.to(device=device, dtype=torch.float32).contiguous()
    data, data_transposed, matrix_norm = matrix_on_device(matrix, device)

    with torch.no_grad():
        matrix_times_white = data @ white_factor
        loss_init = frobenius_loss(
            matrix_norm, matrix_times_white, grey_factor, white_factor
        )
        previous_loss = loss_init
        iteration = -1
        for iteration in range(max_iter):
            numerator = (data_transposed @ grey_factor).relu_().add_(eps)
            denominator = (white_factor @ (grey_factor.T @ grey_factor)).relu_()
            denominator.add_(eps).add_(l1_penalty)
            if l2_penalty > 0:
                denominator.add_(white_factor, alpha=l2_penalty)
            white_factor.mul_(numerator.div_(denominator))

            matrix_times_white = data @ white_factor
            numerator = matrix_times_white.relu().add_(eps)
            denominator = (grey_factor @ (white_factor.T @ white_factor)).relu_()
            denominator.add_(eps).add_(l1_penalty)
            if l2_penalty > 0:
                denominator.add_(grey_factor, alpha=l2_penalty)
            grey_factor.mul_(numerator.div_(denominator))

            if iteration % 10 == 9:
                loss = frobenius_loss(
                    matrix_norm, matrix_times_white, grey_factor, white_factor
                )
                if loss_init == 0 or (previous_loss - loss) / loss_init < tol:
                    break
                previous_loss = loss

    return {
        "grey_components": grey_factor.cpu().numpy(),
        "white_components": np.ascontiguousarray(white_factor.T.cpu().numpy()),
        "n_iter": iteration + 1,
    }
