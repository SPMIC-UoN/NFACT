import numpy as np
import os
from NFACT.base.utils import Timer, error_and_exit, colours, nprint
from NFACT.base.matrix_handling import load_single_matrix
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)


# Below this density the group matrix is kept sparse (CSR, float32 values
# and int32 indices: 8 bytes per non-zero, 16 on the GPU which also holds
# the transpose). Above it a dense float32 matrix (4 bytes per element)
# uses less memory and is faster to multiply.
SPARSE_DENSITY_LIMIT = 0.25
AVERAGE_MATRIX_NAME = "average_matrix2"
# Records how the saved group matrix was averaged, so a
# saved matrix is only reused for the same --averaging.
AVERAGING_FILE = "averaging.txt"
AVERAGING_METHODS = ("mean", "weight")


def process_fdt_matrix2(
    list_of_ptx_folds: list, group_mode: bool, averaging: str = "weight"
) -> object:
    """
    Function to get group average matrix

    Parameters
    ----------
    list_of_ptx_folds: list
        list of probtrackx folders
    group_mode: bool
        average across subjects (True)
        or load a single subject (False)
    averaging: str
        how to average across subjects,
        "mean" or "weight" (see avg_fdt)

    Returns
    -------
    fdt_matrix2: scipy.sparse.csr_matrix
       float32 fdt2 matrix either averaged
       across subjects or single subjects
    """
    list_of_fdt = [
        os.path.join(sub_folder, fname)
        for sub_folder in list_of_ptx_folds
        for fname in ("fdt_matrix2.dot", "fdt_matrix2.dot.lz4")
        if os.path.exists(os.path.join(sub_folder, fname))
    ]

    if group_mode:
        try:
            fdt_matrix2 = avg_fdt(list_of_fdt, averaging)
        except Exception as e:
            error_and_exit(False, f"Unable to load fdt_matrix2 due to {e}")
    if not group_mode:
        try:
            fdt_matrix2 = load_single_matrix(list_of_fdt[0]).tocsr()
            fdt_matrix2.eliminate_zeros()
            fdt_matrix2 = fdt_matrix2.astype(np.float32)
        except Exception as e:
            error_and_exit(False, f"Unable to load fdt_matrix2 due to {e}")
    return fdt_matrix2


def matrix_density(matrix: object) -> float:
    """
    Function to get the fraction of non-zero
    elements of a sparse or dense matrix.

    Parameters
    ----------
    matrix: object
        scipy sparse matrix or np.ndarray

    Returns
    -------
    float: float
        density
    """
    import scipy.sparse as sps

    n_elements = matrix.shape[0] * matrix.shape[1]
    if sps.issparse(matrix):
        return matrix.nnz / n_elements
    return np.count_nonzero(matrix) / n_elements


def prepare_matrix(matrix: object) -> object:
    """
    Function to choose how to hold the matrix
    for decomposition: sparse CSR float32 when
    at most SPARSE_DENSITY_LIMIT dense, otherwise
    a dense float32 array.

    Parameters
    ----------
    matrix: object
        scipy sparse matrix or np.ndarray

    Returns
    -------
    matrix: object
        scipy.sparse.csr_matrix or np.ndarray
    """
    import scipy.sparse as sps

    col = colours()
    density = matrix_density(matrix)
    keep_sparse = density <= SPARSE_DENSITY_LIMIT
    nprint(
        f"{col['pink']}Matrix density:{col['reset']} {100 * density:.2f}% "
        f"({'sparse' if keep_sparse else 'dense'})"
    )
    if keep_sparse:
        return sps.csr_matrix(matrix, dtype=np.float32)
    if sps.issparse(matrix):
        return matrix.toarray().astype(np.float32)
    return np.asarray(matrix, dtype=np.float32)


def average_matrix_file(directory: str) -> str:
    """
    Function to get the saved group average
    matrix in a directory: sparse .npz if
    present, otherwise dense .npy.

    Parameters
    ----------
    directory: str
        directory holding the matrix

    Returns
    -------
    str: string
        path to the matrix file
    """
    sparse_file = os.path.join(directory, f"{AVERAGE_MATRIX_NAME}.npz")
    if os.path.exists(sparse_file):
        return sparse_file
    return os.path.join(directory, f"{AVERAGE_MATRIX_NAME}.npy")


def save_average_matrix(
    matrix: object, directory: str, averaging: str = "weight"
) -> None:
    """
    Function to save the group average matrix,
    sparse as .npz or dense as .npy, and how it
    was averaged. Removes a saved matrix in the
    other format so only one is ever loaded.

    Parameters
    ----------
    matrix: object
        scipy sparse matrix or np.ndarray
    directory: str
        directory to save to
    averaging: str
        how the matrix was averaged,
        "mean" or "weight"

    Returns
    -------
    None
    """
    import scipy.sparse as sps

    try:
        for extension in ("npz", "npy"):
            old_file = os.path.join(directory, f"{AVERAGE_MATRIX_NAME}.{extension}")
            if os.path.exists(old_file):
                os.remove(old_file)
        if sps.issparse(matrix):
            sps.save_npz(
                os.path.join(directory, f"{AVERAGE_MATRIX_NAME}.npz"),
                matrix,
                compressed=False,
            )
        else:
            np.save(os.path.join(directory, f"{AVERAGE_MATRIX_NAME}.npy"), matrix)
        with open(os.path.join(directory, AVERAGING_FILE), "w") as averaging_file:
            averaging_file.write(f"{averaging}\n")
    except Exception as e:
        error_and_exit(False, f"Unable to save matrix due to {e}")


def saved_averaging(directory: str) -> str:
    """
    Function to get how the saved group
    matrix in a directory was averaged.
    Matrices saved before the averaging
    was recorded used the mean, so a folder
    without the record reads as "mean".

    Parameters
    ----------
    directory: str
        directory holding the matrix

    Returns
    -------
    str: string
        "mean" or "weight"
    """
    averaging_path = os.path.join(directory, AVERAGING_FILE)
    if not os.path.exists(averaging_path):
        return "mean"
    with open(averaging_path) as averaging_file:
        return averaging_file.read().strip() or "mean"


def load_previous_matrix(path: str) -> object:
    """
    Function to load previous matrix.

    Parameters
    ----------
    path: str
       path to matrix (.npz sparse or .npy dense)

    Returns
    -------
    matrix: object
        fdt2 matrix, or None if it
        cannot be read
    """

    try:
        if path.endswith(".npz"):
            import scipy.sparse as sps

            return sps.load_npz(path).tocsr()
        return np.load(os.path.join(path))
    except Exception:
        col = colours()
        nprint(
            f"{col['pink']}Error:{col['reset']} Unable to read previous matrix. Averaging"
        )
        return None


def avg_fdt(list_of_matfiles: list, averaging: str = "weight") -> object:
    """
    Function to create a group average
    matrix. Each subject's matrix is scaled
    by 1e8/waytotal before averaging.

    "mean" is the element-wise mean across
    subjects. "weight" multiplies that mean
    by the fraction of subjects with a
    non-zero value at each element, so a
    connection found in every subject keeps
    its mean and one found in a single
    subject is scaled by 1/N. No element is
    set to zero by the weighting.

    Parameters
    ----------
    list_of_matfiles: list
        list of matricies
        for the group.
    averaging: str
        "weight" (default) or "mean".

    Returns
    -------
    sparse_matrix: scipy.sparse.csr_matrix
        float32 group average matrix.
    """
    from tqdm import tqdm

    error_and_exit(
        averaging in AVERAGING_METHODS,
        f"Averaging must be one of {', '.join(AVERAGING_METHODS)}, not {averaging}",
    )
    n_subjects = len(list_of_matfiles)
    sparse_matrix = None
    presence = None
    for matrix in tqdm(list_of_matfiles, colour="magenta", unit=" Per matrix"):
        mat = load_single_matrix(matrix).tocsr()
        mat.eliminate_zeros()
        sparse_matrix = mat if sparse_matrix is None else sparse_matrix + mat
        if averaging == "weight":
            # Count subjects per element with the same sparsity pattern
            subject_presence = mat.astype(np.float32, copy=True)
            subject_presence.data[:] = 1
            presence = (
                subject_presence if presence is None else presence + subject_presence
            )
            del subject_presence
        del mat
    sparse_matrix = (sparse_matrix / n_subjects).tocsr()
    if averaging == "weight":
        sparse_matrix = sparse_matrix.multiply(presence / n_subjects).tocsr()
        del presence
    return sparse_matrix.astype(np.float32)


def demean(matrix: np.array, axis: int = 0) -> np.ndarray:
    """
    Function to demean a matrix

    Parameters
    ----------
    matrix: np.array
        matrix
    axis: int
        which axis to calculate
        the mean from
    """
    return matrix - np.mean(matrix, axis=axis, keepdims=True)


def melodic_incremental_group_pca(
    fdt_matrix: np.array, n_dim: int = 1000, d_pca: int = 1000, keep_mean: bool = False
) -> np.ndarray:
    """
    Function wrapper around matrix_MIGP.

    Parameters
    ----------
    fdt_matrix: np.array,
        Should be wide i.e. nxN where N bigger than n t
        fdt_matrix is made of column blocks, each block is
        one 'subject', and 'time' is the column dimension
    n_dim: int
        number of dimensions that fdt_matrix is split into.
        Default is 1000.
    d_pca: int
        maximum number of prinicple components kept
        (set to n_dim if larger than n_dim) Default is 1000.


    Returns
    -------
    pca_matrix: np.array
        matrix that has been reduced.

    """

    migpa_timer = Timer()
    migpa_timer.tic()
    col = colours()
    nprint(f"{col['purple']}\nPerforming PCA (MIGP){col['reset']}")
    nprint("WARNING THIS CAN TAKE A VERY LONG TIME")
    if keep_mean:
        matrix_mean = np.mean(fdt_matrix, axis=1, keepdims=True)

    if d_pca > n_dim:
        d_pca = n_dim

    pca_matrix = matrix_migp(fdt_matrix, n_dim, d_pca)

    if keep_mean:
        pca_matrix = pca_matrix + matrix_mean

    nprint(f"Old matrix size {fdt_matrix.shape[0]}x{fdt_matrix.shape[1]}")
    nprint(f"New matrix size now {pca_matrix.shape[0]}x{pca_matrix.shape[1]}")
    nprint(f"MIGP finished in {migpa_timer.toc()} secs.\n")
    return pca_matrix


def matrix_migp(
    fdt_matrix: np.ndarray,
    n_dim: int = 1000,
    d_pca: int = 1000,
) -> np.ndarray:
    """
    Function to apply
    MELODIC's Incremental Group-PCA dimensionality to
    a given matrix.

    Parameters
    ----------
    fdt_matrix: np.array,
        Should be wide i.e. nxN where N bigger than n t
        fdt_matrix is made of column blocks, each block is
        one 'subject', and 'time' is the column dimension
    n_dim: int
        number of dimensions that fdt_matrix is split into.
        Default is 1000.
    d_pca: int
        maximum number of prinicple components kept
        (set to n_dim if larger than n_dim) Default is 1000.


    Returns
    -------
    pca_matrix: np.array
        matrix that has been reduced.
    """
    from tqdm import tqdm
    from scipy.linalg import eigh
    from scipy.sparse.linalg import eigsh

    random_idx = np.random.permutation(fdt_matrix.shape[1])
    shuffled_column = fdt_matrix[:, random_idx]
    intermediary_matrix = None

    for matrix_index in tqdm(range(0, fdt_matrix.shape[1], n_dim), colour="magenta"):
        pca_matrix = shuffled_column[
            :, matrix_index : min(matrix_index + n_dim, fdt_matrix.shape[1] + 1)
        ].T

        if intermediary_matrix is not None:
            intermediary_matrix = np.concatenate(
                (intermediary_matrix, demean(pca_matrix)), axis=0
            )
        else:
            intermediary_matrix = demean(pca_matrix)

        k_to_compute = min(d_pca, n_dim)
        gram_matrix = intermediary_matrix @ intermediary_matrix.T
        if k_to_compute >= gram_matrix.shape[0]:
            # ARPACK cannot return every eigenpair. eigsh would fall back to
            # a dense eigh here anyway (with a RuntimeWarning), so call it
            # directly: same result, no warning.
            _, k_eignvectors = eigh(gram_matrix)
        else:
            _, k_eignvectors = eigsh(gram_matrix, k_to_compute)

        intermediary_matrix = k_eignvectors.T @ intermediary_matrix

    pca_matrix = intermediary_matrix[: min(intermediary_matrix.shape[0], d_pca), :].T

    return pca_matrix
