from NFACT.base.utils import colours, nprint, error_and_exit
import numpy as np
import os
import lz4.frame


def comp_disk_save(
    component: np.ndarray,
    save_path: str,
    fail_message: str,
    matrix_name: str,
    to_exit: bool = False,
) -> None:
    """
    Function to save component to
    disk when image fail.

    Parameters
    ----------
    component: np.ndarray
        numpy array of component
    save_path: str
        Path to save matrix to
    fail_message: str
        message to print on fail
    matrix_name: str
        name of matrix
    to_exit: bool
        to exit on fail

    Returns
    -------
    None
    """
    col = colours()
    nprint(fail_message)
    nprint(f"{col['pink']}Saving Component to disk:{col['reset']} {save_path}")
    save_matrix(component, save_path, matrix_name)
    if to_exit:
        error_and_exit(False)


def normalise_components(grey_matter: np.array, white_matter: np.array) -> dict:
    """
    Normalise components.
    Useful for visulaization

    Parameters
    ----------
    grey_matter: np.array
        grey matter component
    white_matter: np.array
        white matter component

    Returns
    -------
    dict: dictionary.
        dictionary of normalised components
    """
    from sklearn.preprocessing import StandardScaler

    col = colours()
    nprint(f"{col['pink']}Normalising:{col['reset']} Components")

    return {
        "grey_matter": StandardScaler().fit_transform(grey_matter),
        "white_matter": StandardScaler().fit_transform(white_matter.T).T,
    }


def normalise_matrix(waytotal: str, matrix: object) -> np.ndarray:
    """
    Function to normalise matrix by waytotal

    Parameters
    ----------
    waytotal: str
        path to waytotal file
    matrix: object
        scipy csc_matrix

    Returns
    --------
    sparse matrix: object
        sparse matrix normalised by waytotal


    """
    waytotal = float(np.loadtxt(waytotal))
    return matrix.multiply(1e8 / waytotal)


# Files smaller than this are parsed in the main process,
# where starting worker processes would cost more than it saves.
PARALLEL_READ_MIN_BYTES = 256 * 1024**2
MAX_READ_WORKERS = 16


def available_cores() -> int:
    """
    Function to get the number of cores this
    process may use (respects cluster/cgroup
    CPU sets where the platform reports them).

    Parameters
    ----------
    None

    Returns
    -------
    int: int
        number of usable cores
    """
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def scratch_directory() -> str | None:
    """
    Function to pick where temporary
    matrix chunks are written. Uses
    /dev/shm (memory) when it exists,
    otherwise the system temporary
    directory.

    Parameters
    ----------
    None

    Returns
    -------
    str | None: str or None
        directory, or None for the
        system default
    """
    return "/dev/shm" if os.path.isdir("/dev/shm") else None


def chunk_offsets(text_file: str, n_chunks: int) -> list:
    """
    Function to split a text file into
    byte ranges that start and end on
    line boundaries.

    Parameters
    ----------
    text_file: str
        path to text file
    n_chunks: int
        number of chunks

    Returns
    -------
    list: list
        list of (start, end) byte offsets
    """
    size = os.path.getsize(text_file)
    bounds = [0]
    with open(text_file, "rb") as handle:
        for chunk_index in range(1, n_chunks):
            handle.seek(max(size * chunk_index // n_chunks, bounds[-1]))
            handle.readline()
            bounds.append(min(handle.tell(), size))
    bounds.append(size)
    return [(start, end) for start, end in zip(bounds[:-1], bounds[1:]) if end > start]


def parse_matrix_chunk(text_file: str, start: int, end: int, out_file: str) -> str:
    """
    Function to parse one byte range of
    an fdt_matrix2.dot file and save it
    as compact row, column and value
    arrays. Run in a worker process.

    Parameters
    ----------
    text_file: str
        path to the text matrix
    start: int
        first byte of the chunk
    end: int
        byte after the chunk
    out_file: str
        .npy file to save to

    Returns
    -------
    out_file: str
        the .npy file saved
    """
    import io

    with open(text_file, "rb") as handle:
        handle.seek(start)
        block = handle.read(end - start)
    parsed = np.loadtxt(io.BytesIO(block), ndmin=2)
    triplets = np.empty(
        len(parsed),
        dtype=[("row", np.int32), ("column", np.int32), ("value", np.float64)],
    )
    triplets["row"] = parsed[:, 0]
    triplets["column"] = parsed[:, 1]
    triplets["value"] = parsed[:, 2]
    np.save(out_file, triplets)
    return out_file


def parse_text_matrix(text_file: str, n_workers: int) -> tuple:
    """
    Function to parse a text fdt_matrix2.dot
    file in parallel worker processes.

    Parameters
    ----------
    text_file: str
        path to the text matrix
    n_workers: int
        number of worker processes

    Returns
    -------
    tuple: tuple
        rows, columns (int32, one-based
        as in the file) and values (float64)
    """
    import multiprocessing
    import tempfile
    from concurrent.futures import ProcessPoolExecutor

    chunks = chunk_offsets(text_file, n_workers)
    with tempfile.TemporaryDirectory(
        prefix="nfact_matrix_", dir=scratch_directory()
    ) as chunk_directory:
        with ProcessPoolExecutor(
            max_workers=len(chunks),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            chunk_files = list(
                pool.map(
                    parse_matrix_chunk,
                    [text_file] * len(chunks),
                    [start for start, _ in chunks],
                    [end for _, end in chunks],
                    [
                        os.path.join(chunk_directory, f"chunk_{index}.npy")
                        for index in range(len(chunks))
                    ],
                )
            )
        parts = [np.load(chunk_file) for chunk_file in chunk_files]
    return (
        np.concatenate([part["row"] for part in parts]),
        np.concatenate([part["column"] for part in parts]),
        np.concatenate([part["value"] for part in parts]),
    )


def read_matrix_triplets(matfile: str, n_workers: int = None) -> tuple:
    """
    Function to read an fdt matrix, .dot or
    .dot.lz4, as row, column and value arrays.
    Large files are parsed in parallel worker
    processes.

    Parameters
    ----------
    matfile: str
        path to file
    n_workers: int
        number of worker processes. Default
        is the usable cores, up to 16.
        1 parses in this process.

    Returns
    -------
    tuple: tuple
        rows, columns (int32, one-based
        as in the file) and values (float64).
        The last entry holds the matrix shape.
    """
    import shutil
    import tempfile

    if n_workers is None:
        n_workers = min(MAX_READ_WORKERS, available_cores())

    if matfile.endswith(".lz4"):
        with tempfile.TemporaryDirectory(
            prefix="nfact_matrix_", dir=scratch_directory()
        ) as decompress_directory:
            text_file = os.path.join(decompress_directory, "fdt_matrix2.dot")
            with lz4.frame.open(matfile, "rb") as compressed:
                with open(text_file, "wb") as decompressed:
                    shutil.copyfileobj(compressed, decompressed, 64 * 1024**2)
            return read_matrix_triplets(text_file, n_workers)

    if n_workers > 1 and os.path.getsize(matfile) >= PARALLEL_READ_MIN_BYTES:
        return parse_text_matrix(matfile, n_workers)

    parsed = np.loadtxt(matfile, ndmin=2)
    return (
        parsed[:, 0].astype(np.int32),
        parsed[:, 1].astype(np.int32),
        parsed[:, 2],
    )


def read_in_matrix(matfile: str) -> np.ndarray:
    """
    Function to load a single fdt matrix
    either from .dot or from a lz4.

    Parameters
    ----------
    matfile: str
       path to file

    Returns
    -------
    mat: np.ndarray
        n x 3 array of row, column, value
    """
    rows, columns, values = read_matrix_triplets(matfile)
    return np.column_stack([rows, columns, values]).astype(np.float64)


def load_single_matrix(matfile: str) -> object:
    """
    Function to load a single fdt matrix
    as a sparse matrix, normalised by
    waytotal (scaled by 1e8/waytotal).

    Parameters
    ----------
    matfile: str
       path to file

    Returns
    -------
    sparse_matrix: csr_matrix
       sparse matrix in csr_matrix
    """
    import scipy.sparse as sps

    rows, columns, values = read_matrix_triplets(matfile)
    shape = (int(rows[-1]), int(columns[-1]))
    waytotal = float(np.loadtxt(os.path.join(os.path.dirname(matfile), "waytotal")))
    values = values[:-1]
    values *= 1e8 / waytotal
    return sps.csr_matrix((values, (rows[:-1] - 1, columns[:-1] - 1)), shape=shape)


def load_fdt_matrix(matfile: str) -> np.ndarray:
    """
    Function to a load fdt matrix

    Parameters
    ----------
    matfile: str
       path to file

    Returns
    -------
    np.ndarray: np.array
        fdt_matrix2 matrix in numpy array form.

    """
    return load_single_matrix(matfile).toarray().astype(np.float32)


def save_matrix(matrix: np.array, directory: str, matrix_name: str) -> None:
    """
    Function to save average matrix as npz file

    Parameters
    ----------
    matrix: np.array
        matrix to save
    directory: str
        directory to save matrix to
    matrix_name: str
        name of matrix to save as

    Returns
    -------
    None
    """
    try:
        np.save(os.path.join(directory, matrix_name), matrix)
    except Exception as e:
        error_and_exit(False, f"Unable to save matrix due to {e}")


def threshold_grey_components(
    components: np.ndarray, coord_path: str, seeds: list, zscore_val: int
) -> np.ndarray:
    """
    Function to threshold grey matter components

    Parameters
    ----------
    components: np.ndarray
        grey mattter component
    coord_path: str
        path to coords
    seeds: list
        list of seeds
    zscore_val: int
        zscore value

    Returns
    -------
    components: np.ndarray
      components thresholded by seed
      and component

    """
    coord_mat2 = np.loadtxt(coord_path, dtype=int)
    seeds_id = coord_mat2[:, -2]
    for idx, _ in enumerate(seeds):
        mask_to_get_seed = seeds_id == idx
        grey_matter_seed = components[mask_to_get_seed, :].T
        thresholding(grey_matter_seed, zscore_val)
        components[mask_to_get_seed, :] = grey_matter_seed.T
    return components


def thresholding(component: np.ndarray, zscore_val: int) -> np.ndarray:
    """
    Function to threshold components
    to remove noise. This is done in
    place.

    Parameteres
    -----------
    component: np.ndarray
        component ot threshold

    Returns
    -------
    component: np.ndarray
        thresholded component
    """
    for comp in range(component.shape[0]):
        tract = component[comp, :]
        threshold = tract.mean() + (zscore_val * tract.std())
        tract[tract < threshold] = 0.0
    return component


def threshold_component(component: np.ndarray, mask: np.ndarray, zscore: float):
    """
    Function to threshold a single component
    in place. Values below mean + zscore * std
    (calculated within the mask) are set to zero.

    Parameters
    ----------
    component: np.ndarray
        component of any shape
    mask: np.ndarray
        boolean mask of same shape as component
        of elements to calculate the threshold from
    zscore: float
        z score to threshold at

    Returns
    -------
    component: np.ndarray
        thresholded component
    """
    values = component[mask]
    if values.size == 0:
        return component
    threshold = values.mean() + zscore * values.std()
    component[component < threshold] = 0.0
    return component


def threshold_columns(data: np.ndarray, zscore: float) -> np.ndarray:
    """
    Function to threshold every component of an
    array where components are the last axis
    (i.e voxels x components or x, y, z, components).

    Each component is thresholded at mean + zscore * std
    of the elements that are non-zero in any component,
    so image background (or a medial wall) does not
    lower the threshold. A zscore of 0 means no thresholding.

    Parameters
    ----------
    data: np.ndarray
        components with components as the last axis
    zscore: float
        z score to threshold at

    Returns
    -------
    np.ndarray: array
        thresholded copy of data
    """
    thresholded = np.array(data, dtype=np.float64)
    if not zscore:
        return thresholded
    mask = np.any(thresholded != 0, axis=-1)
    for idx in range(thresholded.shape[-1]):
        threshold_component(thresholded[..., idx], mask, zscore)
    return thresholded


def thresholding_components(
    threshold_val: float, path_to_coords: str, seeds: list, components: dict
) -> dict:
    """
    Function wrapper around thresholding components.

    Parameters
    ----------
    threshold_val: float
        z score threshold value. 0 means no thresholding
    path_to_coords: str
        path to coords file
    seeds: list
        list of seeds
    components: dict
        dict of grey and white
        matter components

    Returns
    -------
    components: dict
        thresholded components
    """
    col = colours()
    thresholding_str = threshold_val if threshold_val != 0 else "Not thresholding"
    nprint(f"{col['pink']}Thresholding value:{col['reset']} {thresholding_str}\n")
    if threshold_val != 0:
        components["white_components"] = thresholding(
            components["white_components"], threshold_val
        )
        components["grey_components"] = threshold_grey_components(
            components["grey_components"],
            path_to_coords,
            seeds,
            threshold_val,
        )
    return components
