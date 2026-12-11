"""
Tests for the parallel fdt_matrix2 reader.
"""

from pathlib import Path

import lz4.frame
import numpy as np
import pytest
import scipy.sparse as sps

import NFACT.base.matrix_handling as matrix_handling


@pytest.fixture
def text_matrix(tmp_path: Path) -> tuple:
    """
    A probtrackx2-style fdt_matrix2.dot (two-space
    separated, fractional values, shape row last)
    with its waytotal, plus the rows written.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    tuple: tuple
        path to the .dot file and the
        n x 3 array written to it
    """
    random_generator = np.random.default_rng(0)
    n_rows, n_columns = 400, 300
    coordinates = random_generator.choice(n_rows * n_columns, 5000, replace=False)
    coordinates.sort()
    rows = coordinates // n_columns + 1
    columns = coordinates % n_columns + 1
    values = random_generator.integers(1, 50, len(rows)) + 0.5 * (
        random_generator.random(len(rows)) > 0.7
    )
    matrix = np.column_stack([rows, columns, values])
    matrix = np.vstack([matrix, [n_rows, n_columns, 0]])
    folder = tmp_path / "omatrix2"
    folder.mkdir()
    dot_file = folder / "fdt_matrix2.dot"
    with open(dot_file, "w") as handle:
        for row, column, value in matrix:
            handle.write(f"{int(row)}  {int(column)}  {value:g}\n")
    (folder / "waytotal").write_text("2000000\n")
    return str(dot_file), matrix


def test_chunk_offsets_cover_file_on_line_boundaries(text_matrix: tuple) -> None:
    """
    Chunks are contiguous, cover the whole file
    and each starts at the beginning of a line.

    Parameters
    ----------
    text_matrix: tuple
        path and contents of the test matrix

    Returns
    -------
    None
    """
    dot_file, _ = text_matrix
    data = open(dot_file, "rb").read()
    for n_chunks in (1, 3, 7, 64):
        chunks = matrix_handling.chunk_offsets(dot_file, n_chunks)
        assert chunks[0][0] == 0 and chunks[-1][1] == len(data)
        for (_, previous_end), (start, _) in zip(chunks[:-1], chunks[1:]):
            assert previous_end == start
            assert data[start - 1 : start] == b"\n"


@pytest.mark.parametrize("n_workers", [1, 2, 5])
def test_parallel_read_matches_loadtxt(
    text_matrix: tuple, n_workers: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The parallel reader gives exactly what
    np.loadtxt gives, for .dot and .dot.lz4.

    Parameters
    ----------
    text_matrix: tuple
        path and contents of the test matrix
    n_workers: int
        number of worker processes
    monkeypatch: pytest.MonkeyPatch
        to force the parallel path on a small file

    Returns
    -------
    None
    """
    monkeypatch.setattr(matrix_handling, "PARALLEL_READ_MIN_BYTES", 0)
    dot_file, _ = text_matrix
    expected = np.loadtxt(dot_file)
    lz4_file = dot_file + ".lz4"
    with lz4.frame.open(lz4_file, "wb") as compressed:
        compressed.write(open(dot_file, "rb").read())
    for matrix_file in (dot_file, lz4_file):
        rows, columns, values = matrix_handling.read_matrix_triplets(
            matrix_file, n_workers
        )
        assert rows.dtype == np.int32 and columns.dtype == np.int32
        np.testing.assert_array_equal(rows, expected[:, 0])
        np.testing.assert_array_equal(columns, expected[:, 1])
        np.testing.assert_array_equal(values, expected[:, 2])


def test_load_single_matrix_parallel(
    text_matrix: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    load_single_matrix builds the same waytotal
    normalised CSR matrix through the parallel path.

    Parameters
    ----------
    text_matrix: tuple
        path and contents of the test matrix
    monkeypatch: pytest.MonkeyPatch
        to force the parallel path on a small file

    Returns
    -------
    None
    """
    dot_file, matrix = text_matrix
    expected = sps.csr_matrix(
        (
            matrix[:-1, 2] * 1e8 / 2000000,
            (matrix[:-1, 0].astype(int) - 1, matrix[:-1, 1].astype(int) - 1),
        ),
        shape=(int(matrix[-1, 0]), int(matrix[-1, 1])),
    )
    monkeypatch.setattr(matrix_handling, "PARALLEL_READ_MIN_BYTES", 0)
    loaded = matrix_handling.load_single_matrix(dot_file)
    assert sps.isspmatrix_csr(loaded)
    assert loaded.shape == expected.shape
    np.testing.assert_allclose(loaded.toarray(), expected.toarray())
