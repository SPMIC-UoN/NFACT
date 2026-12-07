"""
Lightweight feature scaling helpers.

These replace ``sklearn.preprocessing.StandardScaler`` in code paths that
otherwise have no need for scikit-learn, which takes several seconds to
import.
"""

import numpy as np


def standard_scale(data: np.ndarray) -> np.ndarray:
    """
    Z-score each column (feature) of a 2D array.

    Numerically equivalent to
    ``sklearn.preprocessing.StandardScaler().fit_transform(data)``:
    columns are centred on their mean and divided by their population
    standard deviation (ddof=0). Constant or near-constant columns are
    given a scale of 1, so they become all zeros rather than NaN, using
    the same tolerance as scikit-learn.

    Parameters
    ----------
    data: np.ndarray
        2D array of shape (n_samples, n_features).

    Returns
    -------
    np.ndarray
        Scaled array with the same shape. Floating-point input keeps its
        dtype; other input is returned as float64.
    """
    array = np.asarray(data)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D array, got {array.ndim}D")
    if not np.issubdtype(array.dtype, np.floating):
        array = array.astype(np.float64)

    n_samples = array.shape[0]

    # Two-pass mean/variance with a correction term, accumulated in float64,
    # mirroring scikit-learn's _incremental_mean_and_var for a single batch.
    mean = np.sum(array, axis=0, dtype=np.float64) / n_samples
    centred = array - mean
    correction = np.sum(centred, axis=0, dtype=np.float64)
    centred **= 2
    unnormalised_var = np.sum(centred, axis=0, dtype=np.float64)
    unnormalised_var -= correction**2 / n_samples
    var = unnormalised_var / n_samples

    # Near-constant features (scikit-learn's _is_constant_feature) get scale 1
    eps = np.finfo(np.float64).eps
    constant = var <= n_samples * eps * var + (n_samples * mean * eps) ** 2
    scale = np.sqrt(var)
    scale[constant] = 1.0

    scaled = array.copy()
    scaled -= mean.astype(array.dtype)
    scaled /= scale.astype(array.dtype)
    return scaled
