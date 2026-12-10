"""
Unit tests for the MELODIC style mixture model, noise normalisation
and Bayesian composition used by nfact_stats interp.
"""

import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd
import pytest

from NFACT.stats.composition import (
    bootstrap_probability_best,
    component_composition,
    composition_tables,
    credible_interval,
    fwhm_from_correlation,
    label_values,
    network_scores,
    volume_resels,
)
from NFACT.stats.interp import component_space, interp_main, mixture_file_name
from NFACT.stats.mixture_model import (
    fit_gmm,
    gamma_pdf,
    mixture_model,
    mixture_model_components,
)
from NFACT.stats.residual_noise import (
    decomp_log_arguments,
    noise_normalise,
    regression_scale,
    residual_noise,
)

N_SURFACE = 30
MEDIAL_WALL = 5
VOL_SHAPE = (3, 3, 3)
TRACT_SHAPE = (4, 4, 4)
N_TRACT = 40
N_COMPS = 4


def _gaussian_gamma_data(negative_tail: bool = False) -> tuple:
    """
    Function to simulate a component: 9000 N(0, 1) background
    values and 1000 Gamma (mean 6, variance 4) values, plus 500
    negative Gamma values for a negative tail.

    Parameters
    ----------
    negative_tail: bool
        add a negative tail

    Returns
    -------
    tuple: tuple
        values and boolean of which values are signal
    """
    rng = np.random.default_rng(0)
    background = rng.normal(0, 1, 9000)
    positive = rng.gamma(shape=9, scale=4 / 6, size=1000)
    parts = [background, positive]
    if negative_tail:
        parts.append(-rng.gamma(shape=9, scale=4 / 6, size=500))
    values = np.concatenate(parts)
    signal = np.concatenate([np.zeros(9000, bool), np.ones(values.size - 9000, bool)])
    return values, signal


def test_gamma_pdf_matches_scipy() -> None:
    """
    Function to test the mean/variance parameterised Gamma density.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    from scipy.stats import gamma

    values = np.array([-1.0, 0.0, 0.5, 2.0, 6.0, 12.0])
    mean, variance = 6.0, 4.0
    expected = gamma.pdf(values, a=mean**2 / variance, scale=variance / mean)
    assert np.allclose(gamma_pdf(values, mean, variance), expected)


def test_mixture_model_finds_positive_tail() -> None:
    """
    Function to test the Gaussian/Gamma model recovers the
    proportion of signal and gives it a high probability.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    values, signal = _gaussian_gamma_data()
    fit = mixture_model(values, negative_tail=False)
    assert fit["model"] == "GGM"
    assert not fit["degenerate"]
    assert fit["proportions"][0] == pytest.approx(0.9, abs=0.03)
    assert fit["means"][1] == pytest.approx(6.0, abs=0.6)
    assert np.median(fit["probability"][signal]) > 0.9
    assert np.median(fit["probability"][~signal]) < 0.01
    assert ((fit["probability"] >= 0.5) == signal).mean() > 0.97


def test_mixture_model_negative_tail() -> None:
    """
    Function to test the three class model (ICA) gives
    both tails a high probability.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    values, signal = _gaussian_gamma_data(negative_tail=True)
    fit = mixture_model(values, negative_tail=True)
    assert len(fit["proportions"]) == 3
    assert fit["means"][2] < 0
    assert np.median(fit["probability"][values < -4]) > 0.9
    assert np.median(fit["probability"][values > 4]) > 0.9
    assert ((fit["probability"] >= 0.5) == signal).mean() > 0.95


def test_mixture_model_pure_noise_is_degenerate() -> None:
    """
    Function to test a map with no tail gets almost no
    probability and is flagged, and that a constant map
    does not fail.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    values = np.random.default_rng(1).normal(0, 1, 5000)
    fit = mixture_model(values, negative_tail=False)
    assert fit["probability"].sum() < 0.02 * values.size
    constant = mixture_model(np.ones(10), negative_tail=False)
    assert constant["degenerate"]
    assert not constant["probability"].any()


def test_fit_gmm_separates_gaussians() -> None:
    """
    Function to test the Gaussian mixture fallback.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    rng = np.random.default_rng(2)
    data = np.concatenate([rng.normal(0, 1, 3000), rng.normal(8, 1, 3000)])
    data = (data - data.mean()) / data.std()
    fit = fit_gmm(data)
    assert fit["model"] == "GMM"
    assert np.all(np.isfinite(fit["probability"]))
    assert fit["proportions"].sum() == pytest.approx(1.0)


def test_mixture_model_components_masks_and_thresholds() -> None:
    """
    Function to test elements outside the mask get a probability
    of 0 and the thresholded map keeps values with p >= mm_thresh.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    values, _ = _gaussian_gamma_data()
    maps = np.column_stack([np.append(values, [100.0, 100.0])] * 2)
    mask = np.ones(maps.shape[0], dtype=bool)
    mask[-2:] = False
    mixture = mixture_model_components(maps, mask, False, 0.5)
    assert not mixture["probability"][-2:].any()
    kept = mixture["probability"] >= 0.5
    assert np.array_equal(mixture["thresholded"][kept], maps[kept])
    assert not mixture["thresholded"][~kept].any()
    assert len(mixture["fits"]) == 2
    assert "probability" not in mixture["fits"][0]


def test_fwhm_from_correlation() -> None:
    """
    Function to test the FWHM of a Gaussian random field
    is recovered from the neighbour correlation.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    sigma, distance = 3.0, 2.0
    correlation = np.exp(-(distance**2) / (4 * sigma**2))
    assert fwhm_from_correlation(correlation, distance) == pytest.approx(
        np.sqrt(8 * np.log(2)) * sigma
    )
    assert fwhm_from_correlation(-0.1, distance) == 0.0
    assert fwhm_from_correlation(1.0, distance) == np.inf


def test_volume_resels_smooth_and_white_noise() -> None:
    """
    Function to test smooth maps have fewer resels than white noise
    and roughly voxels / FWHM^3.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(3)
    noise = rng.normal(size=(40, 40, 40))
    mask = np.ones(noise.shape, dtype=bool)
    assert volume_resels(noise, mask) > 0.5 * mask.sum()
    smooth = gaussian_filter(noise, 2.0)
    expected = mask.sum() / (np.sqrt(8 * np.log(2)) * 2.0) ** 3
    assert volume_resels(smooth, mask) == pytest.approx(expected, rel=0.35)


def test_component_composition_by_hand() -> None:
    """
    Function to test containment, coverage, enrichment and the
    credible interval on a small example.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    probability = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    masks = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [0, 1]], dtype=bool)
    result = component_composition(probability, masks, np.ones(6))
    assert result["size"] == 3
    assert np.allclose(result["containment"], [2 / 3, 1 / 3])
    assert np.allclose(result["coverage"], [1.0, 0.25])
    assert np.allclose(result["enrichment"], [2.0, 0.5])
    assert np.all(result["lower"] <= result["containment"])
    assert np.all(result["containment"] <= result["upper"])
    unknown = component_composition(probability, masks, np.full(6, np.nan))
    assert np.isnan(unknown["lower"]).all()
    assert np.allclose(unknown["containment"], [2 / 3, 1 / 3])
    empty = component_composition(np.zeros(6), masks, np.ones(6))
    assert empty["size"] == 0 and np.isnan(empty["containment"]).all()


def test_network_scores_by_hand() -> None:
    """
    Function to test the cosine and correlation scores
    against direct calculations.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    rng = np.random.default_rng(3)
    values = rng.uniform(0, 5, 50)
    masks = rng.random((50, 3)) > 0.6
    cosine = network_scores(values, masks, "cosine")
    correlation = network_scores(values, masks, "correlation")
    for idx in range(3):
        mask = masks[:, idx].astype(float)
        expected = values @ mask / (np.linalg.norm(values) * np.linalg.norm(mask))
        assert cosine[idx] == pytest.approx(expected)
        assert correlation[idx] == pytest.approx(np.corrcoef(values, mask)[0, 1])


def test_label_values() -> None:
    """
    Function to test the cosine weights are P x zstat
    (positive part for NMF, absolute value for ICA).

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    zstat = np.array([-2.0, 0.0, 3.0])
    probability = np.array([0.5, 1.0, 0.5])
    weights, values = label_values(zstat, probability, negative_tail=False)
    assert np.allclose(weights, [0.0, 0.0, 1.5])
    assert np.allclose(values, zstat)
    weights, values = label_values(zstat, probability, negative_tail=True)
    assert np.allclose(weights, [1.0, 0.0, 1.5])
    assert np.allclose(values, [2.0, 0.0, 3.0])


def test_cosine_prefers_strong_network() -> None:
    """
    Function to test that a component with a strong and a
    weak network of the same extent (both certain under the
    mixture model, so containment ties) is labelled by the
    strong one, with a confident bootstrap P(best).

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    n_elements = 400
    masks = np.zeros((n_elements, 2), dtype=bool)
    masks[:40, 0] = True
    masks[40:80, 1] = True
    zstat = np.zeros(n_elements)
    zstat[:40] = 8.0
    zstat[40:80] = 4.0
    probability = (zstat > 0).astype(float)
    weights, values = label_values(zstat, probability, negative_tail=False)
    cosine = network_scores(weights, masks, "cosine")
    assert cosine[0] > cosine[1]
    best = bootstrap_probability_best(
        weights, masks, "cosine", np.full(n_elements, 0.5)
    )
    assert best.sum() == pytest.approx(1.0)
    assert best[0] > 0.95
    assert np.isnan(
        bootstrap_probability_best(
            weights, masks, "cosine", np.full(n_elements, np.nan)
        )
    ).all()
    composition = component_composition(probability, masks, np.ones(n_elements))
    assert composition["containment"][0] == pytest.approx(composition["containment"][1])


def test_composition_tables_label_by() -> None:
    """
    Function to test the tables report both scores, label by the
    chosen one and cross check with the other.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    n_elements = 300
    masks = {"A": np.arange(n_elements) < 60, "B": np.arange(n_elements) >= 240}
    zstat = np.zeros((n_elements, 2))
    zstat[:60, 0] = 6.0
    zstat[240:, 1] = 6.0
    probability = (zstat > 0).astype(float)
    fits = [{"model": "GGM"}, {"model": "GGM"}]
    resels = np.full((n_elements, 2), 0.2)
    for label_by in ("cosine", "correlation"):
        definitions, composition = composition_tables(
            probability, zstat, masks, resels, fits, 0.5, label_by
        )
        assert list(definitions["network"]) == ["A", "B"]
        assert set(definitions["label_by"]) == {label_by}
        assert list(definitions["cross_check_network"]) == ["A", "B"]
        assert definitions["probability_best"].gt(0.95).all()
        assert definitions.loc[0, "score"] == pytest.approx(definitions.loc[0, "A"])
        assert {"cosine", "correlation", "containment"} <= set(composition.columns)


def test_credible_interval_contains_extremes() -> None:
    """
    Function to test the highest density interval contains an
    observed share of 0 or 1 and narrows with more data.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    lower, upper = credible_interval(np.array([0.0, 10.0, 5.0]), 10.0)
    assert lower[0] == pytest.approx(0.0, abs=1e-6)
    assert upper[1] == pytest.approx(1.0, abs=1e-6)
    assert lower[2] < 0.5 < upper[2]
    wide = np.diff(credible_interval(np.array([5.0]), 10.0), axis=0)
    narrow = np.diff(credible_interval(np.array([50.0]), 100.0), axis=0)
    assert narrow[0, 0] < wide[0, 0]


def test_regression_scale() -> None:
    """
    Function to test the regression standard error scale
    is sqrt(diag((X^T X)^-1)).

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    rng = np.random.default_rng(4)
    design = rng.uniform(0, 1, (200, 3))
    expected = np.sqrt(np.diag(np.linalg.inv(design.T @ design)))
    assert np.allclose(regression_scale(design), expected)


def test_residual_noise_matches_direct_calculation() -> None:
    """
    Function to test the chunked residual noise equals the
    degrees of freedom corrected residual standard deviation.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    rng = np.random.default_rng(4)
    grey = rng.uniform(0, 1, (50, 3))
    white = rng.uniform(0, 1, (3, 70))
    matrix = grey @ white + rng.normal(0, 0.1, (50, 70))
    row_noise, col_noise = residual_noise(matrix, grey, white)
    residual = matrix - grey @ white
    expected_row = np.sqrt(
        ((residual - residual.mean(axis=1, keepdims=True)) ** 2).sum(axis=1) / (70 - 3)
    )
    expected_col = np.sqrt(
        ((residual - residual.mean(axis=0)) ** 2).sum(axis=0) / (50 - 3)
    )
    assert np.allclose(row_noise, expected_row)
    assert np.allclose(col_noise, expected_col)


def test_mixture_file_name() -> None:
    """
    Function to test mixture model outputs are named after
    their component file.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    assert mixture_file_name(
        "/a/G_NMF_dim50_left_seed.func.gii", "probmap", "/out"
    ) == ("/out/G_probmap_NMF_dim50_left_seed")
    assert mixture_file_name("/a/W_ICA_dim50.nii.gz", "zstat", "/out") == (
        "/out/W_zstat_ICA_dim50"
    )
    assert mixture_file_name("/a/G_NMF_dim50.dscalar.nii", "thresh_zstat", "/o") == (
        "/o/G_thresh_zstat_NMF_dim50"
    )


def _synthetic_decomp(directory: Path) -> dict:
    """
    Function to write an nfact_decomp folder with known noise:
    CIFTI grey matter components (L and R surfaces with a medial
    wall, one subcortical structure), white matter components,
    coords, the tract space lookup, an average matrix X = G W + noise
    with a different noise level for each seed row, and a decomp log.

    Parameters
    ----------
    directory: Path
        folder to write nfact_decomp into

    Returns
    -------
    dict: dictionary
        paths and the true row noise
    """
    from nibabel.cifti2 import BrainModelAxis, Cifti2Header, Cifti2Image, ScalarAxis

    rng = np.random.default_rng(5)
    decomp = directory / "nfact_decomp"
    comp_dir = decomp / "components" / "NMF" / "decomp"
    averages = decomp / "group_averages"
    logs = decomp / "logs"
    for folder in (comp_dir, averages, logs):
        folder.mkdir(parents=True)

    n_surface_seed = N_SURFACE - MEDIAL_WALL
    n_vol = int(np.prod(VOL_SHAPE))
    n_rows = 2 * n_surface_seed + n_vol
    grey = rng.uniform(0.05, 0.3, (n_rows, N_COMPS))
    for comp in range(N_COMPS):
        grey[rng.choice(n_rows, 8, replace=False), comp] = rng.uniform(3, 5, 8)
    white = rng.uniform(0.05, 0.3, (N_COMPS, N_TRACT))
    row_noise = rng.uniform(0.05, 0.5, n_rows)
    matrix = grey @ white + rng.normal(0, 1, (n_rows, N_TRACT)) * row_noise[:, None]
    np.save(averages / "average_matrix2.npy", matrix.astype(np.float32))

    voxels = np.argwhere(np.ones(VOL_SHAPE, dtype=bool))
    coords = np.zeros((n_rows, 5), dtype=int)
    coords[:n_surface_seed, 3] = 0
    coords[n_surface_seed : 2 * n_surface_seed, 3] = 1
    coords[2 * n_surface_seed :, :3] = voxels
    coords[2 * n_surface_seed :, 3] = 2
    for seed in range(3):
        coords[coords[:, 3] == seed, 4] = np.arange(1, (coords[:, 3] == seed).sum() + 1)
    np.savetxt(averages / "coords_for_fdt_matrix2", coords, fmt="%d")

    lookup = np.zeros(TRACT_SHAPE, dtype=np.int32)
    lookup.reshape(-1)[:N_TRACT] = np.arange(1, N_TRACT + 1)
    nb.save(
        nb.Nifti1Image(lookup, np.eye(4)),
        averages / "lookup_tractspace_fdt_matrix2.nii.gz",
    )
    white_vol = np.zeros(TRACT_SHAPE + (N_COMPS,))
    white_vol.reshape(-1, N_COMPS)[:N_TRACT] = white.T
    nb.save(nb.Nifti1Image(white_vol, np.eye(4)), comp_dir / "W_NMF_dim4.nii.gz")

    seed_mask = np.ones(N_SURFACE, dtype=bool)
    seed_mask[-MEDIAL_WALL:] = False
    surfaces = []
    for hemi in range(2):
        surface = np.zeros((N_SURFACE, N_COMPS))
        surface[seed_mask] = grey[hemi * n_surface_seed : (hemi + 1) * n_surface_seed]
        surfaces.append(surface)
    brain_model = (
        BrainModelAxis.from_mask(np.ones(N_SURFACE, dtype=bool), name="CortexLeft")
        + BrainModelAxis.from_mask(np.ones(N_SURFACE, dtype=bool), name="CortexRight")
        + BrainModelAxis.from_mask(
            np.ones(VOL_SHAPE, dtype=bool), affine=np.eye(4), name="thalamus_left"
        )
    )
    data = np.concatenate(surfaces + [grey[2 * n_surface_seed :]], axis=0)
    header = Cifti2Header.from_axes(
        (ScalarAxis([f"c{idx}" for idx in range(N_COMPS)]), brain_model)
    )
    grey_path = comp_dir / "G_NMF_dim4.dscalar.nii"
    nb.save(Cifti2Image(data.T.astype(np.float32), header), str(grey_path))

    arguments = {
        "algo": "nmf",
        "dim": 4,
        "threshold": 0,
        "seeds": [
            "/elsewhere/sub.L.white.surf.gii",
            "/elsewhere/sub.R.white.surf.gii",
            "/elsewhere/CIFTI_STRUCTURE_THALAMUS_LEFT.nii.gz",
        ],
        "roi": ["/elsewhere/L.atlasroi.shape.gii", "/elsewhere/R.atlasroi.shape.gii"],
    }
    (logs / "decomp_NMF_2026_12_09.log").write_text(
        "NFACT decomp\nInput arguments:\n" + json.dumps(arguments, indent=4) + "\n"
    )
    return {
        "decomp": str(decomp),
        "grey": str(grey_path),
        "white": str(comp_dir / "W_NMF_dim4.nii.gz"),
        "row_noise": row_noise,
        "grey_matrix": grey,
        "white_matrix": white,
        "seed_mask": seed_mask,
    }


def test_decomp_log_arguments(tmp_path: Path) -> None:
    """
    Function to test the decomp log is matched by algo and dim.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    synthetic = _synthetic_decomp(tmp_path)
    arguments = decomp_log_arguments(synthetic["decomp"], "NMF", "4")
    assert arguments["seeds"][0].endswith("sub.L.white.surf.gii")
    assert decomp_log_arguments(synthetic["decomp"], "ICA", 4) == {}
    assert decomp_log_arguments(synthetic["decomp"], "NMF", 10) == {}


def test_noise_normalise_recovers_row_noise(tmp_path: Path) -> None:
    """
    Function to test the residual noise of each seed element is
    recovered from the matrix, mapped back onto the CIFTI surfaces
    (medial wall inferred from the components) and subcortical voxels.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    synthetic = _synthetic_decomp(tmp_path)
    parts = component_space([synthetic["grey"]])
    white = nb.load(synthetic["white"])
    args = {"nfact_decomp_dir": synthetic["decomp"]}
    log_arguments = decomp_log_arguments(synthetic["decomp"], "NMF", 4)
    noise = noise_normalise(parts, white, args, log_arguments)
    n_seed = N_SURFACE - MEDIAL_WALL
    left = noise["grey"][0]
    assert np.isnan(left[~synthetic["seed_mask"]]).all()
    estimated = np.concatenate(
        [
            left[synthetic["seed_mask"]],
            noise["grey"][1][synthetic["seed_mask"]],
            noise["grey"][2],
        ]
    )
    ratio = estimated / synthetic["row_noise"]
    assert np.median(ratio) == pytest.approx(1.0, abs=0.1)
    assert np.corrcoef(estimated, synthetic["row_noise"])[0, 1] > 0.95
    assert estimated.size == 2 * n_seed + int(np.prod(VOL_SHAPE))
    assert np.isfinite(noise["white"][:N_TRACT]).all()
    assert np.isnan(noise["white"][N_TRACT:]).all()


def test_noise_normalise_without_matrix(tmp_path: Path) -> None:
    """
    Function to test noise normalisation is skipped when the
    average matrix is missing.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    synthetic = _synthetic_decomp(tmp_path)
    Path(synthetic["decomp"], "group_averages", "average_matrix2.npy").unlink()
    parts = component_space([synthetic["grey"]])
    assert (
        noise_normalise(
            parts,
            nb.load(synthetic["white"]),
            {"nfact_decomp_dir": synthetic["decomp"]},
            {},
        )
        is None
    )


def test_noise_normalise_needs_roi_when_seed_is_ambiguous(tmp_path: Path) -> None:
    """
    Function to test a clear exit when the seed vertices can not be
    told from the components and the ROIs do not exist.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    synthetic = _synthetic_decomp(tmp_path)
    parts = component_space([synthetic["grey"]])
    parts[0]["data"][0] = 0.0
    with pytest.raises(SystemExit):
        noise_normalise(
            parts,
            nb.load(synthetic["white"]),
            {"nfact_decomp_dir": synthetic["decomp"]},
            decomp_log_arguments(synthetic["decomp"], "NMF", 4),
        )


def test_interp_noise_normalised_maps(tmp_path: Path) -> None:
    """
    Function to test interp end to end with noise normalisation:
    the zstat map is the component divided by its regression standard
    error (residual noise times the component scale) and the planted
    signal is found.

    Parameters
    ----------
    tmp_path: Path
        Pytest temporary directory path.

    Returns
    -------
    None
    """
    synthetic = _synthetic_decomp(tmp_path)
    atlas = np.zeros(VOL_SHAPE, dtype=np.int32)
    atlas[:2] = 1
    atlas[2:] = 2
    atlas_path = tmp_path / "atlas.nii.gz"
    nb.save(nb.Nifti1Image(atlas, np.eye(4)), str(atlas_path))
    stats_dir = tmp_path / "nfact_stats"
    stats_dir.mkdir()
    interp_main(
        {
            "nfact_decomp_dir": synthetic["decomp"],
            "group_grey": [synthetic["grey"]],
            "group_white": synthetic["white"],
            "stats_dir": str(stats_dir),
            "algo": "NMF",
            "dim": 4,
            "atlas": [str(atlas_path)],
            "name": "test",
            "mm_thresh": 0.5,
        }
    )
    mixture_dir = stats_dir / "mixture_model"
    zstat = nb.load(mixture_dir / "G_zstat_NMF_dim4.dscalar.nii").get_fdata()
    original = nb.load(synthetic["grey"]).get_fdata()
    n_seed = N_SURFACE - MEDIAL_WALL
    vol = slice(2 * N_SURFACE, None)
    row_noise = synthetic["row_noise"][2 * n_seed :]
    scale = regression_scale(synthetic["white_matrix"].T)
    ratio = original[:, vol] / zstat[:, vol]
    assert np.median(ratio / (row_noise[None, :] * scale[:, None])) == pytest.approx(
        1.0, abs=0.1
    )
    probability = nb.load(mixture_dir / "G_probmap_NMF_dim4.dscalar.nii").get_fdata()
    assert probability.min() >= 0 and probability.max() <= 1
    planted = original >= 3
    assert probability[planted].mean() > 0.8
    assert probability[~planted].mean() < 0.1
    definitions = pd.read_csv(stats_dir / "G_test_NMF_dim4_definitions.csv")
    assert len(definitions) == N_COMPS
    assert definitions["probability_best"].notna().all()
