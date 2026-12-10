"""
Gaussian/Gamma mixture model of component maps, following FSL MELODIC.

Each component map is modelled as a Gaussian (background) plus a Gamma
for the positive tail and, for maps with a negative tail (ICA), a Gamma
for the negative tail (Beckmann & Smith 2004, IEEE TMI 23:137-152).
The model is fitted by EM with the same initialisation, constraints and
convergence rules as MELODIC's MelGMix::ggmfit (melgmix.cc). The posterior
probability of not belonging to the Gaussian is the probability map, and
the thresholded map keeps elements with a probability >= mm_thresh
(MELODIC --mmthresh, default 0.5).

The components themselves are never changed: the mixture model is only
used to say which elements belong to each component.
"""

from NFACT.base.utils import colours, nprint
import numpy as np

VARIANCE_FLOOR = 0.0001
LIKELIHOOD_FLOOR = 0.0001
CONVERGENCE = 0.000001


def normal_pdf(values: np.ndarray, mean: float, variance: float) -> np.ndarray:
    """
    Function to get the normal density

    Parameters
    ----------
    values: np.ndarray
        values to evaluate
    mean: float
        mean
    variance: float
        variance

    Returns
    -------
    np.ndarray: array
        density of each value
    """
    return np.exp(-0.5 * (values - mean) ** 2 / variance) / np.sqrt(
        2 * np.pi * variance
    )


def gamma_pdf(values: np.ndarray, mean: float, variance: float) -> np.ndarray:
    """
    Function to get the Gamma density parameterised
    by its mean and variance (as in MELODIC):
    shape = mean^2 / variance, rate = mean / variance.
    Zero for values <= 0.

    Parameters
    ----------
    values: np.ndarray
        values to evaluate
    mean: float
        mean of the Gamma
    variance: float
        variance of the Gamma

    Returns
    -------
    np.ndarray: array
        density of each value
    """
    from scipy.special import gammaln

    shape = mean**2 / variance
    rate = mean / variance
    density = np.zeros_like(values, dtype=np.float64)
    positive = values > 0
    density[positive] = np.exp(
        shape * np.log(rate)
        + (shape - 1) * np.log(values[positive])
        - rate * values[positive]
        - gammaln(shape)
    )
    return density


def constrain_parameters(
    means: np.ndarray, variances: np.ndarray, proportions: np.ndarray
) -> None:
    """
    Function to apply MELODIC's constraints in place:
    a variance floor, Gamma means above the
    "minimum non-Gaussian level" set by the Gaussian, and
    Gamma variances of at most half the squared mean.

    Parameters
    ----------
    means: np.ndarray
        means of the Gaussian and Gamma(s)
    variances: np.ndarray
        variances of the Gaussian and Gamma(s)
    proportions: np.ndarray
        mixing proportions

    Returns
    -------
    None
    """
    variances[variances < VARIANCE_FLOOR] = VARIANCE_FLOOR
    background_sd = np.sqrt(variances[0])
    level = (2.6 - proportions[0]) * background_sd + means[0]
    means[1] = max(
        means[1],
        max(0.001, 0.5 * (level + np.sqrt(level**2 + 4 * variances[1]))),
    )
    variances[1] = max(min(variances[1], 0.5 * means[1] ** 2), VARIANCE_FLOOR)
    if len(means) > 2:
        level = (2.6 - proportions[0]) * background_sd - means[0]
        means[2] = -max(
            -means[2],
            max(0.001, 0.5 * (level + np.sqrt(level**2 + 4 * variances[2]))),
        )
        variances[2] = max(min(variances[2], 0.5 * means[2] ** 2), VARIANCE_FLOOR)


def component_densities(
    data: np.ndarray, means: np.ndarray, variances: np.ndarray
) -> np.ndarray:
    """
    Function to get the density of every
    mixture component at every value

    Parameters
    ----------
    data: np.ndarray
        standardised data
    means: np.ndarray
        means
    variances: np.ndarray
        variances

    Returns
    -------
    np.ndarray: array
        n_mixtures by n values
    """
    densities = [
        normal_pdf(data, means[0], variances[0]),
        gamma_pdf(data, means[1], variances[1]),
    ]
    if len(means) > 2:
        densities.append(gamma_pdf(-data, -means[2], variances[2]))
    return np.vstack(densities)


def fit_ggm(data: np.ndarray, negative_tail: bool) -> dict:
    """
    Function to fit MELODIC's Gaussian/Gamma mixture
    model to standardised data by EM.

    Parameters
    ----------
    data: np.ndarray
        standardised data (mean 0, std 1)
    negative_tail: bool
        add a Gamma for the negative tail (ICA)

    Returns
    -------
    dict: dictionary
        proportions, means, variances,
        probability of each value not being
        background and the log likelihood
    """
    n_mixtures = 3 if negative_tail else 2
    n_values = data.size
    background_mean = data.mean()
    variance = np.mean(data**2)
    proportions = np.full(n_mixtures, 1 / n_mixtures)
    variances = np.full(n_mixtures, variance)
    means = np.array(
        [
            -2 * background_mean,
            background_mean + 2 * np.sqrt(variance),
            background_mean - 2 * np.sqrt(variance),
        ][:n_mixtures]
    )
    iteration = 0
    old_likelihood, likelihood = 2.0, 1.0
    weighted = None
    while iteration < 30 or (
        abs(old_likelihood - likelihood) > CONVERGENCE and iteration < 500
    ):
        iteration += 1
        constrain_parameters(means, variances, proportions)
        weighted = proportions[:, None] * component_densities(data, means, variances)
        evidence = np.maximum(weighted.sum(axis=0), LIKELIHOOD_FLOOR)
        old_likelihood, likelihood = likelihood, float(np.log(evidence).sum())
        if iteration < 30 or (
            abs(old_likelihood - likelihood) > CONVERGENCE and iteration < 300
        ):
            responsibility = weighted / evidence
            counts = responsibility.sum(axis=1)
            if np.any(counts < 0.0001 * n_values):
                counts = counts + 0.0001
            means = (responsibility * data).sum(axis=1) / counts
            variances = (responsibility * (data - means[:, None]) ** 2).sum(
                axis=1
            ) / counts
            proportions = counts / n_values
    proportions = proportions / proportions.sum()
    total = weighted.sum(axis=0)
    probability = np.divide(
        weighted[1:].sum(axis=0),
        total,
        out=np.zeros_like(total),
        where=total > 0,
    )
    return {
        "model": "GGM",
        "proportions": proportions,
        "means": means,
        "variances": variances,
        "probability": probability,
        "log_likelihood": likelihood,
        "iterations": iteration,
    }


def fit_gmm(data: np.ndarray, n_mixtures: int = 3) -> dict:
    """
    Function to fit a Gaussian mixture model by EM,
    MELODIC's fallback when the Gaussian/Gamma fit
    gives the background less than 40% of the values.
    The first Gaussian (started at the mean) is the
    background. Unlike MELODIC the number of Gaussians
    is fixed rather than chosen by the model evidence.

    Parameters
    ----------
    data: np.ndarray
        standardised data
    n_mixtures: int
        number of Gaussians

    Returns
    -------
    dict: dictionary
        proportions, means, variances,
        probability of each value not being
        background and the log likelihood
    """
    n_values = data.size
    variance = np.mean(data**2)
    centre = data.mean()
    means = np.array([centre, centre + np.sqrt(variance), centre - np.sqrt(variance)])[
        :n_mixtures
    ]
    variances = np.full(n_mixtures, variance)
    proportions = np.full(n_mixtures, 1 / n_mixtures)
    epsilon = np.log(n_values) / 1000
    old_likelihood = -np.inf
    weighted = None
    for iteration in range(1, 401):
        variances[variances < VARIANCE_FLOOR] = VARIANCE_FLOOR
        weighted = proportions[:, None] * np.vstack(
            [
                normal_pdf(data, mean, var)
                for mean, var in zip(means, variances, strict=True)
            ]
        )
        evidence = np.maximum(weighted.sum(axis=0), LIKELIHOOD_FLOOR)
        likelihood = float(np.log(evidence).sum())
        if likelihood - old_likelihood < epsilon and iteration > 20:
            break
        old_likelihood = likelihood
        responsibility = weighted / evidence
        counts = np.maximum(responsibility.sum(axis=1), 0.0001)
        means = (responsibility * data).sum(axis=1) / counts
        variances = (responsibility * (data - means[:, None]) ** 2).sum(axis=1) / counts
        proportions = counts / n_values
    total = weighted.sum(axis=0)
    probability = np.divide(
        weighted[1:].sum(axis=0),
        total,
        out=np.zeros_like(total),
        where=total > 0,
    )
    return {
        "model": "GMM",
        "proportions": proportions / proportions.sum(),
        "means": means,
        "variances": variances,
        "probability": probability,
        "log_likelihood": likelihood,
        "iterations": iteration,
    }


def mixture_model(values: np.ndarray, negative_tail: bool) -> dict:
    """
    Function to fit the mixture model to one
    component map (the elements in the mask only).
    Values are standardised before fitting and the
    parameters returned on the original scale.

    Parameters
    ----------
    values: np.ndarray
        component values in the mask
    negative_tail: bool
        model a negative tail (ICA)

    Returns
    -------
    dict: dictionary
        fit from fit_ggm or fit_gmm with
        means and variances on the data scale
        and a degenerate flag when the map
        has no non-Gaussian tail
    """
    values = np.asarray(values, dtype=np.float64)
    centre = values.mean()
    spread = values.std(ddof=1) if values.size > 1 else 0.0
    if values.size < 3 or not np.isfinite(spread) or spread == 0:
        return {
            "model": "none",
            "proportions": np.array([1.0]),
            "means": np.array([centre]),
            "variances": np.array([0.0]),
            "probability": np.zeros(values.size),
            "log_likelihood": np.nan,
            "iterations": 0,
            "degenerate": True,
        }
    data = (values - centre) / spread
    fit = fit_ggm(data, negative_tail)
    if fit["proportions"][0] < 0.4:
        fit = fit_gmm(data)
    fit["means"] = fit["means"] * spread + centre
    fit["variances"] = fit["variances"] * spread**2
    fit["degenerate"] = bool(
        fit["proportions"][0] > 0.999 or fit["probability"].sum() < 0.05
    )
    return fit


def null_threshold(
    values: np.ndarray, mean: float, variance: float, alpha: float = 0.05
) -> np.ndarray:
    """
    Function to keep values outside the central
    1 - alpha of the background Gaussian. MELODIC's
    fallback when the mixture model finds no tail.

    Parameters
    ----------
    values: np.ndarray
        component values
    mean: float
        background mean
    variance: float
        background variance
    alpha: float
        two sided false positive rate

    Returns
    -------
    np.ndarray: array
        boolean of values kept
    """
    from scipy.stats import norm

    if variance <= 0:
        return np.zeros(values.shape, dtype=bool)
    cdf = norm.cdf(values, loc=mean, scale=np.sqrt(variance))
    return (cdf >= 1 - 0.5 * alpha) | (cdf <= 0.5 * alpha)


def mixture_model_components(
    maps: np.ndarray, mask: np.ndarray, negative_tail: bool, mm_thresh: float = 0.5
) -> dict:
    """
    Function to fit the mixture model to every
    component of a set of maps.

    Parameters
    ----------
    maps: np.ndarray
        n elements by components (i.e noise normalised maps)
    mask: np.ndarray
        boolean of the n elements to model (the seed or
        tract space). Elements outside the mask get a
        probability of 0
    negative_tail: bool
        model a negative tail (ICA)
    mm_thresh: float
        posterior probability to threshold at

    Returns
    -------
    dict: dictionary
        probability (n by components),
        thresholded (maps kept where probability >= mm_thresh,
        otherwise 0) and fits (list of per component fits
        without the probability arrays)
    """
    col = colours()
    probability = np.zeros(maps.shape, dtype=np.float64)
    thresholded = np.zeros(maps.shape, dtype=np.float64)
    fits = []
    for comp in range(maps.shape[1]):
        values = maps[mask, comp]
        fit = mixture_model(values, negative_tail)
        probability[mask, comp] = fit["probability"]
        if fit["degenerate"]:
            keep = null_threshold(values, fit["means"][0], fit["variances"][0])
        else:
            keep = fit["probability"] >= mm_thresh
        thresholded[np.flatnonzero(mask)[keep], comp] = values[keep]
        fits.append({key: value for key, value in fit.items() if key != "probability"})
    n_degenerate = sum(fit["degenerate"] for fit in fits)
    if n_degenerate:
        nprint(
            f"{col['red']}{n_degenerate} component(s) had no non-Gaussian tail. "
            f"Their thresholded maps use a two sided p < 0.05 Gaussian null instead{col['reset']}"
        )
    return {"probability": probability, "thresholded": thresholded, "fits": fits}
