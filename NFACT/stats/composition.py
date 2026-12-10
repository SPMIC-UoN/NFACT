"""
Bayesian labelling and composition of components by the networks of a
binary atlas.

Each component is labelled by the network with the highest score:

- cosine (default): cosine similarity between the noise normalised map
  weighted by the mixture model posterior (P x zstat) and the network mask.
  It keeps the mixture model's evidence for each element and the strength
  of the loadings, so a strong network wins over a weak one mixed in,
  and it is neither biased to large nor to small networks.
- correlation: spatial (Pearson) correlation of the noise normalised map
  with the network mask, as FSL fslcc. It does not use the mixture model.

The probability that each network has the highest score comes from the
Bayesian bootstrap of the elements.

Each element (vertex or voxel) of a component has a posterior probability
of belonging to the component, from the mixture model. The expected share
of the component in each network (containment), the share of each network
the component covers (coverage) and the enrichment over chance are
calculated from these probabilities.

Neighbouring elements are not independent, so for the uncertainty the
counts are scaled by the number of resolution elements (resels) per
element, estimated from the smoothness of each component's probability
map (as FSL smoothest does for random field theory). Containment then has
a Beta posterior with a uniform prior, giving 95% highest density
intervals, and the bootstrap weights have a concentration of the resels
per element, so its effective sample size is the number of resels.
"""

import numpy as np

FWHM_FACTOR = np.sqrt(8 * np.log(2))
N_BOOTSTRAP = 1000


def fwhm_from_correlation(correlation: float, distance: float) -> float:
    """
    Function to get the full width at half maximum
    of a Gaussian random field from the correlation
    of neighbours a given distance apart:
    correlation = exp(-distance^2 / (4 sigma^2)).

    Parameters
    ----------
    correlation: float
        correlation of neighbouring elements
    distance: float
        distance between neighbours

    Returns
    -------
    float: float
        FWHM (same units as distance). 0 if
        neighbours are uncorrelated, inf if
        perfectly correlated
    """
    if not np.isfinite(correlation) or correlation <= 0:
        return 0.0
    if correlation >= 1:
        return np.inf
    sigma_squared = -(distance**2) / (4 * np.log(correlation))
    return float(FWHM_FACTOR * np.sqrt(sigma_squared))


def neighbour_correlation(values: np.ndarray, pairs: np.ndarray) -> float:
    """
    Function to get the correlation of values
    over pairs of neighbouring elements

    Parameters
    ----------
    values: np.ndarray
        values of each element
    pairs: np.ndarray
        n pairs by 2 element indices

    Returns
    -------
    float: float
        correlation, NaN if not defined
    """
    if pairs.shape[0] < 3:
        return np.nan
    first, second = values[pairs[:, 0]], values[pairs[:, 1]]
    if first.std() == 0 or second.std() == 0:
        return np.nan
    return float(np.corrcoef(first, second)[0, 1])


def clamp_resels(resels: float, n_elements: int) -> float:
    """
    Function to keep the number of resels
    between 1 and the number of elements

    Parameters
    ----------
    resels: float
        estimated resels
    n_elements: int
        number of elements

    Returns
    -------
    float: float
        resels
    """
    if not np.isfinite(resels):
        return float(n_elements) if resels > 0 else 1.0
    return float(min(max(resels, 1.0), n_elements))


def load_mesh(surface_path: str) -> dict:
    """
    Function to load the edges, edge lengths
    and vertex areas of a surface mesh

    Parameters
    ----------
    surface_path: str
        path to surf.gii

    Returns
    -------
    dict: dictionary
        edges (n by 2), lengths and areas
    """
    import nibabel as nib

    surface = nib.load(surface_path)
    coords = surface.agg_data("NIFTI_INTENT_POINTSET")
    triangles = surface.agg_data("NIFTI_INTENT_TRIANGLE")
    edges = np.vstack(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]]]
    )
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    cross = np.cross(
        coords[triangles[:, 1]] - coords[triangles[:, 0]],
        coords[triangles[:, 2]] - coords[triangles[:, 0]],
    )
    triangle_area = 0.5 * np.linalg.norm(cross, axis=1)
    areas = np.bincount(
        triangles.ravel(), np.repeat(triangle_area / 3, 3), coords.shape[0]
    )
    lengths = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)
    return {"edges": edges, "lengths": lengths, "areas": areas}


def surface_resels(values: np.ndarray, mask: np.ndarray, mesh: dict) -> float:
    """
    Function to estimate the resels of a
    surface map: area / FWHM^2

    Parameters
    ----------
    values: np.ndarray
        value at each vertex
    mask: np.ndarray
        boolean of vertices to use
    mesh: dict
        mesh from load_mesh

    Returns
    -------
    float: float
        number of resels
    """
    in_mask = mask[mesh["edges"][:, 0]] & mask[mesh["edges"][:, 1]]
    correlation = neighbour_correlation(values, mesh["edges"][in_mask])
    if not np.isfinite(correlation):
        return float(mask.sum())
    fwhm = fwhm_from_correlation(correlation, mesh["lengths"][in_mask].mean())
    if fwhm == 0:
        return float(mask.sum())
    return clamp_resels(mesh["areas"][mask].sum() / fwhm**2, int(mask.sum()))


def volume_resels(values: np.ndarray, mask: np.ndarray) -> float:
    """
    Function to estimate the resels of a volume map:
    voxels / (FWHMx * FWHMy * FWHMz), with FWHMs in voxels

    Parameters
    ----------
    values: np.ndarray
        3D map
    mask: np.ndarray
        3D boolean of voxels to use

    Returns
    -------
    float: float
        number of resels
    """
    n_voxels = int(mask.sum())
    flat_index = np.arange(mask.size).reshape(mask.shape)
    flat_values = values.reshape(-1)
    fwhm_product = 1.0
    for axis in range(3):
        if mask.shape[axis] < 2:
            continue
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[axis] = slice(0, -1)
        upper[axis] = slice(1, None)
        both = mask[tuple(lower)] & mask[tuple(upper)]
        pairs = np.column_stack(
            [flat_index[tuple(lower)][both], flat_index[tuple(upper)][both]]
        )
        correlation = neighbour_correlation(flat_values, pairs)
        fwhm = fwhm_from_correlation(correlation, 1.0)
        fwhm_product *= max(fwhm, 1.0) if np.isfinite(fwhm) else n_voxels
    return clamp_resels(n_voxels / fwhm_product, n_voxels)


def credible_interval(successes: np.ndarray, total: float) -> tuple:
    """
    Function to get the 95% highest density interval
    of a proportion with a uniform prior:
    Beta(1 + successes, 1 + total - successes).
    The posterior mode is successes / total, so
    the interval always contains the observed share.

    Parameters
    ----------
    successes: np.ndarray
        effective counts in each network
    total: float
        effective count of the component

    Returns
    -------
    tuple: tuple
        lower and upper bounds
    """
    from scipy.stats import beta

    alpha = 1 + np.asarray(successes, dtype=np.float64)
    beta_param = 1 + np.maximum(total - np.asarray(successes, dtype=np.float64), 0)
    lower_tail = np.linspace(0, 0.05, 201)[:, None]
    lower = beta.ppf(lower_tail, alpha, beta_param)
    upper = beta.ppf(lower_tail + 0.95, alpha, beta_param)
    narrowest = np.argmin(upper - lower, axis=0)
    columns = np.arange(alpha.size)
    return lower[narrowest, columns], upper[narrowest, columns]


def component_composition(
    probability: np.ndarray,
    masks: np.ndarray,
    resels_per_element: np.ndarray,
) -> dict:
    """
    Function to get the composition of one component

    Parameters
    ----------
    probability: np.ndarray
        posterior probability of each element
        belonging to the component
    masks: np.ndarray
        elements by networks boolean
    resels_per_element: np.ndarray
        resels per element for each element
        (NaN if unknown)

    Returns
    -------
    dict: dictionary
        size, effective_size and per network
        containment, lower, upper, coverage
        and enrichment
    """
    n_networks = masks.shape[1]
    weights = masks.astype(np.float64)
    size = float(probability.sum())
    network_size = weights.sum(axis=0)
    chance = network_size / probability.size
    empty = np.full(n_networks, np.nan)
    if size == 0:
        return {
            "size": 0.0,
            "effective_size": 0.0,
            "containment": empty,
            "lower": empty,
            "upper": empty,
            "coverage": np.zeros(n_networks),
            "enrichment": empty,
        }
    inside = probability @ weights
    containment = inside / size
    coverage = np.divide(
        inside, network_size, out=np.zeros(n_networks), where=network_size > 0
    )
    enrichment = np.divide(
        containment, chance, out=np.full(n_networks, np.nan), where=chance > 0
    )
    result = {
        "size": size,
        "containment": containment,
        "coverage": coverage,
        "enrichment": enrichment,
        "effective_size": np.nan,
        "lower": empty,
        "upper": empty,
    }
    if np.isnan(resels_per_element).any():
        return result
    effective = probability * resels_per_element
    effective_size = float(effective.sum())
    lower, upper = credible_interval(effective @ weights, effective_size)
    result.update({"effective_size": effective_size, "lower": lower, "upper": upper})
    return result


def label_values(
    zstat: np.ndarray, probability: np.ndarray, negative_tail: bool
) -> tuple:
    """
    Function to get the values that label a
    component. Cosine uses the noise normalised
    map weighted by the posterior probability of
    each element being signal (P x zstat), so no
    threshold is needed. Correlation uses the
    noise normalised map. ICA maps use the absolute
    value, as their sign is arbitrary.

    Parameters
    ----------
    zstat: np.ndarray
        noise normalised map of one component
    probability: np.ndarray
        mixture model posterior probability
    negative_tail: bool
        the mixture model had a negative tail (ICA)

    Returns
    -------
    tuple: tuple
        cosine weights and correlation values
    """
    magnitude = np.abs(zstat) if negative_tail else np.maximum(zstat, 0)
    correlation = np.abs(zstat) if negative_tail else zstat
    return probability * magnitude, correlation


def weighted_scores(
    values: np.ndarray, masks: np.ndarray, method: str, sample_weights: np.ndarray
) -> np.ndarray:
    """
    Function to score every network against a
    component, with the elements weighted by
    sample_weights (ones for the observed score,
    Bayesian bootstrap weights for the posterior).

    cosine: sum(g v m) / sqrt(sum(g v^2) sum(g m))
    correlation: weighted Pearson correlation of v and m

    Parameters
    ----------
    values: np.ndarray
        (elements,) cosine weights or correlation values
    masks: np.ndarray
        elements by networks boolean
    method: str
        cosine or correlation
    sample_weights: np.ndarray
        draws by elements weights

    Returns
    -------
    np.ndarray: array
        draws by networks scores (NaN where undefined)
    """
    weights = masks.astype(np.float64)
    in_network = sample_weights @ weights
    inside = sample_weights @ (values[:, None] * weights)
    square = sample_weights @ values**2
    with np.errstate(divide="ignore", invalid="ignore"):
        if method == "cosine":
            return inside / np.sqrt(square[:, None] * in_network)
        total = sample_weights.sum(axis=1)[:, None]
        mean_value = (sample_weights @ values)[:, None] / total
        mean_mask = in_network / total
        covariance = inside / total - mean_value * mean_mask
        variance_value = square[:, None] / total - mean_value**2
        variance_mask = mean_mask - mean_mask**2
        return covariance / np.sqrt(variance_value * variance_mask)


def network_scores(values: np.ndarray, masks: np.ndarray, method: str) -> np.ndarray:
    """
    Function to get the observed score of every
    network for a component.

    Parameters
    ----------
    values: np.ndarray
        (elements,) cosine weights or correlation values
    masks: np.ndarray
        elements by networks boolean
    method: str
        cosine or correlation

    Returns
    -------
    np.ndarray: array
        score of each network
    """
    return weighted_scores(values, masks, method, np.ones((1, values.size)))[0]


def bootstrap_probability_best(
    values: np.ndarray,
    masks: np.ndarray,
    method: str,
    resels_per_element: np.ndarray,
) -> np.ndarray:
    """
    Function to get the posterior probability that
    each network has the highest score, by the
    Bayesian bootstrap (Rubin 1981). The elements
    get Dirichlet weights with a concentration of
    the resels per element, so the effective sample
    size is the number of resels and not the
    number of (correlated) elements.

    Parameters
    ----------
    values: np.ndarray
        (elements,) cosine weights or correlation values
    masks: np.ndarray
        elements by networks boolean
    method: str
        cosine or correlation
    resels_per_element: np.ndarray
        (elements,) resels per element

    Returns
    -------
    np.ndarray: array
        probability for each network (NaN if the
        smoothness is unknown)
    """
    n_networks = masks.shape[1]
    if np.isnan(resels_per_element).any() or values.size == 0:
        return np.full(n_networks, np.nan)
    if method == "cosine":
        keep = (values > 1e-3 * values.max()) | masks.any(axis=1)
        values, masks, resels_per_element = (
            values[keep],
            masks[keep],
            resels_per_element[keep],
        )
    rng = np.random.default_rng(0)
    wins = np.zeros(n_networks)
    chunk = max(1, min(N_BOOTSTRAP, int(2e7 // max(values.size, 1))))
    for start in range(0, N_BOOTSTRAP, chunk):
        n_draws = min(chunk, N_BOOTSTRAP - start)
        sample_weights = rng.gamma(resels_per_element, size=(n_draws, values.size))
        scores = weighted_scores(values, masks, method, sample_weights)
        wins += np.bincount(
            np.nan_to_num(scores, nan=-np.inf).argmax(axis=1), minlength=n_networks
        )
    return wins / N_BOOTSTRAP


def value_at(values: np.ndarray, index: int) -> float:
    """
    Function to get a value of a network,
    or NaN if there is no network.

    Parameters
    ----------
    values: np.ndarray
        value of each network
    index: int
        network index or None

    Returns
    -------
    float: float
        value or NaN
    """
    return values[index] if index is not None else np.nan


def composition_tables(
    probability: np.ndarray,
    zstat: np.ndarray,
    network_masks: dict,
    resels_per_element: np.ndarray,
    fits: list,
    mm_thresh: float,
    label_by: str = "cosine",
    negative_tail: bool = False,
) -> tuple:
    """
    Function to label every component by the
    networks of an atlas and get its composition.

    Parameters
    ----------
    probability: np.ndarray
        elements by components posterior probabilities
    zstat: np.ndarray
        elements by components noise normalised maps
    network_masks: dict
        network name to boolean mask of the elements
    resels_per_element: np.ndarray
        elements by components resels per element
        (NaN where the smoothness is unknown)
    fits: list
        mixture model fit of each component
    mm_thresh: float
        probability for counting active elements
    label_by: str
        cosine (default) or correlation
    negative_tail: bool
        the mixture model had a negative tail (ICA)

    Returns
    -------
    tuple: tuple
        definitions (one row per component) and
        composition (one row per component and network)
        pd.DataFrames
    """
    import pandas as pd

    names = list(network_masks)
    masks = np.column_stack([network_masks[name] for name in names])
    cross_check = "correlation" if label_by == "cosine" else "cosine"
    definitions, composition = [], []
    for comp in range(probability.shape[1]):
        result = component_composition(
            probability[:, comp], masks, resels_per_element[:, comp]
        )
        cosine_values, correlation_values = label_values(
            zstat[:, comp], probability[:, comp], negative_tail
        )
        label_input = {"cosine": cosine_values, "correlation": correlation_values}
        scores = {
            method: network_scores(label_input[method], masks, method)
            for method in label_input
        }
        best_probability = bootstrap_probability_best(
            label_input[label_by], masks, label_by, resels_per_element[:, comp]
        )
        observed = np.nan_to_num(scores[label_by], nan=-np.inf)
        order = np.argsort(-observed) if result["size"] > 0 else np.array([], dtype=int)
        best = order[0] if order.size else None
        runner_up = order[1] if order.size > 1 else None
        other = np.nan_to_num(scores[cross_check], nan=-np.inf)
        definitions.append(
            {
                "component": comp,
                "network": names[best] if best is not None else "",
                "label_by": label_by,
                "score": value_at(scores[label_by], best),
                "probability_best": value_at(best_probability, best),
                "runner_up": names[runner_up] if runner_up is not None else "",
                "runner_up_score": value_at(scores[label_by], runner_up),
                "cross_check_network": names[int(other.argmax())]
                if best is not None
                else "",
                "containment": value_at(result["containment"], best),
                "coverage": value_at(result["coverage"], best),
                "enrichment": value_at(result["enrichment"], best),
                "size": result["size"],
                "active_elements": int((probability[:, comp] >= mm_thresh).sum()),
                "effective_size": result["effective_size"],
                "mixture_model": fits[comp]["model"],
                **{name: scores[label_by][idx] for idx, name in enumerate(names)},
            }
        )
        composition.extend(
            {
                "component": comp,
                "network": name,
                "cosine": scores["cosine"][idx],
                "correlation": scores["correlation"][idx],
                "probability_best": best_probability[idx],
                "containment": result["containment"][idx],
                "containment_lower": result["lower"][idx],
                "containment_upper": result["upper"][idx],
                "coverage": result["coverage"][idx],
                "enrichment": result["enrichment"][idx],
            }
            for idx, name in enumerate(names)
        )
    return pd.DataFrame(definitions), pd.DataFrame(composition)
