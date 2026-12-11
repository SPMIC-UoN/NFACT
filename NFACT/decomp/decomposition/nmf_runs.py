import numpy as np
from NFACT.decomp.decomposition.sso.sso_functions import load_initialisation
from NFACT.base.utils import colours, error_and_exit, ignore_convergence_warnings

import os
import warnings
from NFACT.base.gpu import find_free_gpu_uuid


def nmf_gpu_run(
    parameters: dict,
    fdt_matrix: np.ndarray,
    W_mat: np.ndarray = None,
    H_mat: np.ndarray = None,
) -> dict:
    """
    Function to run nmf on GPU.

    Runs in float32 (see gpu_nmf.float32_gpu_nmf).
    Falls back to the CPU (scikit-learn) when no
    GPU is free.

    Parameters
    ----------
    parameters: dict
        dictionary of hyperparameters
    fdt_matrix: np.ndarray
        fdt_matrix to decompose
    W_mat: np.ndarray
        initialisation matrix for the grey
        matter (seeds x components)
    H_mat: np.ndarray
        initialisation matrix for the white
        matter (components x tract)

    Returns
    -------
    dict: dictionary
        dictionary of grey and white matter
        components
    """
    import torch
    from NFACT.decomp.decomposition.gpu_nmf import float32_gpu_nmf

    warnings.filterwarnings("ignore", message=".*Attempting to run cuBLAS.*")
    col = colours()
    gpu_uuid = find_free_gpu_uuid()
    if not gpu_uuid:
        print(f"{col['red']}Warning: No free GPU found, using CPU{col['reset']}")
        print(f"{col['pink']}Using:{col['reset']} CPU")
        return nmf_decomp(parameters, fdt_matrix, W_mat, H_mat)

    print(f"{col['pink']}Using:{col['reset']} GPU")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    torch.cuda.empty_cache()
    try:
        decomposition = float32_gpu_nmf(
            fdt_matrix,
            n_components=parameters["n_components"],
            l1_penalty=parameters["alpha_W"] * parameters["l1_ratio"],
            l2_penalty=parameters["alpha_W"] * (1 - parameters["l1_ratio"]),
            max_iter=parameters.get("max_iter", 200),
            tol=parameters.get("tol", 1e-4),
            grey_init=W_mat,
            white_init=H_mat,
        )
    except torch.cuda.OutOfMemoryError:
        import scipy.sparse as sps

        if sps.issparse(fdt_matrix):
            matrix_gb = fdt_matrix.nnz * 16 / 1e9
            layout = "as a sparse matrix and its transpose"
        else:
            matrix_gb = fdt_matrix.shape[0] * fdt_matrix.shape[1] * 4 / 1e9
            layout = "in float32"
        error_and_exit(
            False,
            f"GPU ran out of memory. The matrix needs {matrix_gb:.1f} GB {layout} "
            "on the GPU plus the components. Use a GPU with more memory or run on the CPU.",
        )
    except Exception as e:
        error_and_exit(False, f"Unable to perform GPU NMF due to {e}")
    return {
        "grey_components": decomposition["grey_components"],
        "white_components": decomposition["white_components"],
    }


@ignore_convergence_warnings
def nmf_decomp(
    parameters: dict,
    fdt_matrix: np.ndarray,
    W_mat: np.ndarray = None,
    H_mat: np.ndarray = None,
) -> dict:
    """
    Function to perform NMF.

    Parameters
    ----------
    parameters: dict
        dictionary of hyperparameters
    fdt_matrix: np.ndarray
        matrix to perform decomposition
        on
    W_mat: ndarray
        previous W matrix to initiate
        an NMF run on
    H_mat: ndarray
        previous H matrix to initiate
        an NMF run on

    Returns
    -------
    dict: dictionary
        dictionary of grey and white matter
        components
    """
    from sklearn.decomposition import NMF

    if W_mat is not None and H_mat is not None:
        parameters = parameters.copy()
        parameters["init"] = "custom"

    decomp = NMF(**parameters)
    try:
        grey_matter = decomp.fit_transform(fdt_matrix, W=W_mat, H=H_mat)
    except Exception as e:
        error_and_exit(False, f"Unable to perform NMF due to {e}")
    return {"grey_components": grey_matter, "white_components": decomp.components_}


def which_nmf(gpu: bool) -> object:
    """
    Function to return the correct nmf function based on gpu

    Parameters
    ----------
    gpu: bool
        whether to use gpu

    Returns
    -------
    object: nmf function
        which nmf function to use
    """
    return nmf_gpu_run if gpu else nmf_decomp


def nmf_run(fdt_matrix: np.ndarray, parameters: dict, args: dict) -> dict:
    """
    Function to run nmf, either sso run
    or singular run.

    Parameters
    ----------
    fdt_matrix: np.ndarray
        fdt_matrix to decompose
    parameters: dict
        NMF parameters
    args: dict
        cmd arguments

    Returns
    -------
    dict: dictionary
        dictionary of grey and white matter
        components
    """
    col = colours()
    nmf = which_nmf(args["gpu"])
    nmf_string = f"{col['pink']}NMF Mode:{col['reset']} "
    if args["no_sso"] and (args["gm_matrix"] or args["wm_matrix"]):
        error_and_exit(
            False,
            "Unlcear which type of run to perform. Either use --no-sso or give initialisation matricies not both",
        )
    if args["wm_matrix"] or args["gm_matrix"]:
        intialisation_mat = load_initialisation(args["gm_matrix"], args["wm_matrix"])

        if intialisation_mat:
            print(nmf_string + "Initialisation Run")
            parameters["n_components"] = intialisation_mat["wm_mat"].shape[0]
            return nmf(
                parameters,
                fdt_matrix,
                W_mat=np.ascontiguousarray(intialisation_mat["gm_mat"]),
                H_mat=np.ascontiguousarray(intialisation_mat["wm_mat"]),
            )
    if args["no_sso"]:
        print(nmf_string + "Single Run")
        return nmf(parameters, fdt_matrix)

    print(nmf_string + "SSO")
    from NFACT.decomp.decomposition.sso.nmfsso import sso_run

    return sso_run(fdt_matrix, parameters, args, col)
