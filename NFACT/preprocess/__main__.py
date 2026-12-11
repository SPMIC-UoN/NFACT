from NFACT.base.cli_output import cli_entry, register_outdir
from NFACT.preprocess.nfactpp import pre_processing
from NFACT.preprocess.nfactpp_functions import seedref
from NFACT.preprocess.nfactpp_args import nfact_pp_args
from NFACT.preprocess.nfactpp_setup import (
    check_ptx_options_are_valid,
    check_provided_img,
)
from NFACT.preprocess.img_processing import wb_cmd
from NFACT.base.utils import error_and_exit, colours
from NFACT.base.signithandler import Signit_handler
from NFACT.base.filesystem import read_file_to_list, make_directory, delete_folder
from NFACT.base.setup import (
    check_subject_exist,
    return_list_of_subjects_from_file,
    does_list_of_subjects_exist,
    check_arguments,
    check_fsl_is_installed,
)
from NFACT.base.cluster_support import processing_cluster
from NFACT.config.nfact_config_functions import create_subject_list
import os


def check_stop_arguments(arg: dict) -> dict:
    """
    Function to check the stop mask arguments
    (--pial and --no_stop) and fill in defaults
    for configs that do not have them.

    Parameters
    ----------
    arg: dict
        command line arguments

    Returns
    -------
    arg: dict
        command line arguments
    """
    error_and_exit(
        not arg.get("stop"),
        "--stop/-S has been replaced by --pial. The seeds are now the default "
        "wtstop masks and --pial gives the pial surfaces as stop masks",
    )
    arg["pial"] = arg.get("pial") or False
    arg["no_stop"] = arg.get("no_stop", False)
    error_and_exit(
        not (arg["no_stop"] and arg["pial"]),
        "Unclear whether to use stop masks. Remove either --pial or --no_stop",
    )
    error_and_exit(
        not (arg["pial"] and arg["file_tree"]),
        "--pial cannot be used with --file_tree. Add a (pial) entry to the filetree instead",
    )
    return arg


def stop_mask_description(arg: dict) -> str:
    """
    Function to describe which stop
    masks will be used.

    Parameters
    ----------
    arg: dict
        processed command line arguments

    Returns
    -------
    str: string object
        description of the stop masks
    """
    if arg["no_stop"]:
        return "none"
    if arg["pial"]:
        return "seeds as wtstop, pial surfaces as stop"
    if arg["file_tree"]:
        return "seeds as wtstop, pial surfaces as stop if the filetree has (pial)"
    return "seeds as wtstop"


@cli_entry("nfact_pp")
def nfact_pp_main(arg: dict = None):
    """
    Main nfact_pp function.

    Parameters
    ----------
    arg: dict
        Set of command line arguments
        from nfact_pipeline
        Default is None

    Returns
    -------
    None
    """

    to_exit = False
    if not arg:
        arg = nfact_pp_args()
        to_exit = True

    handler = Signit_handler()
    col = colours()
    # Check that complusory arguments given
    if not arg["file_tree"]:
        check_arguments(arg, ["outdir", "list_of_subjects", "seed", "warps"])

    if arg["n_cores"] and arg["cluster"]:
        error_and_exit(
            False,
            "Unclear whether to parallel process locally or to submit to cluster. Remove either --n_cores or --cluster",
        )
    if arg["absolute"] and arg["file_tree"]:
        error_and_exit(
            False,
            "Unclear how to process inputs. Please provide either --absolute or --file_tree ",
        )

    arg = check_stop_arguments(arg)

    if arg["downsample"]:
        if not arg["file_tree"]:
            error_and_exit(
                False, "Downsampling currently only supported with a given filetree."
            )
        # Check workbench is available
        try:
            wb_cmd(["-help"])
        except FileNotFoundError:
            error_and_exit(False, "Unable to locate workbench. Check it is installed")

    # Error handle if FSL not installed or loaded
    check_fsl_is_installed()

    # Error handle list of subjects
    error_and_exit(
        does_list_of_subjects_exist(arg["list_of_subjects"]),
        "List of subjects doesn't exist.",
    )
    arg["list_of_subjects"] = return_list_of_subjects_from_file(arg["list_of_subjects"])
    check_subject_exist(arg["list_of_subjects"])

    print(
        f"{col['darker_pink']}Using:{col['reset']} {('GPU' if arg['gpu'] else 'CPU')}"
    )

    nfact_pp_directory = os.path.join(arg["outdir"], "nfact_pp")
    register_outdir(nfact_pp_directory)
    if arg["overwrite"]:
        delete_folder(nfact_pp_directory)
    make_directory(nfact_pp_directory)

    if arg["cluster"]:
        arg = processing_cluster(arg)

    print(
        f"{col['darker_pink']}Filetree:{col['reset']} {arg['file_tree'].lower()} "
    ) if arg["file_tree"] else None

    print(
        f"{col['darker_pink']}Inputs:{col['reset']} Seeds and ROIS treated as absolute paths"
    ) if arg["absolute"] else None

    print(f"{col['darker_pink']}Stop masks:{col['reset']} {stop_mask_description(arg)}")

    if arg["exclusion"]:
        check_provided_img(arg["exclusion"], "Cannot find exclusion mask")

    if arg["ptx_options"]:
        try:
            arg["ptx_options"] = read_file_to_list(arg["ptx_options"])
            arg["ptx_options"] = [arg.strip() for arg in arg["ptx_options"]]

        except Exception as e:
            error_and_exit(False, f"Unable to read ptx_options text file due to {e}")
        check_ptx_options_are_valid(arg["ptx_options"])

    arg["seedref"] = seedref(arg["seedref"])

    pre_processing(arg, handler)
    create_subject_list(nfact_pp_directory, nfact_pp_directory, "nfact_config")
    if to_exit:
        print("NFACT PP has Finished")
        exit(0)


if __name__ == "__main__":
    nfact_pp_main()
