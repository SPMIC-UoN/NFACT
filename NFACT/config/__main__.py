from NFACT.base.cli_output import cli_entry, register_outdir
from NFACT.config.nfact_config_functions import (
    nfact_config_args,
    create_combined_algo_dict,
    save_to_json,
    create_subject_list,
    check_arguments,
    create_config,
    zip_nfact_pp_dir,
)
from NFACT.base.utils import error_and_exit
import os


@cli_entry("nfact_config", recursive=False)
def nfact_config_main() -> None:
    """
    Main nfact config function.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    args = nfact_config_args()
    check_arguments(args)
    if args["subject_list"]:
        print(f"Saving subject list to {args['output_dir']}\n")
        create_subject_list(args["subject_list"], args["output_dir"], args["file_name"])
        exit(0)

    if args["zip"]:
        zip_nfact_pp_dir(args["zip"])
        exit(0)

    if args["threshold"]:
        from NFACT.config.threshold_maps import threshold_nfact_maps

        register_outdir(os.path.abspath(args["threshold"]), recursive=True)
        threshold_nfact_maps(
            args["threshold"], args["zscore"], args["dim"], args["algo"]
        )
        exit(0)

    if args["decomp_only"]:
        arguments = create_combined_algo_dict()
        file_name = f"{args['file_name']}.decomp"
    if args["config"]:
        arguments = create_config()
        file_name = f"{args['file_name']}.pipeline"

    print(f"Saving {file_name}.config to {args['output_dir']}\n")
    try:
        save_to_json(args["output_dir"], arguments, file_name)
    except Exception as e:
        error_and_exit(False, f"Unable to save file due to {e}", False)
    exit(0)


if __name__ == "__main__":
    nfact_config_main()
