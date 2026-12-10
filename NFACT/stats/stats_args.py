from NFACT.base.utils import colours
from NFACT.base.base_args import (
    algo_arg,
    nfact_decomp_folder,
    set_up_args,
)
import argparse
import sys


def valid_options() -> list:
    """
    Function to get valid options

    Parameters
    -----------
    None

    Returns
    -------
    list: list[str]
        list of valid options
    """
    return ["loadings", "statsmap", "interp"]


def invalid_options(option: str, avaiable_options: list) -> None:
    """
    Function to print and exit
    after an invalid option
    was given

    Parameters
    ----------
    option: str
        str of option given
    avaiable_options: list
        list of avaiable options

    Returns
    -------
    None
    """
    col = colours()
    print(nfact_stats_splash())
    print(f"{col['red']}{option}{col['reset']} is an invalid option")
    print("Please specify from", *avaiable_options)
    print("or run --help")
    exit(1)


def usage_message() -> None:
    """
    Function to print a basic
    usage message and exit

    Parameters
    ----------
    None

    Returns
    -------
    str: string
        string of usage message
    """
    print(f"""
    {nfact_stats_splash()}
NFACT Stats has three sub functions. 
    - loadings. Calculates How similar the dual regression is to the group level
    - statsmap. Creates from given component numbers a single map of those components
    - interp. Mixture models the group components and defines them by their composition of grey and/or white matter atlas networks

RUN: 
nfact_stats loadings --help 
\tOR:
nfact_stats statsmap --help
\tOR:
nfact_stats interp --help
for further info
    """)
    exit(0)


def check_subcommand() -> None:
    """
    Function to check the subcommand
    given to nfact stats.

    Parameters
    -----------
    None

    Returns
    -------
    None
    """

    avaiable_options = valid_options()
    if len(sys.argv) <= 1 or sys.argv[1] in ["-h", "--help"]:
        usage_message()
    if sys.argv[1] not in avaiable_options:
        invalid_options(sys.argv[1], avaiable_options)


def comp_loading_args(args: object) -> None:
    """
    Component loading cmd arguments

    Parameters
    ----------
    args:  object
        Argparse object

    Returns
    -------
    None
    """
    col = colours()
    comp_args = args.add_parser("loadings", help="Calculate component loadings")
    comp_args.add_argument(
        "-O",
        "--overwrite",
        dest="overwrite",
        action="store_true",
        default=False,
        help="Overwrites previous file structure",
    )
    set_up_args(comp_args, col)
    decomp_args = comp_args.add_argument_group(
        f"{col['plum']}Decomp options{col['reset']}"
    )

    nfact_decomp_folder(decomp_args)
    algo_arg(decomp_args)
    stats_args = comp_args.add_argument_group(
        f"{col['darker_pink']}Stats options{col['reset']}"
    )
    stats_args.add_argument(
        "-t",
        "--threshold",
        dest="threshold",
        default=2,
        type=int,
        help="""
        Threshold components so that component
        loadings reflect connectivity patterns
        not noise. 
        """,
    )
    stats_args.add_argument(
        "-C",
        "--no_csv",
        dest="no_csv",
        action="store_true",
        default=False,
        help="""
        Save Component Loadings as a npy file
        rather than as a csv file
        """,
    )


def stat_map_args(args) -> dict:
    """
    Function to get arguements
    to run NFACT stat map args

    Parameters
    -----------
    None

    Returns
    -------
    dict: dictionary object
        dict of arguments
    """
    col = colours()
    stats_args = args.add_parser("statsmap", help="Create a statsmap")
    set_up_args(stats_args, col)
    stats_args.add_argument(
        "-O",
        "--overwrite",
        dest="overwrite",
        action="store_true",
        default=False,
        help="Overwrites previous file structure",
    )
    decomp_args = stats_args.add_argument_group(
        f"{col['plum']}Decomp options{col['reset']}"
    )

    nfact_decomp_folder(decomp_args)
    algo_arg(decomp_args)
    map_args = stats_args.add_argument_group(
        f"{col['pink']}Statsmap options{col['reset']}"
    )
    map_args.add_argument(
        "-c",
        "--components",
        dest="components",
        type=int,
        nargs="+",
        help="""
        Components to merge. Provide as space separated list of integers. E.g. -c 1 2 3
        """,
    )
    map_args.add_argument(
        "-m",
        "--map_name",
        dest="map_name",
        default="",
        help="""
        Name to call the maps (i.e if merging components asscoiated with a network call it networkx)
        """,
    )
    map_args.add_argument(
        "-t",
        "--threshold",
        dest="threshold",
        default=2,
        type=int,
        help="""
        Threshold components so that component
        loadings reflect connectivity patterns
        not noise.
        """,
    )
    map_args.add_argument(
        "-G",
        "--group-only",
        dest="group-only",
        action="store_true",
        help="""
        Only do group level stats map. Doesn't need a subject list
        """,
    )
    map_args.add_argument(
        "-S",
        "--skip",
        dest="skip",
        default=False,
        action="store_true",
        help="""
        Skip creating variance maps and only creates a statsmap.
        """,
    )


def interp_args(args) -> None:
    """
    Function to get arguments
    to run NFACT interp

    Parameters
    -----------
    args: object
        Argparse subparsers object

    Returns
    -------
    None
    """
    col = colours()
    interp_parser = args.add_parser(
        "interp",
        help="Define group components by their composition of grey and/or white matter atlas networks",
    )
    interp_parser.add_argument(
        "-O",
        "--overwrite",
        dest="overwrite",
        action="store_true",
        default=False,
        help="Overwrites previous file structure",
    )
    interp_parser.add_argument(
        "-o",
        "--outdir",
        dest="outdir",
        help="Path to output directory",
    )
    decomp_args = interp_parser.add_argument_group(
        f"{col['plum']}Decomp options{col['reset']}"
    )
    nfact_decomp_folder(decomp_args)
    algo_arg(decomp_args)
    mixture_args = interp_parser.add_argument_group(
        f"{col['purple']}Mixture model options{col['reset']}"
    )
    mixture_args.add_argument(
        "--mm_thresh",
        dest="mm_thresh",
        default=0.5,
        type=float,
        help="""
        Posterior probability for the thresholded mixture model
        maps (as MELODIC --mmthresh). Default is 0.5. The
        labelling uses the probabilities, not this threshold.
        """,
    )
    mixture_args.add_argument(
        "--label_by",
        dest="label_by",
        default="cosine",
        type=str.lower,
        choices=["cosine", "correlation"],
        help="""
        How to name each component. cosine (default): cosine
        similarity of the mixture model weighted map (P x zstat)
        with each network. correlation: spatial correlation of
        the noise normalised map with each network (as fslcc),
        without the mixture model. Both scores are always written
        to the composition csv.
        """,
    )
    mixture_args.add_argument(
        "-s",
        "--seeds",
        dest="seeds",
        default=None,
        help="""
        Text file of the seeds used in nfact_decomp (i.e
        nfact_pp/seeds_for_decomp.txt). Only needed if the
        seeds in the nfact_decomp log are not right. Used
        to noise normalise the components.
        """,
    )
    mixture_args.add_argument(
        "-r",
        "--roi",
        dest="roi",
        default=None,
        help="""
        Text file of the medial wall ROIs used in nfact_decomp
        (i.e nfact_pp/roi_for_decomp.txt). Only needed if the
        ROIs in the nfact_decomp log do not exist and NFACT
        can not tell the seed vertices from the components.
        """,
    )
    atlas_args = interp_parser.add_argument_group(
        f"{col['pink']}Grey matter atlas options{col['reset']}"
    )
    atlas_args.add_argument(
        "-A",
        "--atlas",
        dest="atlas",
        nargs="+",
        help="""
        Atlas file(s). A dlabel/dscalar cifti, L and R
        label.gii files and/or a nifti volume of
        integer labels. 0 is treated as unlabelled.
        """,
    )
    atlas_args.add_argument(
        "-L",
        "--labels",
        dest="labels",
        default=None,
        help="""
        csv of label names (first column label value, second name)
        or an FSL atlas xml. Overrides names stored in the atlas.
        Required to name a nifti atlas.
        """,
    )
    atlas_args.add_argument(
        "--atlas_surfaces",
        dest="atlas_surfaces",
        nargs=2,
        default=None,
        metavar=("LEFT", "RIGHT"),
        help="""
        Left and right surfaces of the atlas resolution.
        Needed with --component_surfaces when the atlas and
        components have different numbers of vertices.
        """,
    )
    atlas_args.add_argument(
        "--component_surfaces",
        dest="component_surfaces",
        nargs=2,
        default=None,
        metavar=("LEFT", "RIGHT"),
        help="""
        Left and right surfaces of the component resolution,
        in the same space as --atlas_surfaces (i.e both inflated).
        """,
    )
    atlas_args.add_argument(
        "-m",
        "--name",
        dest="name",
        default="atlas",
        help="""
        Name of the grey matter atlas used to name the output
        (G_<name>_<algo>_dim<dim>_definitions.csv). Default is atlas.
        """,
    )
    wm_args = interp_parser.add_argument_group(
        f"{col['darker_pink']}White matter atlas options{col['reset']}"
    )
    wm_args.add_argument(
        "-W",
        "--wm_atlas",
        dest="wm_atlas",
        default=None,
        help="""
        White matter atlas nifti, in the same space as the white
        matter components (i.e MNI). A 3D image of integer labels
        (i.e JHU-ICBM-labels) or a 4D probabilistic atlas with one
        volume per tract (i.e XTRACT, JHU-ICBM-tracts-prob).
        """,
    )
    wm_args.add_argument(
        "--wm_labels",
        dest="wm_labels",
        default=None,
        help="""
        csv (first column label value, or volume number from 0 for a
        4D atlas, second name) or an FSL atlas xml
        (i.e $FSLDIR/data/atlases/XTRACT.xml) of white matter label names.
        """,
    )
    wm_args.add_argument(
        "--wm_prob_threshold",
        dest="wm_prob_threshold",
        default=25,
        type=float,
        help="""
        Percentage to threshold each tract of a 4D probabilistic
        atlas at. Default is 25. Atlases stored as 0 to 1 are
        treated as proportions.
        """,
    )
    wm_args.add_argument(
        "--wm_name",
        dest="wm_name",
        default="wm_atlas",
        help="""
        Name of the white matter atlas used to name the output
        (W_<wm_name>_<algo>_dim<dim>_definitions.csv). Default is wm_atlas.
        """,
    )


def nfact_stats_splash() -> str:
    """
    Function to return NFACT splash

    Parameters
    ----------
    None

    Returns
    -------
    str: splash
    """
    col = colours()
    return rf"""
{col["pink"]} 
 _   _ ______   ___   _____  _____   _____  _____   ___   _____  _____ 
| \ | ||  ___| / _ \ /  __ \|_   _| /  ___||_   _| / _ \ |_   _|/  ___|
|  \| || |_   / /_\ \| /  \/  | |   \ `--.   | |  / /_\ \  | |  \ `--. 
| . ` ||  _|  |  _  || |      | |    `--. \  | |  |  _  |  | |   `--. \
| |\  || |    | | | || \__/\  | |   /\__/ /  | |  | | | |  | |  /\__/ /
\_| \_/\_|    \_| |_/ \____/  \_/   \____/   \_/  \_| |_/  \_/  \____/ 
{col["reset"]} 
"""


def nfact_stats_modules() -> dict:
    """
    Function to define cmd arguments

    Parameters
    ----------
    None

    Returns
    -------
    dict: dictionary
        dictionary of cmd arguments
    """
    args = argparse.ArgumentParser(
        prog="nfact_stats",
        description=print(nfact_stats_splash()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = args.add_subparsers(dest="command")
    comp_loading_args(subparsers)
    stat_map_args(subparsers)
    interp_args(subparsers)
    return args


def nfact_stats_args() -> dict:
    """
    Function that is entry point into
    NFACT args.

    Parameters
    ----------
    None

    Returns
    --------
    dict: dictionary
        cmd dict of arguments
    """
    check_subcommand()
    parser = nfact_stats_modules()
    args = parser.parse_args()
    if len(sys.argv) <= 3:
        parser.parse_args([args.command, "--help"])
    return vars(args)
