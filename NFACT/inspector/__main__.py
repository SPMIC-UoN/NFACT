import argparse
import json
import os
import sys

from NFACT.base.utils import colours, error_and_exit
from NFACT.base.cli_output import pop_flag, nfact_version
from NFACT.inspector.inspect_functions import inspect_path, MAX_LISTED


def nfact_inspect_args() -> dict:
    """
    Command line arguments for nfact_inspect.

    Parameters
    ----------
    None

    Returns
    -------
    dict: command line arguments
    """
    parser = argparse.ArgumentParser(
        prog="nfact_inspect",
        description="""
        Describe NFACT outputs without loading image data:
        stages run, algorithms, dimensions, file formats,
        vertex and voxel counts, subjects and the arguments
        used. Give an NFACT output folder (containing
        nfact_pp, nfact_decomp, nfact_dr, nfact_stats),
        a single stage folder or a single file.
        """,
        epilog="Example: nfact_inspect /data/nfact_output --json",
    )
    parser.add_argument("path", help="NFACT output folder, stage folder or file")
    parser.add_argument(
        "--json",
        dest="json",
        action="store_true",
        help="Print the report as JSON",
    )
    parser.add_argument(
        "--no-color",
        "--no-colour",
        dest="no_colour",
        action="store_true",
        help="Turn off coloured output (or set NO_COLOR=1)",
    )
    return vars(parser.parse_args())


def _short_list(items: list) -> str:
    """
    Join a list for display, truncating long lists.

    Parameters
    ----------
    items: list
        items to show

    Returns
    -------
    str: joined items
    """
    items = [str(item) for item in items]
    if len(items) > MAX_LISTED:
        return ", ".join(items[:MAX_LISTED]) + f", ... ({len(items)} in total)"
    return ", ".join(items)


def _condensed(values: list) -> str:
    """
    Short form of a list of values (often paths)
    for the human-readable report.

    Parameters
    ----------
    values: list
        values to show

    Returns
    -------
    str: condensed list
    """
    names = [_short_path(str(value)) for value in values]
    if len(names) <= 3:
        return ", ".join(names)
    return f"{len(names)} items: {', '.join(names[:3])}, ..."


def _short_path(value: str) -> str:
    """
    Last part of a path, keeping the parent folder
    for generic names such as omatrix2.

    Parameters
    ----------
    value: str
        path or other value

    Returns
    -------
    str: shortened value
    """
    parts = [part for part in value.split(os.sep) if part]
    if len(parts) < 2:
        return value
    if parts[-1] in ("omatrix2", "group_averages", "files"):
        return os.path.join(parts[-2], parts[-1])
    return parts[-1]


def _plural(count: int, word: str) -> str:
    """
    "1 map" / "2 maps".

    Parameters
    ----------
    count: int
        number
    word: str
        singular word

    Returns
    -------
    str: count and word
    """
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def file_line(record: dict) -> str:
    """
    One line describing a file record.

    Parameters
    ----------
    record: dict
        file description from describe_file

    Returns
    -------
    str: description
    """
    if "error" in record:
        return f"{record['file']}  unreadable: {record['error']}"
    fmt = record.get("format")
    details = [fmt]
    if fmt == "cifti" and record.get("cifti_version") == 1:
        details.append(record["warning"])
    elif fmt == "cifti":
        details.append(_plural(record["n_maps"], "map"))
        surfaces = [
            f"{name} {info['vertices']}/{info['surface_vertices']} vertices"
            for name, info in record["structures"].items()
            if info["type"] == "surface"
        ]
        details.extend(surfaces)
        if record["n_voxels"]:
            volumes = sum(
                1 for info in record["structures"].values() if info["type"] == "volume"
            )
            details.append(
                f"{record['n_voxels']} voxels in {volumes} structures, "
                f"grid {record['volume_shape']}"
            )
    elif fmt == "nifti":
        details.append(
            f"shape {record['shape']}, voxel {record['voxel_size_mm']} mm"
            + (f" ({record['grid']})" if "grid" in record else "")
        )
    elif fmt == "gifti":
        if record["surface_mesh"]:
            details.append(f"surface mesh, {record['n_vertices']} vertices")
        else:
            details.append(
                f"{_plural(record['n_maps'], 'map')} x {record['n_vertices']} vertices"
            )
    elif fmt == "csv":
        details.append(
            f"{record['n_rows']} rows, columns: {_short_list(record['columns'])}"
        )
    else:
        details.append(f"{record.get('bytes', 0)} bytes")
    return f"{record['file']}  " + " | ".join(details)


def _logs_lines(logs: dict, indent: str, col: dict) -> list:
    """
    Lines describing a logs summary.

    Parameters
    ----------
    logs: dict
        logs summary from inspect_logs
    indent: str
        line prefix
    col: dict
        colours

    Returns
    -------
    list: lines
    """
    if not logs:
        return []
    lines = [
        f"{indent}{col['plum']}Logs:{col['reset']} {logs['n_logs']}, latest {logs['latest']}"
    ]
    for key, value in (logs.get("arguments") or {}).items():
        if value in (None, False, "", []):
            continue
        shown = _condensed(value) if isinstance(value, list) else value
        lines.append(f"{indent}  {key}: {shown}")
    return lines


def stage_lines(name: str, stage: dict, col: dict) -> list:
    """
    Human-readable lines for one NFACT stage.

    Parameters
    ----------
    name: str
        stage name
    stage: dict
        stage report
    col: dict
        colours

    Returns
    -------
    list: lines
    """
    head = f"{col['pink']}{name}{col['reset']}  {stage['path']}"
    lines = [head]
    if name == "nfact_decomp":
        for algo, info in stage["algorithms"].items():
            if not info["dims"]:
                lines.append(f"  {col['plum']}{algo}{col['reset']} no component files")
                continue
            lines.append(
                f"  {col['plum']}{algo}{col['reset']} dims: {_short_list(info['dims'])}"
            )
            for variant, files in info["outputs"].items():
                lines.append(f"    {variant}/")
                lines.extend(f"      {file_line(record)}" for record in files)
        if stage["group_averages"]:
            lines.append(
                f"  {col['plum']}Group averages:{col['reset']} "
                + _short_list(stage["group_averages"])
            )
        lines.extend(_logs_lines(stage["logs"], "  ", col))
        if "nfactQc" in stage:
            lines.extend(
                "  " + line for line in stage_lines("nfactQc", stage["nfactQc"], col)
            )
    elif name == "nfact_dr":
        for algo, info in stage["algorithms"].items():
            if not info["n_subjects"]:
                lines.append(f"  {col['plum']}{algo}{col['reset']} no subject files")
                continue
            lines.append(
                f"  {col['plum']}{algo}{col['reset']} "
                f"{_plural(info['n_subjects'], 'subject')}, "
                f"dims: {_short_list(info['dims'])}, "
                f"normalised: {'yes' if info['normalised'] else 'no'}"
            )
            lines.append(f"    subjects: {_short_list(info['subjects'])}")
            for matter in ("grey", "white"):
                if info[f"missing_{matter}"]:
                    lines.append(
                        f"    {col['red']}missing {matter}:{col['reset']} "
                        + _short_list(info[f"missing_{matter}"])
                    )
                if matter in info["example"]:
                    lines.append(
                        f"    example {matter}: {file_line(info['example'][matter])}"
                    )
            if info["other_folders"]:
                lines.append(f"    other folders: {_short_list(info['other_folders'])}")
        lines.extend(_logs_lines(stage["logs"], "  ", col))
    elif name == "nfact_stats":
        for group in (
            "component_loadings",
            "definitions",
            "mixture_model",
            "statsmaps",
        ):
            if stage.get(group):
                lines.append(f"  {col['plum']}{group}:{col['reset']}")
                lines.extend(f"    {file_line(record)}" for record in stage[group])
        if stage["other"]:
            lines.append(f"  other files: {_short_list(stage['other'])}")
        if stage["subfolders"]:
            lines.append(f"  subfolders: {_short_list(stage['subfolders'])}")
    elif name == "nfactQc":
        lines.extend(f"  {file_line(record)}" for record in stage["files"])
    elif name == "nfact_pp":
        lines.append(
            f"  {col['plum']}Subjects:{col['reset']} {stage['n_complete']}/"
            f"{stage['n_subjects']} with a complete omatrix2"
        )
        for subject, missing in stage["incomplete"].items():
            lines.append(
                f"    {col['red']}{subject}{col['reset']} missing: {_short_list(missing)}"
            )
        if stage["seeds"]:
            lines.append(
                f"  {col['plum']}Seeds:{col['reset']} {_short_list(stage['seeds'])}"
            )
    return lines


def format_report(report: dict) -> str:
    """
    Human-readable inspection report.

    Parameters
    ----------
    report: dict
        report from inspect_path

    Returns
    -------
    str: report text
    """
    col = colours()
    if report["type"] == "file":
        return file_line(report)
    lines = []
    for name, stage in report["stages"].items():
        lines.extend(stage_lines(name, stage, col))
        lines.append("")
    for record in report.get("config_files", []):
        extra = (
            f" ({_plural(record['n_subjects'], 'subject')})"
            if "n_subjects" in record
            else ""
        )
        lines.append(f"{col['plum']}Config:{col['reset']} {record['file']}{extra}")
    return "\n".join(lines).rstrip()


def nfact_inspect_main(args: dict = None) -> None:
    """
    Main nfact_inspect function.

    Parameters
    ----------
    args: dict
        command line arguments. Default is
        None, which reads sys.argv

    Returns
    -------
    None
    """
    if args is None:
        if pop_flag(sys.argv, "--no-color", "--no-colour"):
            os.environ["NO_COLOR"] = "1"
        args = nfact_inspect_args()
    if args["json"]:
        os.environ["NO_COLOR"] = "1"
    if not os.path.exists(args["path"]):
        message = f"{args['path']} does not exist"
        if args["json"]:
            print(json.dumps({"status": "error", "error": message}, indent=2))
            sys.exit(1)
        error_and_exit(False, message, False)
    report = inspect_path(args["path"])
    if report["type"] != "file" and not report["stages"]:
        message = (
            f"No NFACT outputs found in {args['path']}. Expected one of "
            "nfact_pp, nfact_decomp, nfact_dr, nfact_stats or nfactQc."
        )
        if args["json"]:
            print(json.dumps({"status": "error", "error": message}, indent=2))
            sys.exit(1)
        error_and_exit(False, message, False)
    if args["json"]:
        report = {"status": "success", "nfact_version": nfact_version(), **report}
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))


if __name__ == "__main__":
    nfact_inspect_main()
