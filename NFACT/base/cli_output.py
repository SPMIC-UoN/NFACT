"""
Machine-readable command line output.

Every NFACT command accepts two extra flags:

``--no-color`` / ``--no-colour``
    turn off ANSI colours (same as setting the ``NO_COLOR``
    environment variable, see https://no-color.org).

``--json``
    print a single JSON run summary to stdout when the command
    finishes. Everything the command would normally print goes to
    stderr instead, so stdout can be parsed directly. Setting
    ``NFACT_JSON=1`` does the same.

Errors keep their normal behaviour: the message is printed and the
command exits with code 1. In JSON mode the summary also carries the
error message and exit code.

This module must stay free of heavy imports, it is loaded by every
command entry point.
"""

import datetime
import functools
import importlib.metadata
import json
import os
import platform
import re
import sys
import time
import traceback
from collections import deque
from typing import Callable

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_MAX_LISTED_FILES = 1000
_OUTDIR_FLAGS = ("-o", "--outdir", "--output_dir")
_STATE = {"active": False, "error": None, "outdir": None, "recursive": None}


def strip_ansi(text: str) -> str:
    """
    Remove ANSI escape codes from a string.

    Parameters
    ----------
    text: str
        text that may contain escape codes

    Returns
    -------
    str: text without escape codes
    """
    return _ANSI.sub("", text)


def no_colour() -> bool:
    """
    Whether colour output has been turned off.

    Follows https://no-color.org: any non-empty
    NO_COLOR environment variable turns colours off.

    Parameters
    ----------
    None

    Returns
    -------
    bool: True if colours are off
    """
    return bool(os.environ.get("NO_COLOR"))


def json_mode() -> bool:
    """
    Whether a JSON run summary has been requested
    through the NFACT_JSON environment variable.

    Parameters
    ----------
    None

    Returns
    -------
    bool: True if NFACT_JSON is set to a true value
    """
    return os.environ.get("NFACT_JSON", "").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
    )


def record_error(message: str) -> None:
    """
    Remember the last error message so the JSON
    summary can report it.

    Parameters
    ----------
    message: str
        error message

    Returns
    -------
    None
    """
    _STATE["error"] = strip_ansi(message).strip()


def register_outdir(path: str, recursive: bool = None) -> None:
    """
    Tell the JSON summary where the command writes
    its output. The first directory registered wins,
    so a pipeline keeps its top-level directory.

    Parameters
    ----------
    path: str
        output directory
    recursive: bool
        list output files in sub-directories, overriding
        the command's cli_entry setting. Default is None
        (keep the cli_entry setting)

    Returns
    -------
    None
    """
    if _STATE["active"] and _STATE["outdir"] is None:
        _STATE["outdir"] = path
        if recursive is not None:
            _STATE["recursive"] = recursive


def pop_flag(argv: list, *flags: str) -> bool:
    """
    Remove every occurrence of the given
    flags from argv.

    Parameters
    ----------
    argv: list
        argument list, changed in place
    flags: str
        flags to remove

    Returns
    -------
    bool: True if any flag was present
    """
    found = False
    for flag in flags:
        while flag in argv:
            argv.remove(flag)
            found = True
    return found


def flag_value(argv: list, flags: tuple) -> str:
    """
    Return the value given to the first matching
    flag, in either "-o value" or "--outdir=value" form.

    Parameters
    ----------
    argv: list
        argument list
    flags: tuple
        flags to look for

    Returns
    -------
    str: value, or None if no flag matched
    """
    for idx, arg in enumerate(argv):
        if arg in flags and idx + 1 < len(argv):
            return argv[idx + 1]
        if "=" in arg and arg.split("=", 1)[0] in flags:
            return arg.split("=", 1)[1]
    return None


def files_written_since(directory: str, since: float, recursive: bool = True) -> list:
    """
    List files under a directory modified since a time.

    Parameters
    ----------
    directory: str
        directory to search
    since: float
        time in seconds since the epoch
    recursive: bool
        search sub-directories. Default is True

    Returns
    -------
    list: sorted absolute paths
    """
    if not directory or not os.path.isdir(directory):
        return []
    written = []
    for root, _, files in os.walk(directory):
        for name in files:
            path = os.path.join(root, name)
            try:
                if os.path.getmtime(path) >= since:
                    written.append(os.path.abspath(path))
            except OSError:
                continue
        if not recursive:
            break
    return sorted(written)


def nfact_version() -> str:
    """
    Installed NFACT version.

    Parameters
    ----------
    None

    Returns
    -------
    str: version, or "unknown"
    """
    try:
        return importlib.metadata.version("NFACT")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


class _RecordingStream:
    """
    Wrap a text stream and remember the last
    lines written to it, so an error printed by
    argparse or a library can be reported.
    """

    def __init__(self, stream: object, keep: int = 20) -> None:
        """
        Parameters
        ----------
        stream: object
            text stream to wrap
        keep: int
            number of lines to remember. Default is 20
        """
        self._stream = stream
        self._partial = ""
        self.lines = deque(maxlen=keep)

    def write(self, text: str) -> int:
        """
        Write to the wrapped stream and remember complete lines.

        Parameters
        ----------
        text: str
            text to write

        Returns
        -------
        int: number of characters written
        """
        self._partial += text
        *complete, self._partial = self._partial.split("\n")
        self.lines.extend(complete)
        return self._stream.write(text)

    def last_line(self) -> str:
        """
        Last non-empty line written, ignoring
        the "Exiting..." line.

        Parameters
        ----------
        None

        Returns
        -------
        str: line without ANSI codes, or None
        """
        for line in reversed([*self.lines, self._partial]):
            line = strip_ansi(line).strip()
            if line and line != "Exiting...":
                return line
        return None

    def __getattr__(self, name: str) -> object:
        """
        Pass every other attribute to the wrapped stream.

        Parameters
        ----------
        name: str
            attribute name

        Returns
        -------
        object: attribute of the wrapped stream
        """
        return getattr(self._stream, name)


def _exit_code(code: object) -> int:
    """
    Turn a SystemExit code into an integer exit code.

    Parameters
    ----------
    code: object
        SystemExit.code

    Returns
    -------
    int: exit code
    """
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    return 1


def _divert_stdout() -> tuple:
    """
    Send everything written to stdout, including output
    from subprocesses (FSL, workbench), to stderr.

    Parameters
    ----------
    None

    Returns
    -------
    tuple: (original sys.stdout, original sys.stderr,
           duplicated stdout file descriptor or None)
    """
    original = sys.stdout
    original.flush()
    saved_fd = None
    sys.stderr.flush()
    try:
        saved_fd = os.dup(1)
        os.dup2(2, 1)
    except OSError:
        saved_fd = None
    original_err = sys.stderr
    sys.stderr = _RecordingStream(original_err)
    sys.stdout = sys.stderr
    return original, original_err, saved_fd


def _restore_stdout(original: object, original_err: object, saved_fd: int) -> None:
    """
    Undo _divert_stdout.

    Parameters
    ----------
    original: object
        original sys.stdout
    original_err: object
        original sys.stderr
    saved_fd: int
        duplicated stdout file descriptor or None

    Returns
    -------
    None
    """
    sys.stderr.flush()
    sys.stderr = original_err
    sys.stdout = original
    if saved_fd is not None:
        os.dup2(saved_fd, 1)
        os.close(saved_fd)


def run_summary(
    command: str,
    argv: list,
    exit_code: int,
    error: str,
    outdir: str,
    started: float,
    recursive: bool = True,
) -> dict:
    """
    Build the JSON run summary.

    Parameters
    ----------
    command: str
        command name
    argv: list
        command line arguments
    exit_code: int
        exit code
    error: str
        error message or None
    outdir: str
        output directory or None
    started: float
        start time in seconds since the epoch
    recursive: bool
        list output files in sub-directories. Default is True

    Returns
    -------
    dict: run summary
    """
    written = files_written_since(outdir, started - 1, recursive)
    return {
        "command": command,
        "status": "success" if exit_code == 0 else "error",
        "exit_code": exit_code,
        "error": error,
        "arguments": argv,
        "outdir": os.path.abspath(outdir) if outdir else None,
        "n_output_files": len(written),
        "output_files": written[:_MAX_LISTED_FILES],
        "output_files_truncated": len(written) > _MAX_LISTED_FILES,
        "started": datetime.datetime.fromtimestamp(started).isoformat(
            timespec="seconds"
        ),
        "duration_seconds": round(time.time() - started, 2),
        "nfact_version": nfact_version(),
        "python_version": platform.python_version(),
    }


def _run_with_summary(
    func: Callable,
    command: str,
    outdir_flags: tuple,
    recursive: bool,
    args: tuple,
    kwargs: dict,
) -> None:
    """
    Run a command main function and print a JSON summary.

    Parameters
    ----------
    func: Callable
        command main function
    command: str
        command name
    outdir_flags: tuple
        flags that give the output directory
    recursive: bool
        list output files in sub-directories
    args: tuple
        positional arguments for func
    kwargs: dict
        keyword arguments for func

    Returns
    -------
    None. Raises SystemExit with the command's exit code.
    """
    argv = list(sys.argv[1:])
    started = time.time()
    exit_code = 0
    error = None
    _STATE.update(active=True, error=None, outdir=None, recursive=None)
    original, original_err, saved_fd = _divert_stdout()
    recorder = sys.stderr
    try:
        func(*args, **kwargs)
    except SystemExit as exc:
        exit_code = _exit_code(exc.code)
    except KeyboardInterrupt:
        exit_code = 130
        error = "Interrupted"
    except Exception as exc:
        traceback.print_exc()
        exit_code = 1
        error = f"{type(exc).__name__}: {exc}"
    finally:
        _STATE["active"] = False
        _restore_stdout(original, original_err, saved_fd)
    if exit_code and error is None:
        error = (
            _STATE["error"]
            or recorder.last_line()
            or f"{command} exited with code {exit_code}"
        )
    outdir = _STATE["outdir"] or flag_value(argv, outdir_flags)
    if _STATE.get("recursive") is not None:
        recursive = _STATE["recursive"]
    summary = run_summary(command, argv, exit_code, error, outdir, started, recursive)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()
    raise SystemExit(exit_code)


def cli_entry(
    command: str, outdir_flags: tuple = _OUTDIR_FLAGS, recursive: bool = True
) -> Callable:
    """
    Decorator for command main functions that adds
    the --json and --no-color flags.

    Nested calls (the pipeline calling nfact_decomp_main)
    run the function unchanged.

    Parameters
    ----------
    command: str
        command name reported in the JSON summary
    outdir_flags: tuple
        flags that give the output directory, used when
        the command does not call register_outdir
    recursive: bool
        list output files in sub-directories. Default is True

    Returns
    -------
    Callable: decorator
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if _STATE["active"]:
                return func(*args, **kwargs)
            if pop_flag(sys.argv, "--no-color", "--no-colour"):
                os.environ["NO_COLOR"] = "1"
            if not (pop_flag(sys.argv, "--json") or json_mode()):
                return func(*args, **kwargs)
            os.environ["NO_COLOR"] = "1"
            return _run_with_summary(
                func, command, outdir_flags, recursive, args, kwargs
            )

        return wrapper

    return decorator
