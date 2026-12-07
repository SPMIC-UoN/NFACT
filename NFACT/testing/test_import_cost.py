"""
Guard against slow command-line start-up.

Importing scikit-learn, SciPy, nibabel, file_tree and friends at module level
added ~6 s to every ``nfact*`` command, even ``--help``. These libraries are
imported inside the functions that need them instead. This test checks, in a
fresh interpreter, that importing each command's entry point does not load
any of them.
"""

import subprocess
import sys

import pytest

HEAVY_MODULES = (
    "sklearn",
    "scipy",
    "nibabel",
    "file_tree",
    "xarray",
    "pandas",
    "matplotlib",
    "seaborn",
    "joblib",
    "tqdm",
    "torch",
)

ENTRY_POINT_MODULES = (
    "NFACT.pipeline.__main__",
    "NFACT.preprocess.__main__",
    "NFACT.decomp.__main__",
    "NFACT.dual_reg.__main__",
    "NFACT.qc.__main__",
    "NFACT.stats.__main__",
    "NFACT.config.__main__",
    "NFACT.gui.__main__",
    "NFACT.inspector.__main__",
)


@pytest.mark.parametrize("module_name", ENTRY_POINT_MODULES)
def test_entry_point_does_not_import_heavy_libraries(module_name: str) -> None:
    """
    Importing a command's entry point must not load heavy
    third-party libraries.

    Parameters
    ----------
    module_name: str
        dotted module path of the entry point

    Returns
    -------
    None
    """
    probe = (
        "import importlib, sys\n"
        f"importlib.import_module({module_name!r})\n"
        f"heavy = {HEAVY_MODULES!r}\n"
        "loaded = sorted({m.split('.')[0] for m in sys.modules} & set(heavy))\n"
        "print(','.join(loaded))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    loaded = [name for name in result.stdout.strip().split(",") if name]
    assert not loaded, (
        f"Importing {module_name} loaded {loaded}. Import these inside the "
        "functions that use them so command start-up stays fast."
    )
