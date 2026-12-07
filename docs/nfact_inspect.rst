NFACT Inspect and scripting
===========================

``nfact_inspect`` describes NFACT outputs without loading any image data.
It reports which stages have run, the algorithms and dimensions available,
file formats, vertex and voxel counts, subjects and the arguments used.
Every NFACT command can also print a machine-readable run summary and turn
off coloured output, which makes NFACT easy to script or drive from an AI agent.
See `AGENTS.md <https://github.com/SPMIC-UoN/NFACT/blob/main/AGENTS.md>`_ for
step-by-step guidance for AI agents.

nfact_inspect
-------------

Give an NFACT output folder (containing ``nfact_pp``, ``nfact_decomp``,
``nfact_dr``, ``nfact_stats``), a single stage folder, any folder inside a stage
or a single image or CSV file.

.. code-block:: text

    usage: nfact_inspect [-h] [--json] [--no-color] path

    positional arguments:
      path         NFACT output folder, stage folder or file

    options:
      -h, --help   show this help message and exit
      --json       Print the report as JSON
      --no-color, --no-colour
                   Turn off coloured output (or set NO_COLOR=1)

What is reported:

- **nfact_pp**: subjects with a complete ``omatrix2`` and, for incomplete subjects, the missing files; the seeds used.
- **nfact_decomp**: per algorithm, the dimensions and every ``G_``/``W_`` file in ``decomp``, ``normalised`` and ``WTA``; group averages; the arguments from the latest log; ``nfactQc`` output.
- **nfact_dr**: per algorithm, the subjects, dimensions, subjects missing grey or white matter output and an example header for each.
- **nfact_stats**: component loadings, ``interp`` definitions (columns and rows) and stats maps.

For every image the header is read:

- CIFTI: number of maps, vertices per hemisphere and subcortical voxels;
- NIfTI: shape, voxel size and affine, with the standard MNI152 grid named when it is recognised;
- GIFTI: number of maps and vertices.

CIFTI-1 files, which nibabel cannot read, are flagged along with the ``wb_command`` conversion command.

Example:

.. code-block:: text

    nfact_inspect /data/study

    nfact_decomp  /data/study/nfact_decomp
      NMF dims: 100
        decomp/
          G_NMF_dim100.dscalar.nii  cifti | 100 maps | CORTEX_LEFT 10242/10242 vertices | CORTEX_RIGHT 10242/10242 vertices | 3133 voxels in 16 structures, grid [60, 72, 60]
          W_NMF_dim100.nii.gz  nifti | shape [60, 72, 60, 100], voxel [3.0, 3.0, 3.0] mm
      ...

Machine-readable output from every command
------------------------------------------

Every NFACT command (``nfact``, ``nfact_pp``, ``nfact_decomp``, ``nfact_dr``,
``nfact_Qc``, ``nfact_stats``, ``nfact_config``) accepts two extra flags.

``--json`` (or ``NFACT_JSON=1``)
    stdout becomes a single JSON object when the command finishes. Everything
    normally printed, including FSL and Workbench output, goes to stderr.
    Errors still stop the command with exit code 1. The message is printed and
    is also given in the ``error`` field.

    .. code-block:: text

        {
          "command": "nfact_stats",
          "status": "success",
          "exit_code": 0,
          "error": null,
          "arguments": ["interp", "-n", "/data/study/nfact_decomp", "..."],
          "outdir": "/data/study/nfact_stats",
          "n_output_files": 1,
          "output_files": ["/data/study/nfact_stats/W_jhu_NMF_dim100_definitions.csv"],
          "output_files_truncated": false,
          "started": "2026-12-07T15:35:59",
          "duration_seconds": 10.86,
          "nfact_version": "0.2",
          "python_version": "3.14.9"
        }

``--no-color`` / ``--no-colour`` (or ``NO_COLOR=1``)
    Turns off ANSI colours in the terminal output and in log files.
    It follows the `NO_COLOR <https://no-color.org>`_ convention.
    ``--json`` turns colours off automatically.
