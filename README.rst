NFACT documentation
======================================

.. image:: docs/_static/thalamus_radiations.png
   :alt: description
   :class: spaced-figure

**NFACT** (Non-negative matrix Factorisation of Tractography data) is a set of modules (as well as an end to end pipeline) that decomposes 
tractography data using NMF/ICA.

It consists of three "main" decomposition modules:
  - nfact_pp (Pre-process data for decomposition)
  - nfact_decomp (Decomposes a single or average group matrix using NMF or ICA)
  - nfact_dr (Dual regression on group matrix)

And four auxiliary modules:
  - nfact_config (Creates config files for the pipeline and for changing any hyperparameters)
  - nfact_Qc (Creates hitmaps to check for bias in decomposition)
  - nfact_stats (Creates spatial maps and component loadings for further statistical testing)
  - nfact_inspects (Prints a simple overview of nfact directory without having to look through log files. Agent friendly)

and a pipeline wrapper
    - nfact (Runs nfact_pp, nfact_decomp, nfact_Qc and nfact_dr. nfact_pp, nfact_Qc and nfact_dr can all individually be skipped)

For further info please see the `readthedocs <https://nfact.readthedocs.io/en/latest/>`_

NFACT is agenitc friendly and has an Agents.md file that describes NFACT easily to AI agents. 

.. image:: docs/_static/pipeline.png
   :alt: description
   :class: spaced-figure

