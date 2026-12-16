
How nfact_decomp does decomposition 
====================================

NFACT uses an iterative NMF process, where several NMFs (usually 20, ``--iterations``) are run from random starts to avoid local optima and ensure robustness. This process is called SSO (after ICASSO, `Himberg et al. 2004 <https://doi.org/10.1016/j.neuroimage.2004.03.027>`_).

1. The white matter maps from all runs are compared by Pearson correlation (negative correlations count as 0).
2. They are clustered by average linkage hierarchical clustering, cut where there are exactly ``--dim`` clusters. A component that only appears in one run gets a cluster of its own rather than forcing other clusters to merge.
3. Each cluster's centrotype (the map most similar to the rest of its cluster) initialises a final NMF with ``--dim`` components.
4. The final components are ordered by stability: component 0 is the most stable cluster.

The stability index of a cluster is its mean within-cluster similarity minus its mean similarity to all other components. A stable component is found in every run (a cluster of ``--iterations`` maps) with a high stability index.
NFACT provides information on these clusters so that users can explore the robustness of connectivity patterns.

Output
======

Decomposition patterns are saved as ``W_`` (white matter decomposition) ``G_`` (grey matter decompostion). 
White matter components are saved as nii.gz while grey matter decompositions are saved depending on seed type.
Multiple ``W_`` and ``G_`` can be saved in the decomp folder assuming that the number of dimensions differs between what is already saved. i.e running nfact_decomp with ``--dim 100`` will save a W_NMF_dim100.nii.gz. If nfact_decomp ``--dim 50`` is ran then a W_NMF_dim50.nii.gz will also be saved. However, if nfact_decomp ``--dim 100`` is run again it will overwrite the orginal file.

SSO ouput
""""""""""
The iterative process produces a number of output files so users can interrogate output.

Outputs:
    - similarity_matrix.tiff: A heatmap of components similairty
    - dissimilarity_matrix.tff: A heatmap of components dis-similairty 
    - cluster_stats.tiff: Plots of the stability index and number of maps in each component's cluster
    - cluster_stats.csv: One row per output component (``component`` 0 to dim-1, in output order): the cluster it came from, number of maps in the cluster, stability index, between-cluster score, cumulative R² of the final NMF up to that component and the R² it adds
    - cluster_network.tiff: Clusters projected to a 2D plane. 
      Pale red is centroid of component of cluster, blue is components, grey is edges between all cluster and black are edges in the top 95th centile. Red lines indicate which components belong wo which cluster.

Other save options
------------------
Components can also be saved directly as .npz files by giving the ``--disk``` argument. 
The grey component can be saved as a cifti as long as seeds are named in a set way (see `CIFTI support <nfact_pp_details.html#cifti-support>`_). 

If saving failed
------------------
By default if nfact_decomp can't save decomposition to imaging files then they will be saved to disk.
If nfact_decomp can't save files as ciftis (assuming the ``-cifti`` is given) then it will save files as corresponding gii/nii files depending on seed type.


Group average matrix
====================

nfact_decomp averages the subjects' connectivity matrices (each scaled by 1e8/waytotal) into one group matrix. Averaging keeps every connection seen in any subject, so the group matrix gets denser with every subject added, even though most of the connections seen in only one subject are a few streamlines. On 4 HCP subjects the density rose from 3% for one subject to 8% for the average.

The group matrix is kept sparse when at most 25% of it is non-zero, and is decomposed sparse by NMF on the CPU and the GPU. Above 25% a dense matrix uses less memory, so it is made dense as before. ICA always uses a dense matrix.

``--averaging`` chooses how the subjects are combined:

- ``weight`` (default): the mean multiplied by the fraction of subjects with a streamline at that element. A connection found in every subject keeps its mean;
  one found in a single subject is scaled by 1/N. The weight comes from the data, so there is no threshold to choose, and no element is set to zero:
  the group matrix has the same non-zeros as with ``mean``. Connections that are inconsistent across subjects, which are mostly a few streamlines,
  contribute less to the decomposition.
- ``mean``: the element-wise mean across subjects (the default before 16/12/2026).

The group matrix is saved in ``group_averages`` as ``average_matrix2.npz`` (sparse) or ``average_matrix2.npy`` (dense), with the averaging used in
``averaging.txt``, and reused by later runs with the same ``--averaging``. A run with a different ``--averaging`` re-averages and replaces it.
Group matrices saved before ``averaging.txt`` existed were averaged with ``mean``, so a ``weight`` run re-averages them.

Other decomposition options 
===========================
nfact_decomp saves unthresholded components. The ``-t``/``--threshold`` option has been removed: to save z-thresholded copies of the maps,
use ``nfact_config -t`` (see :doc:`nfact_config_details`).

White and Grey matter connectivity components can also be normalised with the zscore maps saved, which is useful for visualization. Normalised output coverts output into z-scores
Winner takes all maps can be created with the brain represented by which components are the "winner" in that region. 

GPU acceleration
================
NFACT decomp supports GPUs to speed up the process. This is done using the ``-G``, ``--gpu`` argument.
The GPU solver runs NMF in float32 by multiplicative updates (the same updates as torchnmf) without building the full
seeds x tract reconstruction, so it needs the connectivity matrix in float32 (4 bytes per element) plus the components on the GPU.
Without a decomp config, the GPU runs up to 1000 iterations and stops earlier once the loss changes by less than 1e-4
(about 300 iterations at 75 components on HCP data). A decomp config's ``max_iter`` and ``tol`` take priority.
Depedning on your CUDA environment you might need to install a version of pytorch that supports your CUDA version. See `pytorch website <https://pytorch.org/get-started/locally/>`_ for more information.

**NOTE**
The FDT matrix can be really big (GBs). If running with GPU, and getting errors about memory errors then try and specify a GPU that has larger memory limits by setting the env varible `CUDA_VISIBLE_DEVICES` to a specific GPU. 
If this doesn't work or there isn't a bigger GPU memory, try reducing the number of components (``--dim``, ``-d``) or consider re running the nfact_pp with lower resolution seeds/target and less seeds. 
If neither of these are possible, and you are running sso, try parallelization (``--n_cores``, ``-n``) to distribute the work over multiple CPUs/ reduce the number of iterations. 

Usage
=====

.. code-block:: text

    nfact_decomp [-h] [-hh] [-O] [-l LIST_OF_SUBJECTS][-o OUTDIR] [-G] [--seeds SEEDS] 
    [--roi ROI] [-m MATRIX] [-f CONFIG] [-a ALGO] [-d DIM] [--averaging {mean,weight}] [-i ITERATIONS] [-n N_CORES] 
    [-X NO_SSO] [-C] [-D] [-W] [-z WTA_ZTHR] [-N] [-c COMPONENTS]
    [-p PCA_TYPE] [-S]

General Options:
  -h, --help 
    Shows help message and exit
  -hh, --verbose_help 
    Verbose help message. Prints help message and example usages
  -O, --overwrite 
    Overwrites previous file structure

Set Up options:
  -l, --list_of_subjects 
    Filepath to a list of subjects
  -o, --outdir 
    Path to output directory

Decomposition inputs:
  -G, --gpu
    Use GPU for NMF decomposition
  -s, --seeds 
    Absolute path to a text file of seed(s) used in nfact_pp/probtrackx. If used nfact_pp this is the seeds_for_decomp.txt in the nfact_pp directory.
  -r, --roi 
    Absolute path to a text file containing the absolute path ROI(s) paths to restrict seeding to (e.g. medial wall masks). This is not needed if seeds are not surfaces. 
    If used nfact_pp then this is the roi_for_decomp.txt file in the nfact_pp directory.
  -m, --matrix 
    Absolute path to a previously averaged group folder. NFACT will use this matrix, average_matrix2 (.npz sparse or .npy dense), coords_for_fdt_matrix2, tract_space_coords and lookup_tractspace.nii.gz files in the decomposition.
  -f, --config_file 
    Absolute path to a configuration file. Congifuration file provides available hyperparameters for ICA and NMF. 
    Use nfact_config -D to create a config file. Please see sckit learn documentation for NMF and FASTICA for further details

Decomposition options:
  -a, --algo 
    Which decomposition algorithm. Options are: NMF (default), or ICA. This is case insensitive
  -d, --dim 
    Number of dimensions to retain after running NMF/ICA. NMF-sso clusters the runs into this many components
    (fewer only if the runs' components cannot be told apart, which is reported). Default is 200 as this provides the best coverage for whole brain seeds. May not work for all data
  --averaging
    How to average subjects' matrices into the group matrix: weight (default; the mean multiplied by the
    fraction of subjects with a streamline at each element) or mean. See Group average matrix.
  -i, --iterations 
    Number of iterations of NMF for the NMF-sso. Default is 20
  -n, --n_cores 
    To parallelize NMF-sso and with how many cores. Default is not to.
  -w  --wm_matrix 
    Previous wm matrix to initiate NMF with. Default is false (see sckit learn NMF for further details on initialisation). If this option is given then --gm_matrix needed.
  -g, --gm_matrix 
    Previous gm matrix to initiate NMF with. Default is false (see sckit learn NMF for further details on initialisation). If this option is given then --wm_matrix needed.
  -X, --exclude_sso 
    Don't do NMF-sso. Just do a single NMF. Default is False

Output options:
  -C, --cifti 
    Option to save GM as a cifti dscalar. Seeds must be left and right surfaces with an optional nifti for subcortical structures.
  -D, --disk 
    Save the decomposition matrices directly to disk rather than as nii/gii files
  -W, --wta 
    Option to create and save winner-takes-all maps.
  -z, --wta_zthr 
    Winner-takes-all threshold. Default is 0
  -N, --normalise 
    Convert component values into Z scores and saves map. This is useful for visualization
  -CS, --cluster_save 
    When doing sso save each cluster as nifti/gifti/cifti as 4D files with each 4D point as a single NMF run
  -I, --initialisation_matrices 
    Option to save initialisation matrices


ICA options:
  -c, --components 
    Number of component to be retained following the PCA. Default is 1000
  -p, --pca_type 
    Which type of PCA to do before ICA. Options are 'pca' which is sckit learns default PCA or 'migp' 
    (MELODIC's Incremental Group-PCA dimensionality). Default is 'pca' as for most cases 'migp' is slow and not needed. Option is case insensitive.
  -S, --sign_flip 
    nfact_decomp by default sign flips the ICA distribution to reduce the number of negative values. Use this option to stop the sign_flip.

Example Usage
--------------

Basic NMF with volume seeds usage:
  .. code-block:: text

    nfact_decomp --list_of_subjects /absolute path/sub_list \
                 --seeds /absolute path/seeds.txt \


Basic NMF usage with surface seeds:
  .. code-block:: text
    
    nfact_decomp --list_of_subjects /absolute path/sub_list \
                 --seeds /absolute path/seeds.txt \
                 --roi /absolute path/rois

NMF usage with surface seeds with different dims and reduced NMF-sso iterations:
  .. code-block:: text

    nfact_decomp --list_of_subjects /absolute path/sub_list \
                 --seeds /absolute path/seeds.txt \
                 --roi /absolute path/rois
                 --dim 50
                 --iterations 10

ICA with config file usage:
  .. code-block:: text

    nfact_decomp --list_of_subjects /absolute path/sub_list \
                 --seeds /absolute path/seeds.txt \
                 --outdir /absolute path/study_directory \
                 --algo ICA \
                 --nfact_config /absolute path/nfact_config.decomp

Advanced ICA Usage:
  .. code-block:: text

    nfact_decomp --list_of_subjects /absolute path/sub_list \
                 --seeds /absolute path/seeds.txt \
                 --outdir /absolute path/study_directory \
                 --algo ICA \
                 --components 1000 \
                 --pca_type mipg
                 --dim 100 \
                 --normalise \
                 --wta \
                 --wta_zthr 0.5