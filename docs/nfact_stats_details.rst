Overview
========
This module creates component loadings, statsmaps of merged components, or atlas based definitions of components (interp). 
Most of the output is needed after doing dual regression, however it can created statsmaps of group level components.

Component loadings
==================

This calculates loadings between individual subjects dual regression output and the group level components. 
Each loading is a pearson R of how similar an individual component is to the group level component.

Output
-------
Output is a csv file or a npy file of subject by component. 

Usage
-------
.. code-block:: text
    
    nfact_stats loadings [-h] [-O] [-l LIST_OF_SUBJECTS] 
    [-o OUTDIR] [-d DIM] [-n NFACT_FOLDER] [-a ALGO] [-C]


General options:
  -h, --help 
    Shows help message
  -O, --overwrite 
    Overwrites previous file structure

Set Up Arguments:
  -l, --list_of_subjects 
    Filepath to a list of subjects
  -o, --outdir 
    Path to output directory

Decomp args:
  -d, --dim 
    Number of dimensions/components that was used to generate nfact_decomp image
  -n, --nfact_folder 
    Absolute path to nfact_decomp output folder.
  -a, --algo 
    Which decomposition algorithm. Options are: NMF (default), or ICA. This is case insensitive

Stats args:
  -t, --threshold 
    Threshold components so that component loadings reflect connectivity patterns not noise.
  -C, --no_csv 
    Save Component Loadings as a npy file rather than as a csv file


Statsmap 
========

This creates statistical maps to be used in PALM or Randomise. 
The selected components are thresholded and then summed into a single map.
This can be done on a group level or on a subject level. If it is done on a group level then images are 3D of just combined components. 
If it is done on a subject level then output is a 4D image with subject as the 4th dim (ready for palm/randomise)

White matter is always a nifti. Grey matter can be a cifti (dscalar), gifti surfaces, nifti volumes, or a mix of gifti and nifti seeds. 
Grey matter maps are saved in the same format as the input:

- cifti: ``G_<map_name>.dscalar.nii``
- gifti/nifti: one file per seed, i.e ``G_<map_name>_left_seed.func.gii``, ``G_<map_name>_right_seed.func.gii``, ``G_<map_name>_<seed>.nii.gz``

At the subject level variance maps (``variance_W_<map_name>`` and ``variance_G_<map_name>``) of each subject against the group map are also created unless ``--skip`` is given.

Thresholding is done per component: values below mean + threshold * std (calculated over non-zero voxels/vertices) are set to zero. A threshold of 0 turns thresholding off.

Components are zero indexed (the first component is 0).

Usage
-------

.. code-block:: text

    nfact_stats statsmap [-h] [-l LIST_OF_SUBJECTS] [-o OUTDIR] [-O] [-d DIM] 
    [-n NFACT_FOLDER] [-a ALGO] [-c COMPONENTS [COMPONENTS ...]] [-m MAP_NAME] 
    [-t THRESHOLD] [-G] [-S]

General options:
  -h, --help 
    Shows help message and exit
  -O, --overwrite 
    Overwrites previous file structure

Set Up options:
  -l, --list_of_subjects 
    Filepath to a list of subjects
  -o, --outdir 
    Path to output directory

Decomp options:
  -d, --dim 
    Number of dimensions/components that was used to generate nfact_decomp image
  -n, --nfact_folder 
    Absolute path to nfact_decomp output folder.
  -a, --algo 
    Which decomposition algorithm. Options are: NMF (default), or ICA. This is case insensitive

Statsmap options:
  -c, --components 
    Components to merge, Can accept any number
  -m, --map_name 
    Name to call the maps (i.e if merging components asscoiated with a network call it networkx)
  -G, --group-only 
    Only do group level stats map. Doesn't need a subject list
  -t, --threshold 
    Z score to threshold each component at before merging. Default is 2. 0 turns thresholding off
  -S, --skip 
    Skip creating variance maps and only create a statsmap

Interp
======

This names each group level component by the networks/regions/tracts of an atlas and gives its composition.
Grey matter components are defined with a grey matter atlas (``--atlas``) and white matter components with a white matter atlas (``--wm_atlas``).
Either or both can be given.

Components are not thresholded. Interp follows FSL MELODIC (`Beckmann & Smith 2004 <https://doi.org/10.1109/TMI.2003.822821>`_):

1. **Noise normalisation.** The group average matrix X (``group_averages/average_matrix2.npy``) is reconstructed from the components, X ≈ G W.
   The standard deviation of the residual, corrected for the degrees of freedom of the decomposition, is calculated for every seed element (row) and every tract space voxel (column).
   Grey matter components are divided by the row noise and white matter components by the column noise, as MELODIC divides IC maps by the voxel-wise residual noise.
   NMF can move scale between G and W, so each component is also divided by its regression scale, giving a z statistic:
   the standard error of G[i, k] from regressing row i of X on W is σᵢ √[(W Wᵀ)⁻¹]ₖₖ, and of W[k, j] from regressing column j on G is σⱼ √[(Gᵀ G)⁻¹]ₖₖ.
   If the matrix is not there (i.e it was deleted to save space), the components are modelled without noise normalisation and interp says so.
   The seeds and medial wall ROIs are read from the nfact_decomp log; ``-s/--seeds`` and ``-r/--roi`` override them.
   If the ROIs no longer exist the seed vertices are taken from the components (non-zero in any component), as long as that gives the right number of seed vertices.
2. **Mixture model.** A Gaussian (background) plus Gamma (positive tail) mixture model is fitted to each component, with a second Gamma for the negative tail for ICA.
   It is fitted with MELODIC's EM algorithm, initialisation and constraints, falling back to a Gaussian mixture as MELODIC does.
   The posterior probability of each vertex/voxel belonging to the component (not the background Gaussian) is saved as a probability map.
   Maps thresholded at ``--mm_thresh`` (default 0.5, MELODIC ``--mmthresh``) are saved for display.
   Components where the model finds no tail are thresholded with a two sided p < 0.05 Gaussian null instead, as in MELODIC.
   The model expects sparse components: a component that is half signal has no tail beyond the background.
   Run nfact_decomp without thresholding (``-t 0``, the default) so the mixture model sees the whole component.
3. **Labelling.** Each component is named by the network with the highest score (``--label_by``):

   - ``cosine`` (default): the cosine similarity between the network mask and the zstat map weighted by the posterior probability of each element being signal (P × zstat).
     This keeps the mixture model and needs no threshold. It uses the strength of the loadings, so a strong network wins over a weaker one mixed into the same component, and it is not biased towards large or small networks.
   - ``correlation``: the spatial (Pearson) correlation of the zstat map with the network mask, as FSL ``fslcc``. It does not use the mixture model.

   Both scores are always written to the composition csv, and the definitions name the best network by the other score (``cross_check_network``): when the two disagree, check that component.
   ``probability_best`` is the posterior probability that each network has the highest score, from a Bayesian bootstrap (`Rubin 1981 <https://doi.org/10.1214/aos/1176345338>`_) of the vertices/voxels whose Dirichlet weights have a concentration of the resels per element (see below), so the effective sample size is the number of resels.

   In simulations with known networks (XTRACT tracts and Yeo-7 networks on the real component space of an NMF dim75 decomposition), cosine named the true network for 83% of white matter and 89% of grey matter components, against 78% and 89% for correlation and 71% and 79% for containment.

4. **Composition.** The probabilities give, for every component and network:

   - ``containment``: the share of the component in the network (the expected number of component vertices/voxels in the network over the expected size of the component);
   - ``coverage``: the share of the network the component covers;
   - ``enrichment``: containment over the share of the seed the network takes up (1 is chance);
   - ``containment_lower`` / ``containment_upper``: the 95% highest density interval of containment.

   Neighbouring vertices/voxels are not independent, so for the intervals and ``probability_best`` the counts are scaled by the number of resolution elements (resels) per element.
   Resels are estimated from the smoothness of each component's probability map (the FWHM of a Gaussian random field with the same neighbour correlation, as FSL ``smoothest`` does).
   Containment then has a Beta posterior with a uniform prior.
   Surfaces need ``--component_surfaces`` for their smoothness. Without them the intervals and ``probability_best`` are left empty.

The atlas can be a dlabel/dscalar cifti, left and right label.gii files and/or a nifti volume of integer labels (0 is unlabelled).
Label names are taken from the atlas (dlabel/label.gii label tables) or from ``--labels``: a csv (first column label value, second column name) or an FSL atlas xml.

The atlas is resampled into component space:

- surfaces: if the atlas and components have a different number of vertices, each component vertex takes the label of the nearest atlas vertex.
  This needs ``--atlas_surfaces`` and ``--component_surfaces`` (left then right) in the same space, i.e the 32k and 10k inflated surfaces of the same template.
- volumes: the atlas is resampled onto the component voxel grid with nearest neighbour interpolation.

Only vertices/voxels in the seed are used, so image background and medial wall do not count towards the atlas networks.

Components and atlases can be surface only, volume only or both, and can have one or both hemispheres.
The mixture model always uses the whole seed. The composition only uses the parts both have, i.e a surface atlas with surface and volume components defines the components on the surfaces only (with a warning).
If the atlas covers none of the components interp exits with an error.
The hemisphere of gifti files is taken from their AnatomicalStructurePrimary metadata, or from the file name (left/right, L/R or FreeSurfer lh/rh).

White matter
------------

The white matter atlas must be a nifti in the same space as the white matter components (i.e MNI152). It is resampled onto the component voxel grid. It can be:

- a 3D image of integer labels (i.e ``$FSLDIR/data/atlases/JHU/JHU-ICBM-labels-2mm.nii.gz``), resampled with nearest neighbour.
- a 4D probabilistic atlas with one volume per tract (i.e XTRACT or ``JHU-ICBM-tracts-prob-1mm.nii.gz``). Each tract is resampled with linear interpolation and binarised at ``--wm_prob_threshold`` percent (default 25). Atlases stored as 0 to 1 are treated as proportions. Tracts can overlap.

Names come from ``--wm_labels``: a csv (label value, or volume number from 0 for a 4D atlas, then name) or an FSL atlas xml (i.e ``$FSLDIR/data/atlases/XTRACT.xml``). 
Without names the networks are named by label value (or ``volume_<n>``).
Only voxels in the tract space are used. Label atlases that only label part of the white matter (i.e JHU-ICBM-labels) leave most of each component unlabelled, so containment is low while coverage can be high.
Containment favours large tracts in this case, which is why components are named by cosine (or correlation) and not by containment.

Output
------

In the nfact_stats folder, for grey matter (``G_<name>``) and white matter (``W_<wm_name>``):

- ``<G|W>_<name>_<algo>_dim<dim>_definitions.csv``: one row per component with the best network, ``label_by``, its ``score`` and ``probability_best``, the runner up and its score, ``cross_check_network`` (best by the other score), containment, coverage and enrichment of the best network, ``size`` (expected number of vertices/voxels), ``active_elements`` (probability >= ``--mm_thresh``), ``effective_size`` (resels), the mixture model used, then the score of every network.
- ``<G|W>_<name>_<algo>_dim<dim>_composition.csv``: one row per component and network with the cosine and correlation scores, ``probability_best``, containment and its interval, coverage and enrichment.

In ``nfact_stats/mixture_model``, in the format of the components (i.e ``G_probmap_NMF_dim75.dscalar.nii``):

- ``<G|W>_zstat_...``: noise normalised components (z statistics);
- ``<G|W>_probmap_...``: posterior probability of belonging to the component;
- ``<G|W>_thresh_zstat_...``: zstat maps where the probability is at least ``--mm_thresh``.

Usage
-------

.. code-block:: text

    nfact_stats interp [-h] [-O] [-o OUTDIR] [-d DIM] [-n NFACT_FOLDER] [-a ALGO] 
    [-A ATLAS [ATLAS ...]] [-L LABELS] [--atlas_surfaces LEFT RIGHT] 
    [--component_surfaces LEFT RIGHT] [-m NAME] [--mm_thresh MM_THRESH] [--label_by {cosine,correlation}] [-s SEEDS] [-r ROI]
    [-W WM_ATLAS] [--wm_labels WM_LABELS] [--wm_prob_threshold WM_PROB_THRESHOLD] [--wm_name WM_NAME]

General options:
  -h, --help 
    Shows help message and exit
  -O, --overwrite 
    Overwrites previous file structure
  -o, --outdir 
    Path to output directory

Decomp options:
  -d, --dim 
    Number of dimensions/components that was used to generate nfact_decomp image
  -n, --nfact_folder 
    Absolute path to nfact_decomp output folder.
  -a, --algo 
    Which decomposition algorithm. Options are: NMF (default), or ICA. This is case insensitive

Mixture model options:
  --mm_thresh
    Posterior probability for the thresholded mixture model maps (as MELODIC --mmthresh). Default is 0.5. The labelling uses the probabilities, not this threshold
  --label_by
    How to name each component: cosine (default, P x zstat against each network) or correlation (zstat against each network, as fslcc). Both scores are always in the composition csv
  -s, --seeds
    Text file of the seeds used in nfact_decomp (i.e nfact_pp/seeds_for_decomp.txt). Only needed if the seeds in the nfact_decomp log are not right
  -r, --roi
    Text file of the medial wall ROIs used in nfact_decomp (i.e nfact_pp/roi_for_decomp.txt). Only needed if the ROIs in the log do not exist and NFACT can not tell the seed vertices from the components

Grey matter atlas options:
  -A, --atlas 
    Atlas file(s). A dlabel/dscalar cifti, L and R label.gii files and/or a nifti volume
  -L, --labels 
    csv of label names (label value, name) or an FSL atlas xml. Overrides names stored in the atlas. Required to name a nifti atlas
  --atlas_surfaces 
    Left and right surfaces at the atlas resolution
  --component_surfaces 
    Left and right surfaces at the component resolution, in the same space as --atlas_surfaces
  -m, --name 
    Name of the grey matter atlas used to name the output. Default is atlas

White matter atlas options:
  -W, --wm_atlas 
    White matter atlas nifti: 3D integer labels or 4D probabilistic (one volume per tract)
  --wm_labels 
    csv (label value or volume number, name) or an FSL atlas xml of white matter label names
  --wm_prob_threshold 
    Percentage to threshold each tract of a 4D probabilistic atlas at. Default is 25
  --wm_name 
    Name of the white matter atlas used to name the output. Default is wm_atlas

Example
-------

.. code-block:: text

    nfact_stats interp -n /path/to/nfact_decomp -d 75 -o /path/to/output \
        -A CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_netassignments_LR.dlabel.nii \
        -L ColeAnticevic_names.csv \
        --atlas_surfaces S1200.L.inflated_MSMAll.32k_fs_LR.surf.gii S1200.R.inflated_MSMAll.32k_fs_LR.surf.gii \
        --component_surfaces L_inflated_10k.surf.gii R_inflated_10k.surf.gii \
        -m cole

White matter only, with FSL's XTRACT probabilistic tract atlas:

.. code-block:: text

    nfact_stats interp -n /path/to/nfact_decomp -d 75 -o /path/to/output \
        -W $FSLDIR/data/atlases/XTRACT/xtract-tract-atlases-prob-1mm.nii.gz \
        --wm_labels $FSLDIR/data/atlases/XTRACT.xml \
        --wm_name xtract
