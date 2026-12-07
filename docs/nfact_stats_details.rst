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

This defines each group level component by how much it overlaps with the networks/regions/tracts of an atlas. 
Grey matter components are defined with a grey matter atlas (``--atlas``) and white matter components with a white matter atlas (``--wm_atlas``). 
Either or both can be given.
Each component is thresholded (mean + threshold * std, calculated over the seed), binarised and compared to every atlas label with the Dice coefficient. 

The atlas can be a dlabel/dscalar cifti, left and right label.gii files and/or a nifti volume of integer labels (0 is unlabelled). 
Label names are taken from the atlas (dlabel/label.gii label tables) or from ``--labels``: a csv (first column label value, second column name) or an FSL atlas xml.

The atlas is resampled into component space:

- surfaces: if the atlas and components have a different number of vertices, each component vertex takes the label of the nearest atlas vertex. 
  This needs ``--atlas_surfaces`` and ``--component_surfaces`` (left then right) in the same space, i.e the 32k and 10k inflated surfaces of the same template.
- volumes: the atlas is resampled onto the component voxel grid with nearest neighbour interpolation.

Only vertices/voxels in the seed (non-zero in any component) are used, so image background and medial wall do not count towards the atlas networks.

Components and atlases can be surface only, volume only or both, and can have one or both hemispheres. 
Only the parts both have are scored, i.e a surface atlas with surface and volume components defines the components on the surfaces only (with a warning). 
If the atlas covers none of the components interp exits with an error. 
The hemisphere of gifti files is taken from their AnatomicalStructurePrimary metadata, or from the file name (left/right, L/R or FreeSurfer lh/rh).

White matter
------------

The white matter atlas must be a nifti in the same space as the white matter components (i.e MNI152). It is resampled onto the component voxel grid. It can be:

- a 3D image of integer labels (i.e ``$FSLDIR/data/atlases/JHU/JHU-ICBM-labels-2mm.nii.gz``), resampled with nearest neighbour.
- a 4D probabilistic atlas with one volume per tract (i.e XTRACT or ``JHU-ICBM-tracts-prob-1mm.nii.gz``). Each tract is resampled with linear interpolation and binarised at ``--wm_prob_threshold`` percent (default 25). Atlases stored as 0 to 1 are treated as proportions. Tracts can overlap.

Names come from ``--wm_labels``: a csv (label value, or volume number from 0 for a 4D atlas, then name) or an FSL atlas xml (i.e ``$FSLDIR/data/atlases/XTRACT.xml``). 
Without names the networks are named by label value (or ``volume_<n>``).
Only voxels in the tract space (non-zero in any component) are used.

Output
------

``G_<name>_<algo>_dim<dim>_definitions.csv`` (grey matter) and ``W_<wm_name>_<algo>_dim<dim>_definitions.csv`` (white matter) in the nfact_stats folder, with one row per component: the best matching network, its Dice score and the Dice score with every network.

Usage
-------

.. code-block:: text

    nfact_stats interp [-h] [-O] [-o OUTDIR] [-d DIM] [-n NFACT_FOLDER] [-a ALGO] 
    [-A ATLAS [ATLAS ...]] [-L LABELS] [--atlas_surfaces LEFT RIGHT] 
    [--component_surfaces LEFT RIGHT] [-t THRESHOLD] [-m NAME] 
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

Grey matter atlas options:
  -A, --atlas 
    Atlas file(s). A dlabel/dscalar cifti, L and R label.gii files and/or a nifti volume
  -L, --labels 
    csv of label names (label value, name) or an FSL atlas xml. Overrides names stored in the atlas. Required to name a nifti atlas
  --atlas_surfaces 
    Left and right surfaces at the atlas resolution
  --component_surfaces 
    Left and right surfaces at the component resolution, in the same space as --atlas_surfaces
  -t, --threshold 
    Z score to threshold each grey and white matter component at before binarising. Default is 2. 0 is no thresholding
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
