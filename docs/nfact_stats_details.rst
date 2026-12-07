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

This defines each group level grey matter component by how much it overlaps with the networks/regions of an atlas.
Each component is thresholded (mean + threshold * std, calculated over the seed), binarised and compared to every atlas label with the Dice coefficient. 

The atlas can be a dlabel/dscalar cifti, left and right label.gii files and/or a nifti volume of integer labels (0 is unlabelled). 
Label names are taken from the atlas (dlabel/label.gii label tables) or from a csv given with ``--labels`` (first column label value, second column name).

The atlas is resampled into component space:

- surfaces: if the atlas and components have a different number of vertices, each component vertex takes the label of the nearest atlas vertex. 
  This needs ``--atlas_surfaces`` and ``--component_surfaces`` (left then right) in the same space, i.e the 32k and 10k inflated surfaces of the same template.
- volumes: the atlas is resampled onto the component voxel grid with nearest neighbour interpolation.

Only vertices/voxels in the seed (non-zero in any component) are used, so image background and medial wall do not count towards the atlas networks.

Components and atlases can be surface only, volume only or both, and can have one or both hemispheres. 
Only the parts both have are scored, i.e a surface atlas with surface and volume components defines the components on the surfaces only (with a warning). 
If the atlas covers none of the components interp exits with an error. 
The hemisphere of gifti files is taken from their AnatomicalStructurePrimary metadata, or from the file name (left/right, L/R or FreeSurfer lh/rh).

Output is ``<name>_<algo>_dim<dim>_definitions.csv`` in the nfact_stats folder, with one row per component: the best matching network, its Dice score and the Dice score with every network.

Usage
-------

.. code-block:: text

    nfact_stats interp [-h] [-O] [-o OUTDIR] [-d DIM] [-n NFACT_FOLDER] [-a ALGO] 
    -A ATLAS [ATLAS ...] [-L LABELS] [--atlas_surfaces LEFT RIGHT] 
    [--component_surfaces LEFT RIGHT] [-t THRESHOLD] [-m NAME]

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

Atlas options:
  -A, --atlas 
    Atlas file(s). A dlabel/dscalar cifti, L and R label.gii files and/or a nifti volume
  -L, --labels 
    csv of label names (label value, name). Overrides names stored in the atlas. Required to name a nifti atlas
  --atlas_surfaces 
    Left and right surfaces at the atlas resolution
  --component_surfaces 
    Left and right surfaces at the component resolution, in the same space as --atlas_surfaces
  -t, --threshold 
    Z score to threshold each component at before binarising. Default is 2. 0 is no thresholding
  -m, --name 
    Name of the atlas used to name the output. Default is atlas

Example
-------

.. code-block:: text

    nfact_stats interp -n /path/to/nfact_decomp -d 75 -o /path/to/output \
        -A CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_netassignments_LR.dlabel.nii \
        -L ColeAnticevic_names.csv \
        --atlas_surfaces S1200.L.inflated_MSMAll.32k_fs_LR.surf.gii S1200.R.inflated_MSMAll.32k_fs_LR.surf.gii \
        --component_surfaces L_inflated_10k.surf.gii R_inflated_10k.surf.gii \
        -m cole
