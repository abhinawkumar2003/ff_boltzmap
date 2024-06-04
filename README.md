
Simulations can be run using the code within "simulations."
Due to the large size of trajectory and other data files, they should not be stored in a git repository.

To install the conda environment for running the simulations and performing all training and analyses, use
    conda env create -f env_ff_assembly.yaml
    conda activate ff_assembly
Then pull and install the latest vae-mol-sim package from GitLab: https://git.uark.edu/jm217/vae-mol-sim. In short, once you've pulled the git repository to a location of your choosing, make sure the ff_assembly environment is activated, and in the repository directory, run
    pip install -e ./ --no-deps

When running all code (or simulations), you will want to create a separate directory for data outside the git repository directory.
Within that, you can create directories like "run1" to store the raw simulation data, "train_data" for the training datasets, "models" to hold the trained models and "analysis" to hold the analysis outputs.
Assuming that structure in your separate directory, and you are in that directory, you would execute the code as follows, assuming that the git repository "ff-self-assembly" is in a directory called "bin" within your home directory.

To generate inputs for training:
    cd train_data
    python ~/bin/ff-self-assembly/prep_inputs.py ../box_FF_N120_dens50.0.pdb ../run1/traj.nc ../FF_CG_ref.pdb

To train a single model (specifically the C-terminal backbone in BAT coordinates):
    cd models
    python ~/bin/ff-self-assembly/train_and_analyze.py train BB_c BAT --data ../train_data/BB_c_BAT*.tfrecord
Or for a help message:
    python ~/bin/ff-self-assembly/train_and_analyze.py train --help
For the sidechains, the data files will be in the format SC1_n_XYZ*.tfrecord. Since you want to use both the N-terminal and C-terminal data for training, you will need to select all of those files with something like --data ../train_data/SC1*XYZ*.tfrecord.

To analyze a single trained model:
    cd analysis
    python ~/bin/ff-self-assembly/train_and_analyze.py analyze_single BB_c BAT -m ../models/BB_c_BAT_decoder/BB_c_BAT_weights.ckpt --data ../train_data/BB_c_BAT*.tfrecord 
The output from the analysis script will be a single .npz file with two fields, "samples" and "targets". The targets are the training targets while the samples are single samples drawn from the decoding probability distribution for each example in the full data set. You can use this to compare the distribution of all target and sampled degrees of freedom, as well as compute RMSD between the two. This will work for both BAT and XYZ coordinates.

