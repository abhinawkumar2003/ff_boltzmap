#!/bin/bash
#SBATCH --job-name=gen_inputs
#SBATCH --output=gen_inputs.out
#SBATCH --partition condo
#SBATCH --qos condo
#SBATCH --constraint jm217
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --time=72:00:00

echo "Starting time is $(date)"

cd $SLURM_SUBMIT_DIR

module load gcc/11.2.1
module load mkl/19.0.5
module load nvhpc/22.7
module load cuda/11.8
module load cudnn/8.6.0
module load python/3.12-anaconda
conda activate ff_assembly

# Define where most of your files are
BASE_DIR="~/FF_SelfAssembly"

# Change to the scratch directory, here local_scratch is a bit better
cd /local_scratch/$SLURM_JOB_ID

# Copy over the files you want to work with to an "input directory" - could be datasets (.tfrecord files) later on
mkdir inputs
cp ${BASE_DIR}/traj.nc$ ${BASE_DIR}/box_FF_N120_dens50.0.pdb ${BASE_DIR}/FF_CG_ref.pdb inputs

# Create directory for the output and move to that
mkdir output
cd output

# Need this to avoid errors, but only do it right before python call
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH
python ${BASE_DIR}/prep_inputs.py ../inputs/box_FF_N120_dens50.0.pdb ../inputs/traj.nc ../inputs/FF_CG_ref.pdb
unset LD_LIBRARY_PATH

# Copy outputs back to submission directory, then clean up
cp -r * $SLURM_SUBMIT_DIR
cd ../
rm -r output inputs

echo "Ended at time $(date)"
