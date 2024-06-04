#!/bin/bash
#SBATCH --job-name=FF_sim
#SBATCH --output=%x.out
#SBATCH --partition condo
#SBATCH --qos condo
#SBATCH --constraint jm217
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --time=120:00:00

echo "Starting time is $(date)"

cd $SLURM_SUBMIT_DIR

module load gcc/11.2.1
module load mkl/19.0.5
module load nvhpc/22.7
module load python/3.12-anaconda
conda activate openmm_sim

export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH

python ~/FF_SelfAssembly/sim_FF.py ~/FF_SelfAssembly/box_FF_N120_dens50.0.pdb 500000 500000000

echo "Ended at time $(date)"
