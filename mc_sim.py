
import sys, os
import pickle
import argparse

import numpy as np

import vaemolsim
import tensorflow as tf

import openmm as mm
from openmm import app as mmapp

import prep_inputs
from coord_transforms import get_h_bond_info, fill_in_h_bonds, xyz_from_bat_numpy
from vae_train_analyze import build_model


class FF_Energy_BAT(object):
    
    def __init__(self, bat_obj, pdb_file, T=300):
        self.bat_obj = bat_obj
        h_inds, non_h_inds, hbond_lengths = get_h_bond_info(bat_obj)
        h_inds = [ind + 3 for ind in h_inds]
        non_h_inds = [0, 1, 2] + [ind + 3 for ind in non_h_inds]
        self.h_inds = h_inds
        self.non_h_inds = non_h_inds
        self.hbond_lengths = hbond_lengths
        self.n_torsions = len(bat_obj._torsions)

        self.beta = 1 / (T*mm.unit.kelvin * mm.unit.MOLAR_GAS_CONSTANT_R).value_in_unit(mm.unit.kilojoules_per_mole)

        mm_pdb = mmapp.PDBFile(pdb_file)
        mm_pdb = prep_inputs.modify_pdb_naming(mm_pdb)
        self.top = mm_pdb.topology
        self.ff = prep_inputs.forcefield
        self.ff.loadFile('implicit/gbn2.xml')
        self.system = self.ff.createSystem(self.top,
                                           nonbondedMethod=mmapp.CutoffPeriodic,
                                           nonbondedCutoff=3*mm.unit.nanometers,
                                           constraints=mmapp.HBonds,
                                          )
        self.integrator = mm.LangevinMiddleIntegrator(T*mm.unit.kelvin, 1/mm.unit.picosecond, 0.002*mm.unit.picosecond)
        self.sim = mmapp.Simulation(self.top, self.system, self.integrator)

    def __call__(self, partial_bat_configs, include_log_det_jac=True):

        # Fill in bonds involving hydrogens
        with_h_bat = fill_in_h_bonds(partial_bat_configs, self.h_inds, self.non_h_inds, self.hbond_lengths)
        
        # Define global translation and rotation - won't change energy, so select for stability of log-Jacobian-determinant
        trans_rot = np.tile([[0.0, 0.0, 0.0, 0.0, np.pi/2, 0.0]], (partial_bat_configs.shape[0], 1))

        # Complete BAT coordinates
        bat_configs = np.concatenate([trans_rot, with_h_bat], axis=1)

        # Convert to XYZ
        xyz_configs = xyz_from_bat_numpy(bat_configs, self.bat_obj)

        # Find potential energy of each
        pot_energies = []
        for config in xyz_configs:
            self.sim.context.setPositions(config*mm.unit.angstrom)
            this_pot = self.sim.context.getState(getEnergy=True).getPotentialEnergy()
            pot_energies.append(this_pot.value_in_unit(mm.unit.kilojoules_per_mole))
        pot_energies = np.array(pot_energies)

        # Output will be -\beta*U
        out_energies = -self.beta*pot_energies

        if include_log_det_jac:
            # Find log-determinant of Jacobian from BAT to XYZ
            log_det_jac = bat_configs[:, 9:(9+self.n_torsions)]**2 * np.sin(bat_configs[:, (9+self.n_torsions):(9+2*self.n_torsions)])
            log_det_jac = np.sum(np.log(log_det_jac), axis=1)
            log_det_jac += np.log((bat_configs[:, 6]**2) * np.sin(bat_configs[:, 4]))
            log_det_jac += np.log((bat_configs[:, 7]**2) * np.sin(bat_configs[:, 8]))

            # Subtract log-determinant of Jacobian from output
            out_energies = out_energies - log_det_jac

        return out_energies


if __name__ == '__main__':
    
    # Load in arguments
    parser = argparse.ArgumentParser(prog='mc_sim',
                                     description='Performs VAE-based MC of a single FF molecule',
                                     )
    parser.add_argument('bat_obj_file', help='location of MDAnalysis BAT object to load')
    parser.add_argument('data_file', help='file containing training data (raw BAT data for each frame as .npy format)')
    parser.add_argument('model_ckpt', help='where model checkpoint is saved - should end in .ckpt')
    parser.add_argument('pdb_file', help='PDB file to define molecular topology')
    parser.add_argument('--n_sims', '-n', type=int, default=1000, help='number of parallel simulations')
    parser.add_argument('--n_steps', '-s', type=int, default=1000, help='number of MC steps')
    parser.add_argument('--n_write', '-w', type=int, default=1, help='number of steps between saving simulation info')

    args = parser.parse_args(sys.argv[1:])

    # Read in data - will use to build model and select random configurations for starting VAE-based MC sim
    data = np.load(args.data_file)

    # Read in BAT object
    with open(args.bat_obj_file, 'rb') as f:
        bat_obj = pickle.load(f)

    # Define energy function
    energy_func = FF_Energy_BAT(bat_obj, args.pdb_file)

    # Adjust data to exclude global translation and rotation, as well as rigid bonds involving hydrogens
    data = data[:, 6:][:, energy_func.non_h_inds]

    # Build model
    model = build_model(bat_obj)

    # Set optimizer and compile
    model.compile(tf.keras.optimizers.Adam(),
                  loss=vaemolsim.losses.LogProbLoss()
                  )

    # Finish building model
    _ = model(data[:2, :])

    # Load weights
    model.load_weights(args.model_ckpt).expect_partial()

    # Select random configurations (with replacement) from data loaded
    rng = np.random.default_rng()
    sel_inds = rng.integers(low=0, high=data.shape[0], size=args.n_sims)
    start_configs = data[sel_inds, ...]

    # Get starting energies (actual potential energies)
    start_energies = energy_func(start_configs, include_log_det_jac=False)

    # Set up VAE-based MC sim
    sim = vaemolsim.mcmc.MCMC(model, energy_func)

    # Save simulation info every n_write steps
    sim_configs = [start_configs]
    sim_energies = [start_energies]
    sim_acc = [0] # Note acceptance is cumulative, so running average, not just over last block
    tot_steps = 0
    print('Starting simulation...')
    while tot_steps < args.n_steps:
        new_configs, new_energies = sim.run(sim_configs[-1], n_steps=args.n_write)
        sim_configs.append(new_configs)
        sim_acc.append(sim.acceptance_rate)
        # Need to recalculate energies to get actual potential energies with log-det-jac
        sim_energies.append(energy_func(new_configs, include_log_det_jac=False))
        tot_steps += args.n_write
        print('Step %i, acceptance rate %f'%(tot_steps, sim_acc[-1]))

    # Save simulation info to file
    np.savez('vae_mc_sim_FF_info.npz',
             configs=np.array(sim_configs),
             energies=np.array(sim_energies),
             acc_rate=np.array(sim_acc),
            )

