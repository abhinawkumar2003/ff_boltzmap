
import sys, os
import parmed as pmd
import openmm as mm
from openmm import app as mmapp


args = sys.argv[1:]
structure_file = args[0]
n_equil_steps = int(args[1])
n_prod_steps = int(args[2])


forcefield = mmapp.ForceField('amber14/protein.ff15ipq.xml')
forcefield.loadFile('implicit/gbn2.xml')

box_FF = mmapp.PDBFile(structure_file)

system = forcefield.createSystem(box_FF.topology,
                                 nonbondedMethod=mmapp.CutoffPeriodic,
                                 nonbondedCutoff=3*mm.unit.nanometers,
                                 constraints=mmapp.HBonds,
                                 removeCMMotion=True,
                                )

integrator = mm.LangevinMiddleIntegrator(300*mm.unit.kelvin, 1/mm.unit.picosecond, 0.002*mm.unit.picoseconds)
simulation = mmapp.Simulation(box_FF.topology, system, integrator, platform=mm.Platform.getPlatformByName('CUDA'))

simulation.context.setPositions(box_FF.positions)
with open('system.xml', 'w') as f:
    f.write(mm.XmlSerializer.serialize(system))


simulation.minimizeEnergy()

simulation.step(n_equil_steps) 

with open('eq_state.xml', 'w') as f:
    simulation.saveState(f)
eq_state = simulation.context.getState(getPositions=True)
with open("eq.pdb", "w") as f:
    mmapp.PDBFile.writeFile(box_FF.topology, eq_state.getPositions(), f)


simulation.reporters.append(
        pmd.openmm.NetCDFReporter(
        "traj.nc", # File name
        500000, # Waits this many time steps between reports
        crds=True, 
    )
)

simulation.reporters.append(
    mmapp.StateDataReporter(
        "info.txt", # File name
        500000, # Waits this many time steps between reports
        step=True, 
        time=True, 
        potentialEnergy=True, 
        kineticEnergy=True,
        totalEnergy=True,
        temperature=True,
        volume=False, 
        speed=True, 
    )
)

simulation.reporters.append(
    mmapp.CheckpointReporter(
        "checkpoint.xml", # File name
        5000000, # Waits this many time steps between writing a new checkpoint (overwrites old checkpoint)
        writeState=True, # Whether to write a checkpoint or just the state
    )
)

simulation.step(n_prod_steps)

with open('final_state.xml', 'w') as f:
    simulation.saveState(f)
