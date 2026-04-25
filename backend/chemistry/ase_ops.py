"""
ASE Operations Module - Molecular Mechanics & Geometry Optimization
Handles ASE-based molecular geometry optimization, energy calculation,
vibrational analysis, and molecular dynamics.
"""

import logging
import json
from typing import Dict, Any, Optional, List

import numpy as np

try:
    from ase import Atoms
    from ase.optimize import BFGS, LBFGS, GPMin, FIRE
    from ase.calculators.emt import EMT
    from ase.calculators.lj import LennardJones
    from ase.io import read, write
    from ase.vibrations import Vibrations
    from ase.thermochemistry import IdealGasThermo
    from ase.build import molecule as ase_molecule
    from ase.constraints import FixAtoms
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    import ase.units as units
    from io import StringIO, BytesIO
    ASE_AVAILABLE = True
    logging.info("ASE loaded successfully")
except ImportError as e:
    ASE_AVAILABLE = False
    logging.warning(f"ASE not available: {e}")

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


class ASEMoleculeProcessor:
    """ASE-based molecular mechanics and geometry optimization."""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        if not ASE_AVAILABLE:
            raise RuntimeError("ASE is not installed")

    def smiles_to_ase_atoms(self, smiles: str, calculator: str = "emt") -> Atoms:
        """
        Convert SMILES to ASE Atoms object with 3D coordinates.
        Generates initial 3D geometry via RDKit then creates ASE object.
        """
        if not RDKIT_AVAILABLE:
            raise RuntimeError("RDKit required for SMILES → ASE conversion")

        mol = Chem.MolFromSmiles(smiles)
        mol = Chem.AddHs(mol)

        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        AllChem.EmbedMolecule(mol, params)
        AllChem.MMFFOptimizeMolecule(mol)

        conf = mol.GetConformer()
        symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        positions = [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]

        atoms = Atoms(symbols=symbols, positions=positions)

        calc_map = {
            "emt": EMT(),
            "lj": LennardJones(),
        }
        calc = calc_map.get(calculator.lower(), EMT())
        atoms.calc = calc

        return atoms

    def optimize_geometry(self, smiles: str, method: str = "bfgs",
                          fmax: float = 0.05, steps: int = 500,
                          calculator: str = "emt") -> Dict[str, Any]:
        """
        Optimize molecular geometry using ASE.
        Returns optimized coordinates, energy trajectory, and convergence info.
        """
        atoms = self.smiles_to_ase_atoms(smiles, calculator)

        initial_energy = atoms.get_potential_energy()
        initial_positions = atoms.get_positions().tolist()

        # Energy trajectory
        energies = [initial_energy]
        forces_max = []

        optimizer_map = {
            "bfgs": BFGS,
            "lbfgs": LBFGS,
            "gpmin": GPMin,
            "fire": FIRE,
        }
        OptimizerClass = optimizer_map.get(method.lower(), BFGS)

        logfile_content = []

        def callback():
            e = atoms.get_potential_energy()
            f = np.max(np.abs(atoms.get_forces()))
            energies.append(e)
            forces_max.append(f)

        opt = OptimizerClass(atoms, logfile=None)
        opt.attach(callback, interval=1)
        converged = opt.run(fmax=fmax, steps=steps)

        final_energy = atoms.get_potential_energy()
        final_positions = atoms.get_positions().tolist()
        final_forces = atoms.get_forces().tolist()

        # Build optimized molblock
        optimized_xyz = self._atoms_to_xyz(atoms)

        return {
            "converged": bool(converged),
            "method": method,
            "calculator": calculator,
            "initialEnergy": float(initial_energy),
            "finalEnergy": float(final_energy),
            "energyChange": float(final_energy - initial_energy),
            "energyUnit": "eV",
            "numSteps": len(energies) - 1,
            "maxForce": float(np.max(np.abs(atoms.get_forces()))),
            "fmaxTarget": fmax,
            "energyTrajectory": [float(e) for e in energies],
            "forcesMaxTrajectory": [float(f) for f in forces_max],
            "initialPositions": initial_positions,
            "finalPositions": final_positions,
            "forces": final_forces,
            "symbols": atoms.get_chemical_symbols(),
            "optimizedXYZ": optimized_xyz,
            "bondLengths": self._calculate_bond_lengths(atoms),
            "bondAngles": self._calculate_bond_angles(atoms, smiles),
        }

    def calculate_vibrational_modes(self, smiles: str, calculator: str = "emt") -> Dict:
        """Calculate vibrational frequencies using finite differences."""
        atoms = self.smiles_to_ase_atoms(smiles, calculator)

        # Optimize first
        opt = BFGS(atoms, logfile=None)
        opt.run(fmax=0.01, steps=300)

        try:
            import tempfile, os
            with tempfile.TemporaryDirectory() as tmpdir:
                vib = Vibrations(atoms, name=os.path.join(tmpdir, "vib"))
                vib.run()
                vib.summary()

                freqs = vib.get_frequencies()
                energies_vib = vib.get_energies()

                return {
                    "frequencies": [float(f.real) for f in freqs],
                    "frequencies_imag": [float(f.imag) for f in freqs],
                    "energies": [float(e.real) for e in energies_vib],
                    "numModes": len(freqs),
                    "zeroPointEnergy": float(vib.get_zero_point_energy()),
                    "hasImaginaryModes": any(f.imag > 0.5 for f in freqs),
                }
        except Exception as e:
            return {"error": str(e), "frequencies": [], "zeroPointEnergy": 0.0}

    def run_molecular_dynamics(self, smiles: str, temperature: float = 300.0,
                                timestep: float = 1.0, steps: int = 200,
                                calculator: str = "emt") -> Dict:
        """
        Run short NVT molecular dynamics simulation.
        Returns trajectory snapshots and thermodynamic data.
        """
        atoms = self.smiles_to_ase_atoms(smiles, calculator)

        # Initialize velocities
        MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)

        dyn = Langevin(atoms, timestep * units.fs, temperature_K=temperature, friction=0.01)

        trajectory = []
        temps = []
        kinetic_energies = []
        potential_energies = []

        def record():
            trajectory.append(atoms.get_positions().tolist())
            temps.append(float(atoms.get_temperature()))
            kinetic_energies.append(float(atoms.get_kinetic_energy()))
            potential_energies.append(float(atoms.get_potential_energy()))

        dyn.attach(record, interval=max(1, steps // 100))
        dyn.run(steps)

        return {
            "temperature": temperature,
            "timestep": timestep,
            "steps": steps,
            "symbols": atoms.get_chemical_symbols(),
            "finalTemperature": float(atoms.get_temperature()),
            "avgTemperature": float(np.mean(temps)),
            "avgKineticEnergy": float(np.mean(kinetic_energies)),
            "avgPotentialEnergy": float(np.mean(potential_energies)),
            "trajectory": trajectory[::max(1, len(trajectory)//20)],  # Subsample
            "temperatures": temps,
            "kineticEnergies": kinetic_energies,
            "potentialEnergies": potential_energies,
        }

    def calculate_single_point_energy(self, smiles: str, calculator: str = "emt") -> Dict:
        """Calculate single point energy for a molecule."""
        atoms = self.smiles_to_ase_atoms(smiles, calculator)

        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        stress = None
        try:
            stress = atoms.get_stress().tolist()
        except Exception:
            pass

        return {
            "energy": float(energy),
            "energyUnit": "eV",
            "forces": forces.tolist(),
            "maxForce": float(np.max(np.abs(forces))),
            "rmsForce": float(np.sqrt(np.mean(forces**2))),
            "stress": stress,
            "calculator": calculator,
            "symbols": atoms.get_chemical_symbols(),
            "positions": atoms.get_positions().tolist(),
        }

    def _atoms_to_xyz(self, atoms: Atoms) -> str:
        """Convert ASE Atoms to XYZ string."""
        lines = [str(len(atoms)), "ASE Optimized Structure"]
        for sym, pos in zip(atoms.get_chemical_symbols(), atoms.get_positions()):
            lines.append(f"{sym:<3} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f}")
        return "\n".join(lines)

    def _calculate_bond_lengths(self, atoms: Atoms) -> List[Dict]:
        """Calculate pairwise distances for bonded atoms."""
        from ase.neighborlist import NeighborList, natural_cutoffs
        cutoffs = natural_cutoffs(atoms, mult=1.2)
        nl = NeighborList(cutoffs, self_interaction=False, bothways=False)
        nl.update(atoms)

        bond_lengths = []
        for i in range(len(atoms)):
            indices, offsets = nl.get_neighbors(i)
            for j, offset in zip(indices, offsets):
                if j > i:
                    dist = atoms.get_distance(i, j, mic=True)
                    bond_lengths.append({
                        "atom1": int(i),
                        "sym1": atoms[i].symbol,
                        "atom2": int(j),
                        "sym2": atoms[j].symbol,
                        "length": round(float(dist), 4),
                        "unit": "Å",
                    })
        return bond_lengths[:50]

    def _calculate_bond_angles(self, atoms: Atoms, smiles: str) -> List[Dict]:
        """Calculate key bond angles."""
        from ase.neighborlist import NeighborList, natural_cutoffs
        cutoffs = natural_cutoffs(atoms, mult=1.2)
        nl = NeighborList(cutoffs, self_interaction=False, bothways=True)
        nl.update(atoms)

        angles = []
        for j in range(len(atoms)):
            neighbors, _ = nl.get_neighbors(j)
            neighbors = list(neighbors)
            for ii in range(len(neighbors)):
                for kk in range(ii + 1, len(neighbors)):
                    i, k = neighbors[ii], neighbors[kk]
                    angle = atoms.get_angle(i, j, k, mic=True)
                    angles.append({
                        "atom1": int(i), "sym1": atoms[i].symbol,
                        "center": int(j), "symC": atoms[j].symbol,
                        "atom3": int(k), "sym3": atoms[k].symbol,
                        "angle": round(float(angle), 2),
                        "unit": "degrees",
                    })
                    if len(angles) >= 30:
                        return angles
        return angles
