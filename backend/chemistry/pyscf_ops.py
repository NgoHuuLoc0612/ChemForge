"""
PySCF Quantum Chemistry Module
Handles ab initio and DFT calculations: HF, DFT, MP2, CCSD(T),
molecular orbital analysis, population analysis, and spectral properties.
"""

import logging
import json
from typing import Dict, Any, Optional, List

import numpy as np

try:
    import pyscf
    from pyscf import gto, scf, dft, mp, cc, tdscf, lo
    from pyscf import tools
    try:
        from pyscf.geomopt import geometric_solver, berny_solver
    except ImportError:
        pass
    PYSCF_AVAILABLE = True
    logging.info(f"PySCF {pyscf.__version__} loaded")
except ImportError as e:
    PYSCF_AVAILABLE = False
    logging.warning(f"PySCF not available: {e}")

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


class PySCFCalculator:
    """PySCF-based quantum chemistry calculator."""

    # Common basis sets organized by quality/cost
    BASIS_SETS = {
        "minimal": ["sto-3g", "3-21g"],
        "double_zeta": ["6-31g", "6-31g*", "6-31g**", "6-311g**", "cc-pvdz", "aug-cc-pvdz"],
        "triple_zeta": ["6-311+g**", "cc-pvtz", "aug-cc-pvtz", "def2-tzvp"],
        "quadruple_zeta": ["cc-pvqz", "def2-qzvp"],
    }

    METHODS = {
        "hf": "Hartree-Fock",
        "b3lyp": "B3LYP DFT",
        "pbe0": "PBE0 DFT",
        "m06-2x": "M06-2X DFT",
        "wb97x-d": "ωB97X-D DFT",
        "mp2": "MP2",
        "ccsd": "CCSD",
        "ccsd(t)": "CCSD(T)",
    }

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        if not PYSCF_AVAILABLE:
            raise RuntimeError("PySCF not installed")

    def smiles_to_pyscf_mol(self, smiles: str, charge: int = 0,
                             spin: int = 0, basis: str = "sto-3g") -> gto.Mole:
        """Convert SMILES to PySCF Mole object with 3D coordinates."""
        if not RDKIT_AVAILABLE:
            raise RuntimeError("RDKit required for SMILES → PySCF conversion")

        # Generate 3D coordinates with RDKit
        mol_rdkit = Chem.MolFromSmiles(smiles)
        mol_rdkit = Chem.AddHs(mol_rdkit)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        AllChem.EmbedMolecule(mol_rdkit, params)
        AllChem.MMFFOptimizeMolecule(mol_rdkit)

        conf = mol_rdkit.GetConformer()
        atoms = []
        for atom in mol_rdkit.GetAtoms():
            pos = conf.GetAtomPosition(atom.GetIdx())
            atoms.append(f"{atom.GetSymbol()} {pos.x:.6f} {pos.y:.6f} {pos.z:.6f}")

        atom_str = "; ".join(atoms)

        mol_pyscf = gto.Mole()
        mol_pyscf.atom = atom_str
        mol_pyscf.charge = charge
        mol_pyscf.spin = spin
        mol_pyscf.basis = basis
        mol_pyscf.verbose = 0
        mol_pyscf.max_memory = 4000  # MB
        mol_pyscf.build()

        return mol_pyscf

    def run_hf(self, smiles: str, basis: str = "sto-3g",
               charge: int = 0, spin: int = 0) -> Dict:
        """Run Hartree-Fock calculation."""
        mol = self.smiles_to_pyscf_mol(smiles, charge, spin, basis)

        if spin == 0:
            mf = scf.RHF(mol)
        else:
            mf = scf.UHF(mol)

        mf.max_cycle = 200
        mf.conv_tol = 1e-9
        mf.kernel()

        return self._extract_scf_results(mol, mf, "HF", basis)

    def run_dft(self, smiles: str, functional: str = "b3lyp",
                basis: str = "6-31g*", charge: int = 0, spin: int = 0) -> Dict:
        """Run DFT calculation."""
        mol = self.smiles_to_pyscf_mol(smiles, charge, spin, basis)

        if spin == 0:
            mf = dft.RKS(mol)
        else:
            mf = dft.UKS(mol)

        mf.xc = functional
        mf.grids.level = 3
        mf.max_cycle = 200
        mf.conv_tol = 1e-9
        mf.kernel()

        results = self._extract_scf_results(mol, mf, f"DFT/{functional}", basis)

        # Add DFT-specific properties
        if mf.converged:
            results["dispersionCorrection"] = functional.lower() in ["wb97x-d", "b97-d", "b3lyp-d3"]

        return results

    def run_mp2(self, smiles: str, basis: str = "6-31g*",
                charge: int = 0, spin: int = 0) -> Dict:
        """Run MP2 post-HF correlation calculation."""
        mol = self.smiles_to_pyscf_mol(smiles, charge, spin, basis)
        mf = scf.RHF(mol).run()

        if not mf.converged:
            raise RuntimeError("HF did not converge, cannot proceed to MP2")

        mp2 = mp.MP2(mf)
        mp2.kernel()

        hf_results = self._extract_scf_results(mol, mf, "HF", basis)
        return {
            **hf_results,
            "method": "MP2",
            "mp2Energy": float(mp2.e_tot) if mp2.e_tot else None,
            "mp2CorrelationEnergy": float(mp2.e_corr) if mp2.e_corr else None,
            "hfEnergy": float(mf.e_tot),
        }

    def run_tddft(self, smiles: str, functional: str = "b3lyp",
                  basis: str = "6-31g*", nstates: int = 10,
                  charge: int = 0, spin: int = 0) -> Dict:
        """Run TDDFT for excited states and UV-Vis spectrum."""
        mol = self.smiles_to_pyscf_mol(smiles, charge, spin, basis)
        mf = dft.RKS(mol)
        mf.xc = functional
        mf.grids.level = 3
        mf.kernel()

        if not mf.converged:
            raise RuntimeError("DFT did not converge for TDDFT")

        td = tdscf.TDDFT(mf)
        td.nstates = nstates
        td.kernel()

        # Excitation energies (eV) and oscillator strengths
        excitations = []
        for i, (e, f) in enumerate(zip(td.e, td.oscillator_strength())):
            excitations.append({
                "state": i + 1,
                "excitationEnergy_eV": round(float(e) * 27.2114, 4),
                "excitationEnergy_nm": round(1239.84 / (float(e) * 27.2114), 2),
                "oscillatorStrength": round(float(f), 6),
            })

        # Simulated UV-Vis spectrum (Gaussian broadening)
        spectrum = self._simulate_uvvis(excitations)

        return {
            "method": f"TDDFT/{functional}",
            "basis": basis,
            "nStates": nstates,
            "excitations": excitations,
            "uvvisSpectrum": spectrum,
            "homolumoGap_eV": self._homo_lumo_gap(mf),
        }

    def analyze_molecular_orbitals(self, smiles: str, basis: str = "sto-3g",
                                   method: str = "hf", charge: int = 0) -> Dict:
        """Analyze molecular orbitals: energies, HOMO/LUMO, occupation."""
        mol = self.smiles_to_pyscf_mol(smiles, 0, 0, basis)

        if method.lower() == "hf":
            mf = scf.RHF(mol).run()
        else:
            mf = dft.RKS(mol)
            mf.xc = method
            mf.kernel()

        mo_energies = mf.mo_energy  # In Hartree
        mo_occ = mf.mo_occ
        n_occ = int(np.sum(mo_occ > 0))
        n_virt = len(mo_energies) - n_occ

        homo_idx = n_occ - 1
        lumo_idx = n_occ

        mo_data = []
        for i, (e, occ) in enumerate(zip(mo_energies, mo_occ)):
            mo_data.append({
                "index": i,
                "energy_hartree": round(float(e), 6),
                "energy_eV": round(float(e) * 27.2114, 4),
                "occupation": float(occ),
                "label": "HOMO" if i == homo_idx else ("LUMO" if i == lumo_idx else
                          f"HOMO-{homo_idx-i}" if i < homo_idx else f"LUMO+{i-lumo_idx}"),
            })

        homo_energy = float(mo_energies[homo_idx]) * 27.2114
        lumo_energy = float(mo_energies[lumo_idx]) * 27.2114

        # Mulliken population analysis
        mulliken = mf.mulliken_pop()

        return {
            "method": method,
            "basis": basis,
            "numOccupied": n_occ,
            "numVirtual": n_virt,
            "numBasisFunctions": len(mo_energies),
            "homoEnergy_eV": round(homo_energy, 4),
            "lumoEnergy_eV": round(lumo_energy, 4),
            "homoLumoGap_eV": round(lumo_energy - homo_energy, 4),
            "ionizationPotential_eV": round(-homo_energy, 4),
            "electronAffinity_eV": round(-lumo_energy, 4),
            "chemicalPotential_eV": round((homo_energy + lumo_energy) / 2, 4),
            "chemicalHardness_eV": round((lumo_energy - homo_energy) / 2, 4),
            "electronegativity_eV": round(-(homo_energy + lumo_energy) / 2, 4),
            "electrophilicityIndex": round(
                ((homo_energy + lumo_energy) / 2)**2 / (2 * (lumo_energy - homo_energy) / 2), 4
            ),
            "molecularOrbitals": mo_data,
            "mullikenCharges": [round(float(c), 4) for c in mulliken[1]],
            "totalEnergy_hartree": float(mf.e_tot),
            "totalEnergy_eV": round(float(mf.e_tot) * 27.2114, 4),
        }

    def run_population_analysis(self, smiles: str, basis: str = "sto-3g",
                                 method: str = "b3lyp") -> Dict:
        """Run population and charge analysis: Mulliken, Löwdin, NBO-like."""
        mol = self.smiles_to_pyscf_mol(smiles, 0, 0, basis)

        if method.lower() == "hf":
            mf = scf.RHF(mol).run()
        else:
            mf = dft.RKS(mol)
            mf.xc = method
            mf.kernel()

        # Mulliken
        mulliken_pop, mulliken_charges = mf.mulliken_pop()

        # Löwdin
        lowdin_pop, lowdin_charges = mf.mulliken_pop(s=mol.intor_symmetric('int1e_ovlp')**0.5)

        symbols = [mol.atom_symbol(i) for i in range(mol.natm)]

        return {
            "method": method,
            "basis": basis,
            "atoms": symbols,
            "mullikenCharges": [round(float(c), 4) for c in mulliken_charges],
            "lowdinCharges": [round(float(c), 4) for c in lowdin_charges],
            "totalCharge": int(mol.charge),
            "dipoleMoment": self._calculate_dipole(mf),
        }

    def _extract_scf_results(self, mol, mf, method: str, basis: str) -> Dict:
        """Extract common SCF results."""
        results = {
            "method": method,
            "basis": basis,
            "converged": bool(mf.converged),
            "totalEnergy_hartree": float(mf.e_tot) if mf.converged else None,
            "totalEnergy_eV": round(float(mf.e_tot) * 27.2114, 4) if mf.converged else None,
            "totalEnergy_kcalmol": round(float(mf.e_tot) * 627.5094, 4) if mf.converged else None,
            "numIterations": mf.scf_summary.get("nit", 0) if hasattr(mf, "scf_summary") else 0,
            "numBasisFunctions": mol.nao_nr(),
            "numElectrons": mol.nelectron,
            "numAtoms": mol.natm,
            "charge": mol.charge,
            "spin": mol.spin,
        }

        if mf.converged:
            mo_energies = mf.mo_energy
            mo_occ = mf.mo_occ
            n_occ = int(np.sum(mo_occ > 0))

            if len(mo_energies) > n_occ:
                homo_e = float(mo_energies[n_occ - 1]) * 27.2114
                lumo_e = float(mo_energies[n_occ]) * 27.2114
                results.update({
                    "homoEnergy_eV": round(homo_e, 4),
                    "lumoEnergy_eV": round(lumo_e, 4),
                    "homoLumoGap_eV": round(lumo_e - homo_e, 4),
                    "ionizationPotential_eV": round(-homo_e, 4),
                })

            # Mulliken charges
            try:
                _, charges = mf.mulliken_pop()
                results["mullikenCharges"] = [round(float(c), 4) for c in charges]
                results["atomSymbols"] = [mol.atom_symbol(i) for i in range(mol.natm)]
            except Exception:
                pass

            # Dipole moment
            results["dipoleMoment"] = self._calculate_dipole(mf)

        return results

    def _homo_lumo_gap(self, mf) -> float:
        """Extract HOMO-LUMO gap in eV."""
        mo_occ = mf.mo_occ
        n_occ = int(np.sum(mo_occ > 0))
        mo_e = mf.mo_energy
        if len(mo_e) > n_occ:
            return round(float((mo_e[n_occ] - mo_e[n_occ-1]) * 27.2114), 4)
        return 0.0

    def _calculate_dipole(self, mf) -> Dict:
        """Calculate dipole moment."""
        try:
            dm = mf.make_rdm1()
            dip = mf.dip_moment(dm=dm, verbose=0)
            dip_magnitude = float(np.linalg.norm(dip))
            return {
                "x": round(float(dip[0]), 4),
                "y": round(float(dip[1]), 4),
                "z": round(float(dip[2]), 4),
                "magnitude": round(dip_magnitude, 4),
                "unit": "Debye",
            }
        except Exception:
            return {"magnitude": None, "unit": "Debye"}

    def _simulate_uvvis(self, excitations: List[Dict],
                        sigma: float = 0.3, npoints: int = 500) -> Dict:
        """Simulate UV-Vis spectrum using Gaussian broadening."""
        wavelengths = np.linspace(150, 800, npoints)
        intensities = np.zeros(npoints)

        for exc in excitations:
            lam = exc["excitationEnergy_nm"]
            f = exc["oscillatorStrength"]
            intensities += f * np.exp(-0.5 * ((wavelengths - lam) / sigma / lam * 100)**2)

        return {
            "wavelengths": wavelengths.tolist(),
            "intensities": (intensities / max(intensities.max(), 1e-10)).tolist(),
            "unit_x": "nm",
            "unit_y": "normalized",
        }
