"""
OpenBabel Operations Module
Format conversion, 3D generation, force field optimization,
and chemical name-to-structure using OpenBabel.
"""

import logging
import subprocess
import tempfile
import os
from typing import Dict, Any, Optional

try:
    from openbabel import openbabel as ob
    from openbabel import pybel
    OPENBABEL_AVAILABLE = True
    logging.info("OpenBabel loaded successfully")
except ImportError as e:
    OPENBABEL_AVAILABLE = False
    logging.warning(f"OpenBabel not available: {e}")


SUPPORTED_FORMATS = {
    "smiles": {"ext": "smi", "desc": "SMILES"},
    "inchi": {"ext": "inchi", "desc": "InChI"},
    "mol": {"ext": "mol", "desc": "MDL MOL (V2000)"},
    "mol2": {"ext": "mol2", "desc": "Tripos MOL2"},
    "sdf": {"ext": "sdf", "desc": "Structure Data File"},
    "xyz": {"ext": "xyz", "desc": "XYZ Coordinates"},
    "pdb": {"ext": "pdb", "desc": "Protein Data Bank"},
    "cml": {"ext": "cml", "desc": "Chemical Markup Language"},
    "cdx": {"ext": "cdx", "desc": "ChemDraw CDX"},
    "can": {"ext": "can", "desc": "Canonical SMILES"},
    "inchikey": {"ext": "inchikey", "desc": "InChIKey"},
    "formula": {"ext": "formula", "desc": "Molecular Formula"},
    "mmcif": {"ext": "mmcif", "desc": "macromolecular CIF"},
    "turbomole": {"ext": "tmol", "desc": "Turbomole Coord"},
    "gaussian": {"ext": "com", "desc": "Gaussian Input"},
    "nwchem": {"ext": "nw", "desc": "NWChem Input"},
    "orca": {"ext": "inp", "desc": "ORCA Input"},
    "qchem": {"ext": "qcin", "desc": "Q-Chem Input"},
    "gamess": {"ext": "inp", "desc": "GAMESS Input"},
}

FORCE_FIELDS = {
    "mmff94": "MMFF94",
    "mmff94s": "MMFF94s",
    "uff": "Universal Force Field",
    "ghemical": "Ghemical",
    "gaff": "General Amber Force Field",
}


class OpenBabelProcessor:
    """OpenBabel-based chemical format processor and optimizer."""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        if not OPENBABEL_AVAILABLE:
            raise RuntimeError("OpenBabel not installed")

    def convert_format(self, molecule_str: str, input_format: str,
                       output_format: str, gen3d: bool = False,
                       optimize: bool = False) -> Dict[str, Any]:
        """Convert between chemical formats."""
        input_fmt = SUPPORTED_FORMATS.get(input_format.lower(), {}).get("ext", input_format)
        output_fmt = SUPPORTED_FORMATS.get(output_format.lower(), {}).get("ext", output_format)

        conv = ob.OBConversion()
        conv.SetInAndOutFormats(input_fmt, output_fmt)

        mol = ob.OBMol()
        if not conv.ReadString(mol, molecule_str):
            raise ValueError(f"Failed to parse {input_format} input")

        mol.StripSalts()
        mol.DeleteHydrogens()
        mol.PerceiveBondOrders()

        if gen3d:
            gen3d_builder = ob.OBBuilder()
            gen3d_builder.Build(mol)
            mol.AddHydrogens()
            self._optimize_force_field(mol, "mmff94")

        if optimize and mol.NumConformers() > 0:
            self._optimize_force_field(mol, "mmff94")

        output = conv.WriteString(mol)

        return {
            "output": output,
            "inputFormat": input_format,
            "outputFormat": output_format,
            "numAtoms": mol.NumAtoms(),
            "numBonds": mol.NumBonds(),
            "numHeavyAtoms": mol.NumHvyAtoms(),
            "formula": mol.GetFormula(),
            "exactMass": round(mol.GetExactMass(), 4),
        }

    def generate_all_formats(self, smiles: str) -> Dict[str, str]:
        """Generate all major format representations from SMILES."""
        formats = {}
        conv = ob.OBConversion()
        conv.SetInFormat("smi")
        mol = ob.OBMol()
        conv.ReadString(mol, smiles)

        output_formats = {
            "smiles": "smi",
            "can_smiles": "can",
            "inchi": "inchi",
            "inchikey": "inchikey",
            "mol": "mol",
            "mol2": "mol2",
            "sdf": "sdf",
            "pdb": "pdb",
            "xyz": "xyz",
            "cml": "cml",
            "formula": "formula",
        }

        for name, fmt in output_formats.items():
            try:
                conv.SetOutFormat(fmt)
                result = conv.WriteString(mol).strip()
                if result:
                    formats[name] = result
            except Exception as e:
                formats[name] = f"Error: {e}"

        return formats

    def name_to_smiles(self, name: str) -> Dict[str, Any]:
        """Convert IUPAC name or common name to SMILES using OpenBabel."""
        try:
            conv = ob.OBConversion()
            conv.SetInFormat("iupac")
            conv.SetOutFormat("smi")
            mol = ob.OBMol()
            if not conv.ReadString(mol, name):
                raise ValueError(f"Could not resolve name: {name}")
            smiles = conv.WriteString(mol).strip()
            return {
                "name": name,
                "smiles": smiles,
                "formula": mol.GetFormula(),
                "exactMass": round(mol.GetExactMass(), 4),
            }
        except Exception as e:
            raise ValueError(f"Name resolution failed: {e}")

    def optimize_3d(self, smiles: str, force_field: str = "mmff94",
                    steps: int = 2500) -> Dict[str, Any]:
        """Generate and optimize 3D coordinates."""
        conv = ob.OBConversion()
        conv.SetInFormat("smi")
        conv.SetOutFormat("mol")
        mol = ob.OBMol()
        conv.ReadString(mol, smiles)

        # Build 3D
        builder = ob.OBBuilder()
        builder.Build(mol)
        mol.AddHydrogens()

        # Optimize
        ff = ob.OBForceField.FindForceField(force_field)
        if ff is None:
            ff = ob.OBForceField.FindForceField("mmff94")

        ff.Setup(mol)
        ff.ConjugateGradients(steps)
        ff.GetCoordinates(mol)

        energy = ff.Energy()

        conv.SetOutFormat("xyz")
        xyz = conv.WriteString(mol)

        conv.SetOutFormat("mol")
        molblock = conv.WriteString(mol)

        conv.SetOutFormat("pdb")
        pdb = conv.WriteString(mol)

        # Extract coordinates
        atoms_data = []
        for atom in ob.OBMolAtomIter(mol):
            atoms_data.append({
                "idx": atom.GetIdx(),
                "symbol": ob.GetSymbol(atom.GetAtomicNum()),
                "atomicNum": atom.GetAtomicNum(),
                "x": round(atom.GetX(), 4),
                "y": round(atom.GetY(), 4),
                "z": round(atom.GetZ(), 4),
                "partialCharge": round(atom.GetPartialCharge(), 4),
            })

        bonds_data = []
        for bond in ob.OBMolBondIter(mol):
            bonds_data.append({
                "beginAtom": bond.GetBeginAtomIdx(),
                "endAtom": bond.GetEndAtomIdx(),
                "bondOrder": bond.GetBondOrder(),
                "isAromatic": bond.IsAromatic(),
                "length": round(bond.GetLength(), 4),
            })

        return {
            "smiles": smiles,
            "forceField": force_field,
            "energy": round(energy, 4),
            "energyUnit": "kcal/mol",
            "optimizationSteps": steps,
            "numAtoms": mol.NumAtoms(),
            "numHeavyAtoms": mol.NumHvyAtoms(),
            "numBonds": mol.NumBonds(),
            "atoms": atoms_data,
            "bonds": bonds_data,
            "xyz": xyz,
            "molblock": molblock,
            "pdb": pdb,
        }

    def calculate_partial_charges(self, smiles: str, method: str = "mmff94") -> Dict:
        """Calculate partial charges using various methods."""
        conv = ob.OBConversion()
        conv.SetInFormat("smi")
        mol = ob.OBMol()
        conv.ReadString(mol, smiles)

        builder = ob.OBBuilder()
        builder.Build(mol)
        mol.AddHydrogens()

        charge_methods = {
            "mmff94": ob.OBChargeModel.FindType("mmff94"),
            "gasteiger": ob.OBChargeModel.FindType("gasteiger"),
            "qeq": ob.OBChargeModel.FindType("qeq"),
        }

        results = {}
        for method_name, charge_model in charge_methods.items():
            if charge_model is not None:
                try:
                    charge_model.ComputeCharges(mol)
                    charges = [round(atom.GetPartialCharge(), 4)
                               for atom in ob.OBMolAtomIter(mol)]
                    results[method_name] = {
                        "charges": charges,
                        "sumCharges": round(sum(charges), 4),
                    }
                except Exception:
                    pass

        symbols = [ob.GetSymbol(atom.GetAtomicNum()) for atom in ob.OBMolAtomIter(mol)]

        return {
            "smiles": smiles,
            "atoms": symbols,
            "chargeModels": results,
        }

    def predict_admet(self, smiles: str) -> Dict:
        """OpenBabel-based ADMET/property predictions."""
        conv = ob.OBConversion()
        conv.SetInFormat("smi")
        mol = ob.OBMol()
        conv.ReadString(mol, smiles)

        props = {
            "formula": mol.GetFormula(),
            "exactMass": round(mol.GetExactMass(), 4),
            "numAtoms": mol.NumAtoms(),
            "numBonds": mol.NumBonds(),
            "numRotors": mol.NumRotors(),
            "numRings": mol.GetSSSR().Size() if mol.GetSSSR() else 0,
        }

        # Descriptor predictor
        desc = ob.OBDescriptor.FindType("logP")
        if desc:
            props["logP"] = round(desc.Predict(mol), 3)

        desc_mw = ob.OBDescriptor.FindType("MW")
        if desc_mw:
            props["MW"] = round(desc_mw.Predict(mol), 3)

        desc_tpsa = ob.OBDescriptor.FindType("TPSA")
        if desc_tpsa:
            props["TPSA"] = round(desc_tpsa.Predict(mol), 2)

        return props

    def _optimize_force_field(self, mol: ob.OBMol, ff_name: str = "mmff94",
                               steps: int = 1000) -> None:
        """Internal force field optimization."""
        ff = ob.OBForceField.FindForceField(ff_name)
        if ff is None:
            ff = ob.OBForceField.FindForceField("uff")
        if ff and ff.Setup(mol):
            ff.ConjugateGradients(steps)
            ff.GetCoordinates(mol)

    def get_supported_formats(self) -> Dict:
        """Return all supported file formats."""
        return {
            "input": SUPPORTED_FORMATS,
            "forcFields": FORCE_FIELDS,
        }
