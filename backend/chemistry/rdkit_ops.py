"""
RDKit Operations Module - Enterprise Chemical Informatics
Handles all RDKit-based molecular operations: parsing, property calculation,
fingerprint generation, substructure search, scaffold analysis, and more.
"""

import json
import base64
import logging
from io import BytesIO
from typing import Optional, Dict, List, Any, Tuple

import numpy as np

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import (
        AllChem, Descriptors, Draw, rdMolDescriptors, rdFingerprintGenerator,
        rdMolTransforms, MolFromSmiles, MolToSmiles, MolToInchi, InchiToInchiKey,
        rdchem, Fragments, rdMolAlign, QED
    )
    from rdkit.Chem.Draw import rdMolDraw2D
    from rdkit.Chem.rdMolDescriptors import (
        CalcTPSA, CalcExactMolWt, CalcNumHBD, CalcNumHBA,
        CalcNumRotatableBonds, CalcNumAromaticRings, CalcNumRings,
        CalcNumHeavyAtoms, CalcNumAliphaticRings, CalcFractionCSP3
    )
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.Chem import FilterCatalog
    from rdkit.Chem.FilterCatalog import FilterCatalogParams
    from rdkit.Chem import rdRGroupDecomposition
    from rdkit.Chem import rdMolHash
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem import rdDistGeom
    from rdkit import rdBase
    RDKIT_AVAILABLE = True
    logging.info(f"RDKit {rdBase.rdkitVersion} loaded successfully")
except ImportError as e:
    RDKIT_AVAILABLE = False
    logging.warning(f"RDKit not available: {e}")


class RDKitMoleculeProcessor:
    """Enterprise-grade RDKit molecular processing class."""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        if not RDKIT_AVAILABLE:
            raise RuntimeError("RDKit is not installed. Install via: pip install rdkit")

    # ─── Parsing ────────────────────────────────────────────────────────────────

    def from_smiles(self, smiles: str) -> Optional[Chem.Mol]:
        """Parse molecule from SMILES string with sanitization."""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {smiles}")
            mol = rdMolStandardize.Cleanup(mol)
            return mol
        except Exception as e:
            self.logger.error(f"SMILES parse error: {e}")
            raise

    def from_inchi(self, inchi: str) -> Optional[Chem.Mol]:
        """Parse molecule from InChI string."""
        try:
            mol = Chem.inchi.MolFromInchi(inchi)
            if mol is None:
                raise ValueError(f"Invalid InChI: {inchi}")
            return mol
        except Exception as e:
            self.logger.error(f"InChI parse error: {e}")
            raise

    def from_molblock(self, molblock: str) -> Optional[Chem.Mol]:
        """Parse molecule from MOL/SDF block."""
        try:
            mol = Chem.MolFromMolBlock(molblock, removeHs=False)
            if mol is None:
                raise ValueError("Invalid MOL block")
            return mol
        except Exception as e:
            self.logger.error(f"MOL block parse error: {e}")
            raise

    # ─── Export / Conversion ────────────────────────────────────────────────────

    def to_smiles(self, mol: Chem.Mol, canonical: bool = True) -> str:
        """Convert molecule to SMILES."""
        return Chem.MolToSmiles(mol, canonical=canonical)

    def to_inchi(self, mol: Chem.Mol) -> str:
        """Convert molecule to InChI."""
        return Chem.MolToInchi(mol) or ""

    def to_inchikey(self, mol: Chem.Mol) -> str:
        """Convert molecule to InChIKey."""
        inchi = self.to_inchi(mol)
        if inchi:
            return Chem.InchiToInchiKey(inchi) or ""
        return ""

    def to_molblock(self, mol: Chem.Mol) -> str:
        """Convert molecule to MOL block (V2000)."""
        return Chem.MolToMolBlock(mol)

    def to_molblock_v3(self, mol: Chem.Mol) -> str:
        """Convert molecule to MOL block (V3000)."""
        return Chem.MolToV3KMolBlock(mol)

    def to_xyz(self, mol: Chem.Mol) -> str:
        """Convert molecule to XYZ format."""
        mol_h = Chem.AddHs(mol)
        if not mol_h.GetNumConformers():
            AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
            AllChem.MMFFOptimizeMolecule(mol_h)
        conf = mol_h.GetConformer()
        lines = [str(mol_h.GetNumAtoms()), Chem.MolToSmiles(mol)]
        for atom in mol_h.GetAtoms():
            pos = conf.GetAtomPosition(atom.GetIdx())
            lines.append(f"{atom.GetSymbol():<3} {pos.x:12.6f} {pos.y:12.6f} {pos.z:12.6f}")
        return "\n".join(lines)

    def to_pdb(self, mol: Chem.Mol) -> str:
        """Convert molecule to PDB format."""
        mol_h = Chem.AddHs(mol)
        if not mol_h.GetNumConformers():
            AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
            AllChem.MMFFOptimizeMolecule(mol_h)
        return Chem.MolToPDBBlock(mol_h) or ""

    def to_sdf(self, mol: Chem.Mol) -> str:
        """Convert molecule to SDF format."""
        from io import StringIO
        sio = StringIO()
        w = Chem.SDWriter(sio)
        w.write(mol)
        w.close()
        return sio.getvalue()

    # ─── 2D Depiction ───────────────────────────────────────────────────────────

    def render_2d_svg(self, mol: Chem.Mol, width: int = 400, height: int = 300,
                      highlight_atoms: List[int] = None, highlight_bonds: List[int] = None) -> str:
        """Generate high-quality 2D SVG depiction."""
        AllChem.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        drawer.drawOptions().addStereoAnnotation = True
        drawer.drawOptions().addAtomIndices = False
        drawer.drawOptions().bondLineWidth = 1.5
        drawer.drawOptions().padding = 0.1

        if highlight_atoms or highlight_bonds:
            drawer.DrawMolecule(
                mol,
                highlightAtoms=highlight_atoms or [],
                highlightBonds=highlight_bonds or []
            )
        else:
            drawer.DrawMolecule(mol)

        drawer.FinishDrawing()
        return drawer.GetDrawingText()

    def render_2d_png_b64(self, mol: Chem.Mol, width: int = 400, height: int = 300) -> str:
        """Generate 2D PNG image as base64 string."""
        AllChem.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
        drawer.drawOptions().addStereoAnnotation = True
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        png = drawer.GetDrawingText()
        return base64.b64encode(png).decode("utf-8")

    # ─── 3D Coordinates ─────────────────────────────────────────────────────────

    def generate_3d_coords(self, mol: Chem.Mol, method: str = "etkdg") -> Chem.Mol:
        """
        Generate 3D coordinates using specified method.
        Methods: etkdg, etkdgv3, mmff, uff, random
        """
        mol = Chem.AddHs(mol)
        params_map = {
            "etkdg": AllChem.ETKDGv2(),
            "etkdgv3": AllChem.ETKDGv3(),
        }
        params = params_map.get(method.lower(), AllChem.ETKDGv3())
        params.randomSeed = 42
        result = AllChem.EmbedMolecule(mol, params)
        if result == -1:
            raise RuntimeError("3D embedding failed")

        if method in ("mmff",):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        elif method in ("uff",):
            AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
        else:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)

        return mol

    def get_3d_coordinates(self, mol: Chem.Mol) -> Dict:
        """Extract 3D coordinates and bond information for rendering."""
        if not mol.GetNumConformers():
            mol = self.generate_3d_coords(mol)

        conf = mol.GetConformer()
        atoms = []
        for atom in mol.GetAtoms():
            pos = conf.GetAtomPosition(atom.GetIdx())
            atoms.append({
                "idx": atom.GetIdx(),
                "symbol": atom.GetSymbol(),
                "atomicNum": atom.GetAtomicNum(),
                "x": round(float(pos.x), 4),
                "y": round(float(pos.y), 4),
                "z": round(float(pos.z), 4),
                "charge": atom.GetFormalCharge(),
                "isAromatic": atom.GetIsAromatic(),
                "hybridization": str(atom.GetHybridization()),
                "numHs": atom.GetTotalNumHs(),
            })

        bonds = []
        for bond in mol.GetBonds():
            bonds.append({
                "beginAtom": bond.GetBeginAtomIdx(),
                "endAtom": bond.GetEndAtomIdx(),
                "bondType": str(bond.GetBondType()),
                "bondTypeVal": bond.GetBondTypeAsDouble(),
                "isAromatic": bond.GetIsAromatic(),
                "isConjugated": bond.GetIsConjugated(),
                "stereo": str(bond.GetStereo()),
            })

        return {
            "atoms": atoms,
            "bonds": bonds,
            "molblock": self.to_molblock(mol),
            "numAtoms": mol.GetNumAtoms(),
            "numBonds": mol.GetNumBonds(),
        }

    # ─── Molecular Properties ───────────────────────────────────────────────────

    def calculate_full_properties(self, mol: Chem.Mol) -> Dict[str, Any]:
        """Calculate comprehensive molecular properties."""
        mol_noH = Chem.RemoveHs(mol)

        # Basic properties
        formula = rdMolDescriptors.CalcMolFormula(mol_noH)
        mw = Descriptors.ExactMolWt(mol_noH)
        avg_mw = Descriptors.MolWt(mol_noH)

        # RDKit physicochemical
        props = {
            # Identification
            "smiles": self.to_smiles(mol_noH),
            "inchi": self.to_inchi(mol_noH),
            "inchiKey": self.to_inchikey(mol_noH),
            "formula": formula,

            # Mass
            "exactMW": round(mw, 4),
            "avgMW": round(avg_mw, 4),

            # Lipinski properties
            "logP": round(Descriptors.MolLogP(mol_noH), 3),
            "hBondDonors": CalcNumHBD(mol_noH),
            "hBondAcceptors": CalcNumHBA(mol_noH),
            "tpsa": round(CalcTPSA(mol_noH), 2),

            # Structural
            "numHeavyAtoms": CalcNumHeavyAtoms(mol_noH),
            "numAtoms": mol_noH.GetNumAtoms(),
            "numBonds": mol_noH.GetNumBonds(),
            "numRotatableBonds": CalcNumRotatableBonds(mol_noH),
            "numRings": CalcNumRings(mol_noH),
            "numAromaticRings": CalcNumAromaticRings(mol_noH),
            "numAliphaticRings": CalcNumAliphaticRings(mol_noH),
            "fractionCSP3": round(CalcFractionCSP3(mol_noH), 3),
            "numStereocenters": len(Chem.FindMolChiralCenters(mol_noH, includeUnassigned=True)),

            # Electronic
            "numRadicalElectrons": sum(a.GetNumRadicalElectrons() for a in mol_noH.GetAtoms()),
            "formalCharge": Chem.GetFormalCharge(mol_noH),

            # RDKit full descriptor set (selected)
            "molRefractivity": round(Descriptors.MolMR(mol_noH), 3),
            "labuteASA": round(Descriptors.LabuteASA(mol_noH), 3),
            "balabanj": round(Descriptors.BalabanJ(mol_noH), 4) if mol_noH.GetNumAtoms() > 1 else 0,
            "bertzCT": round(Descriptors.BertzCT(mol_noH), 3),
            "hallKierAlpha": round(Descriptors.HallKierAlpha(mol_noH), 4),
            "ipc": round(Descriptors.Ipc(mol_noH), 4),
            "kappa1": round(Descriptors.Kappa1(mol_noH), 4),
            "kappa2": round(Descriptors.Kappa2(mol_noH), 4),
            "kappa3": round(Descriptors.Kappa3(mol_noH), 4),

            # Fragment counts
            "numAmideBonds": rdMolDescriptors.CalcNumAmideBonds(mol_noH),
            "numBridgeheadAtoms": rdMolDescriptors.CalcNumBridgeheadAtoms(mol_noH),
            "numSpiroAtoms": rdMolDescriptors.CalcNumSpiroAtoms(mol_noH),

            # ADMET predictors
            "qed": round(QED.qed(mol_noH), 4),
        }

        # Drug-likeness filters
        props["lipinskiViolations"] = self._lipinski_violations(props)
        props["veberViolations"] = self._veber_violations(props)
        props["eganViolations"] = self._egan_violations(props)
        props["ghoseViolations"] = self._ghose_violations(mol_noH, props)
        props["reoViolations"] = self._reo_violations(props)
        props["leadLikeness"] = self._lead_likeness(props)
        props["drugLikenessScore"] = self._drug_likeness_composite(props)

        # Elemental composition
        props["elementalComposition"] = self._elemental_composition(mol_noH)

        # Atom type counts
        props["atomCounts"] = self._atom_counts(mol_noH)

        return props

    def _lipinski_violations(self, props: Dict) -> Dict:
        """Lipinski Rule of Five assessment."""
        violations = []
        if props["avgMW"] > 500: violations.append("MW > 500")
        if props["logP"] > 5: violations.append("LogP > 5")
        if props["hBondDonors"] > 5: violations.append("HBD > 5")
        if props["hBondAcceptors"] > 10: violations.append("HBA > 10")
        return {"count": len(violations), "violations": violations, "pass": len(violations) <= 1}

    def _veber_violations(self, props: Dict) -> Dict:
        """Veber rules for oral bioavailability."""
        violations = []
        if props["numRotatableBonds"] > 10: violations.append("RotBonds > 10")
        if props["tpsa"] > 140: violations.append("TPSA > 140")
        return {"count": len(violations), "violations": violations, "pass": len(violations) == 0}

    def _egan_violations(self, props: Dict) -> Dict:
        """Egan rules for absorption."""
        violations = []
        if props["tpsa"] > 131.6: violations.append("TPSA > 131.6")
        if props["logP"] < -1 or props["logP"] > 5.88: violations.append("LogP out of [-1, 5.88]")
        return {"count": len(violations), "violations": violations, "pass": len(violations) == 0}

    def _ghose_violations(self, mol: Chem.Mol, props: Dict) -> Dict:
        """Ghose filter."""
        violations = []
        if props["avgMW"] < 160 or props["avgMW"] > 480: violations.append("MW not in [160, 480]")
        if props["logP"] < -0.4 or props["logP"] > 5.6: violations.append("LogP not in [-0.4, 5.6]")
        if props["numHeavyAtoms"] < 20 or props["numHeavyAtoms"] > 70: violations.append("HeavyAtoms not in [20, 70]")
        mr = Descriptors.MolMR(mol)
        if mr < 40 or mr > 130: violations.append("MR not in [40, 130]")
        return {"count": len(violations), "violations": violations, "pass": len(violations) == 0}

    def _reo_violations(self, props: Dict) -> Dict:
        """Pfizer 3/75 rule (REO)."""
        violations = []
        if props["logP"] > 3: violations.append("LogP > 3")
        if props["tpsa"] < 75: violations.append("TPSA < 75")
        return {"count": len(violations), "violations": violations, "pass": len(violations) == 0}

    def _lead_likeness(self, props: Dict) -> Dict:
        """Lead-likeness criteria."""
        violations = []
        if props["avgMW"] > 350: violations.append("MW > 350")
        if props["logP"] > 3.5: violations.append("LogP > 3.5")
        if props["numRotatableBonds"] > 7: violations.append("RotBonds > 7")
        if props["numRings"] > 4: violations.append("Rings > 4")
        return {"count": len(violations), "violations": violations, "pass": len(violations) <= 0}

    def _drug_likeness_composite(self, props: Dict) -> float:
        """Composite drug-likeness score (0-1)."""
        score = props.get("qed", 0.5)
        lip = props["lipinskiViolations"]["count"]
        score -= lip * 0.1
        return round(max(0.0, min(1.0, score)), 3)

    def _elemental_composition(self, mol: Chem.Mol) -> Dict[str, float]:
        """Calculate weight percent elemental composition."""
        atom_weights = {}
        total_weight = 0.0
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            weight = atom.GetMass()
            atom_weights[symbol] = atom_weights.get(symbol, 0) + weight
            total_weight += weight
        return {k: round(v / total_weight * 100, 2) for k, v in sorted(atom_weights.items())}

    def _atom_counts(self, mol: Chem.Mol) -> Dict[str, int]:
        """Count atoms by element."""
        counts = {}
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            counts[sym] = counts.get(sym, 0) + 1
        return dict(sorted(counts.items()))

    # ─── Fingerprints ───────────────────────────────────────────────────────────

    def generate_fingerprints(self, mol: Chem.Mol) -> Dict[str, Any]:
        """Generate multiple molecular fingerprint types."""
        mol = Chem.RemoveHs(mol)
        fps = {}

        # Morgan / ECFP
        for radius, name in [(2, "ecfp4"), (3, "ecfp6"), (4, "ecfp8")]:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=2048)
            fps[name] = {
                "bits": fp.GetNumBits(),
                "onBits": fp.GetNumOnBits(),
                "vector": list(fp.GetOnBits()),
                "hex": fp.ToBitString(),
            }

        # FCFP (feature-based Morgan)
        fp_fcfp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, useFeatures=True)
        fps["fcfp4"] = {
            "bits": fp_fcfp.GetNumBits(),
            "onBits": fp_fcfp.GetNumOnBits(),
            "vector": list(fp_fcfp.GetOnBits()),
        }

        # RDKit fingerprint
        fp_rdkit = Chem.RDKFingerprint(mol, fpSize=2048)
        fps["rdkit"] = {
            "bits": fp_rdkit.GetNumBits(),
            "onBits": fp_rdkit.GetNumOnBits(),
            "vector": list(fp_rdkit.GetOnBits()),
        }

        # MACCS Keys (166 bits)
        fp_maccs = AllChem.GetMACCSKeysFingerprint(mol)
        fps["maccs"] = {
            "bits": fp_maccs.GetNumBits(),
            "onBits": fp_maccs.GetNumOnBits(),
            "vector": list(fp_maccs.GetOnBits()),
        }

        # Topological torsion
        fp_tt = rdMolDescriptors.GetTopologicalTorsionFingerprint(mol)
        fps["topologicalTorsion"] = {
            "type": "count",
            "nonZeroCount": len(list(fp_tt.GetNonzeroElements())),
        }

        # Atom pairs
        fp_ap = rdMolDescriptors.GetAtomPairFingerprint(mol)
        fps["atomPairs"] = {
            "type": "count",
            "nonZeroCount": len(list(fp_ap.GetNonzeroElements())),
        }

        # Avalon (if available)
        try:
            from rdkit.Avalon import pyAvalonTools
            fp_av = pyAvalonTools.GetAvalonFP(mol)
            fps["avalon"] = {
                "bits": fp_av.GetNumBits(),
                "onBits": fp_av.GetNumOnBits(),
            }
        except ImportError:
            pass

        return fps

    def calculate_similarity(self, smiles1: str, smiles2: str,
                              metric: str = "tanimoto", fp_type: str = "ecfp4") -> Dict:
        """Calculate molecular similarity between two structures."""
        mol1 = self.from_smiles(smiles1)
        mol2 = self.from_smiles(smiles2)

        fp_funcs = {
            "ecfp4": lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048),
            "ecfp6": lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 3, 2048),
            "rdkit": lambda m: Chem.RDKFingerprint(m),
            "maccs": lambda m: AllChem.GetMACCSKeysFingerprint(m),
        }

        fp_func = fp_funcs.get(fp_type, fp_funcs["ecfp4"])
        fp1 = fp_func(mol1)
        fp2 = fp_func(mol2)

        metrics = {
            "tanimoto": DataStructs.TanimotoSimilarity,
            "dice": DataStructs.DiceSimilarity,
            "cosine": DataStructs.CosineSimilarity,
            "sokal": DataStructs.SokalSimilarity,
            "russel": DataStructs.RusselSimilarity,
            "kulczynski": DataStructs.KulczynskiSimilarity,
            "mcconnaughey": DataStructs.McConnaugheySimilarity,
        }

        results = {}
        for metric_name, metric_func in metrics.items():
            try:
                results[metric_name] = round(metric_func(fp1, fp2), 4)
            except Exception:
                results[metric_name] = None

        return {
            "similarity": results,
            "primary": results.get(metric, results.get("tanimoto")),
            "fpType": fp_type,
            "smiles1": smiles1,
            "smiles2": smiles2,
        }

    # ─── Scaffold & Fragmentation ────────────────────────────────────────────────

    def get_murcko_scaffold(self, mol: Chem.Mol) -> Dict:
        """Extract Murcko scaffold."""
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        generic = MurckoScaffold.MakeScaffoldGeneric(scaffold)
        return {
            "scaffoldSMILES": Chem.MolToSmiles(scaffold),
            "genericScaffoldSMILES": Chem.MolToSmiles(generic),
            "scaffoldSVG": self.render_2d_svg(scaffold, 300, 200),
        }

    def fragment_molecule(self, mol: Chem.Mol) -> Dict:
        """Fragment molecule using BRICS and RECAP decomposition."""
        from rdkit.Chem import BRICS, RECAP

        # BRICS
        brics_frags = list(BRICS.BRICSDecompose(mol))

        # RECAP
        try:
            recap_result = RECAP.RecapDecompose(mol)
            recap_leaves = list(recap_result.GetLeaves().keys())
        except Exception:
            recap_leaves = []

        return {
            "bricsFragments": brics_frags[:20],
            "recapFragments": recap_leaves[:20],
            "numBricsFrags": len(brics_frags),
            "numRecapFrags": len(recap_leaves),
        }

    # ─── Substructure Search ─────────────────────────────────────────────────────

    def substructure_match(self, mol: Chem.Mol, query_smiles: str) -> Dict:
        """Perform substructure matching."""
        query = Chem.MolFromSmarts(query_smiles)
        if query is None:
            query = Chem.MolFromSmiles(query_smiles)
        if query is None:
            raise ValueError(f"Invalid SMARTS/SMILES pattern: {query_smiles}")

        matches = mol.GetSubstructMatches(query)
        all_match_atoms = []
        for match in matches:
            all_match_atoms.extend(match)
        all_match_atoms = list(set(all_match_atoms))

        # Highlight image
        highlight_svg = ""
        if matches:
            svg = self.render_2d_svg(mol, 400, 300,
                                     highlight_atoms=list(matches[0]) if matches else [])
            highlight_svg = svg

        return {
            "matches": [list(m) for m in matches],
            "numMatches": len(matches),
            "matchAtoms": all_match_atoms,
            "highlightedSVG": highlight_svg,
            "hasMatch": len(matches) > 0,
        }

    # ─── PAINS & Alerts ─────────────────────────────────────────────────────────

    def check_alerts(self, mol: Chem.Mol) -> Dict:
        """Check for PAINS and structural alerts."""
        results = {}

        # PAINS
        params_pains = FilterCatalogParams()
        params_pains.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
        catalog_pains = FilterCatalog.FilterCatalog(params_pains)
        pains_entries = list(catalog_pains.GetMatches(mol))

        # BRENK
        params_brenk = FilterCatalogParams()
        params_brenk.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
        catalog_brenk = FilterCatalog.FilterCatalog(params_brenk)
        brenk_entries = list(catalog_brenk.GetMatches(mol))

        # NIH
        params_nih = FilterCatalogParams()
        params_nih.AddCatalog(FilterCatalogParams.FilterCatalogs.NIH)
        catalog_nih = FilterCatalog.FilterCatalog(params_nih)
        nih_entries = list(catalog_nih.GetMatches(mol))

        results["pains"] = {
            "hits": [e.GetDescription() for e in pains_entries],
            "count": len(pains_entries),
            "pass": len(pains_entries) == 0,
        }
        results["brenk"] = {
            "hits": [e.GetDescription() for e in brenk_entries],
            "count": len(brenk_entries),
            "pass": len(brenk_entries) == 0,
        }
        results["nih"] = {
            "hits": [e.GetDescription() for e in nih_entries],
            "count": len(nih_entries),
            "pass": len(nih_entries) == 0,
        }

        return results

    # ─── Stereochemistry ────────────────────────────────────────────────────────

    def analyze_stereochemistry(self, mol: Chem.Mol) -> Dict:
        """Analyze stereochemistry of molecule."""
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)

        chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
        double_bond_stereo = []
        for bond in mol.GetBonds():
            if bond.GetStereo() != Chem.BondStereo.STEREONONE:
                double_bond_stereo.append({
                    "bondIdx": bond.GetIdx(),
                    "stereo": str(bond.GetStereo()),
                    "atoms": [bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()],
                })

        return {
            "chiralCenters": [{"atomIdx": c[0], "chirality": c[1]} for c in chiral_centers],
            "numChiralCenters": len(chiral_centers),
            "doubleBondStereo": double_bond_stereo,
            "numStereoIsomers": 2 ** len(chiral_centers) if chiral_centers else 1,
            "hasStereo": len(chiral_centers) > 0 or len(double_bond_stereo) > 0,
        }

    # ─── Full Analysis Pipeline ─────────────────────────────────────────────────

    def full_analysis(self, smiles: str) -> Dict:
        """Run complete molecular analysis pipeline."""
        mol = self.from_smiles(smiles)
        mol_3d = self.generate_3d_coords(Chem.Mol(mol))

        return {
            "properties": self.calculate_full_properties(mol),
            "fingerprints": self.generate_fingerprints(mol),
            "scaffold": self.get_murcko_scaffold(mol),
            "fragments": self.fragment_molecule(mol),
            "stereochemistry": self.analyze_stereochemistry(mol),
            "alerts": self.check_alerts(mol),
            "coordinates3d": self.get_3d_coordinates(mol_3d),
            "svg2d": self.render_2d_svg(mol, 400, 300),
            "molblock": self.to_molblock(mol_3d),
            "formats": {
                "smiles": self.to_smiles(mol),
                "inchi": self.to_inchi(mol),
                "inchiKey": self.to_inchikey(mol),
                "molblock": self.to_molblock(mol),
            }
        }
