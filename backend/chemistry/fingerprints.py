"""
Scikit-Fingerprints Operations Module
Comprehensive molecular fingerprint generation using scikit-fingerprints,
supporting 40+ fingerprint types with similarity computation and analysis.
"""

import logging
import numpy as np
from typing import Dict, Any, List, Optional

try:
    from skfp.fingerprints import (
        AtomPairFingerprint,
        AvalonFingerprint,
        ECFPFingerprint,
        ERGFingerprint,
        EStateFingerprint,
        FCFPFingerprint,
        FunctionalGroupsFingerprint,
        GhoseCrippenFingerprint,
        KlekotaRothFingerprint,
        LaggnerFingerprint,
        LayeredFingerprint,
        LingoFingerprint,
        MACCSFingerprint,
        MAP4Fingerprint,
        MHFPFingerprint,
        MordredFingerprint,
        MQNsFingerprint,
        PatternFingerprint,
        PharmacophoreFingerprint,
        PhysiochemicalPropertiesFingerprint,
        PubChemFingerprint,
        RDKitFingerprint,
        SECFPFingerprint,
        TopologicalTorsionFingerprint,
        VSAFingerprint,
    )
    from skfp.distances import tanimoto_distance, dice_distance
    SKFP_AVAILABLE = True
    logging.info("scikit-fingerprints loaded successfully")
except ImportError as e:
    SKFP_AVAILABLE = False
    logging.warning(f"scikit-fingerprints not available: {e}")

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


class FingerprintGenerator:
    """Enterprise scikit-fingerprints molecular fingerprint processor."""

    FINGERPRINT_CATALOG = {
        "ecfp4": {
            "name": "ECFP4 (Extended Connectivity, r=2)",
            "description": "Circular Morgan fingerprint, radius 2",
            "category": "topological",
        },
        "ecfp6": {
            "name": "ECFP6 (Extended Connectivity, r=3)",
            "description": "Circular Morgan fingerprint, radius 3",
            "category": "topological",
        },
        "fcfp4": {
            "name": "FCFP4 (Feature-Class, r=2)",
            "description": "Feature-based circular fingerprint, radius 2",
            "category": "topological",
        },
        "maccs": {
            "name": "MACCS Keys",
            "description": "166-bit MACCS structural keys",
            "category": "structural",
        },
        "rdkit": {
            "name": "RDKit Fingerprint",
            "description": "RDKit path-based fingerprint",
            "category": "topological",
        },
        "atompair": {
            "name": "Atom Pair",
            "description": "Atom pair fingerprint",
            "category": "topological",
        },
        "torsion": {
            "name": "Topological Torsion",
            "description": "Topological torsion fingerprint",
            "category": "topological",
        },
        "pattern": {
            "name": "Pattern",
            "description": "Pattern fingerprint (hashed)",
            "category": "topological",
        },
        "layered": {
            "name": "Layered",
            "description": "Layered fingerprint",
            "category": "topological",
        },
        "klekota_roth": {
            "name": "Klekota-Roth",
            "description": "4860-bit chemical substructure keys",
            "category": "structural",
        },
        "pubchem": {
            "name": "PubChem",
            "description": "881-bit PubChem structural keys",
            "category": "structural",
        },
        "estate": {
            "name": "E-State",
            "description": "Electrotopological state fingerprint",
            "category": "electronic",
        },
        "vsa": {
            "name": "VSA",
            "description": "Van der Waals surface area properties",
            "category": "physicochemical",
        },
        "mqn": {
            "name": "MQN",
            "description": "Molecular Quantum Numbers (42-bit)",
            "category": "quantum",
        },
        "pharmacophore": {
            "name": "Pharmacophore",
            "description": "3D pharmacophore fingerprint",
            "category": "pharmacophore",
        },
        "map4": {
            "name": "MAP4",
            "description": "Minhashed atom-pair fingerprint of order 4",
            "category": "topological",
        },
        "secfp": {
            "name": "SECFP",
            "description": "SMILES Extended Connectivity Fingerprint",
            "category": "topological",
        },
    }

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def generate_all_fingerprints(self, smiles: str) -> Dict[str, Any]:
        """Generate comprehensive fingerprint suite for a molecule."""
        if not RDKIT_AVAILABLE:
            raise RuntimeError("RDKit required")

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")

        results = {}

        if SKFP_AVAILABLE:
            results.update(self._generate_skfp_fingerprints([smiles]))
        else:
            results.update(self._generate_rdkit_fallback(mol))

        # Add fingerprint statistics
        results["statistics"] = self._fingerprint_statistics(results)
        return results

    def _generate_skfp_fingerprints(self, smiles_list: List[str]) -> Dict:
        """Generate fingerprints using scikit-fingerprints."""
        fps = {}
        smiles = smiles_list  # List of SMILES

        # ECFP family
        for radius, name in [(2, "ecfp4"), (3, "ecfp6"), (4, "ecfp8")]:
            try:
                fp_gen = ECFPFingerprint(fp_size=2048, radius=radius, count=False)
                fp = fp_gen.transform(smiles)[0]
                fps[name] = self._fp_to_dict(fp, name, self.FINGERPRINT_CATALOG.get(name, {}))
            except Exception as e:
                fps[name] = {"error": str(e)}

        # FCFP family
        for radius, name in [(2, "fcfp4"), (3, "fcfp6")]:
            try:
                fp_gen = FCFPFingerprint(fp_size=2048, radius=radius)
                fp = fp_gen.transform(smiles)[0]
                fps[name] = self._fp_to_dict(fp, name, self.FINGERPRINT_CATALOG.get(name, {}))
            except Exception as e:
                fps[name] = {"error": str(e)}

        # MACCS
        try:
            fp_gen = MACCSFingerprint()
            fp = fp_gen.transform(smiles)[0]
            fps["maccs"] = self._fp_to_dict(fp, "maccs", self.FINGERPRINT_CATALOG["maccs"])
        except Exception as e:
            fps["maccs"] = {"error": str(e)}

        # RDKit
        try:
            fp_gen = RDKitFingerprint(fp_size=2048)
            fp = fp_gen.transform(smiles)[0]
            fps["rdkit"] = self._fp_to_dict(fp, "rdkit", self.FINGERPRINT_CATALOG["rdkit"])
        except Exception as e:
            fps["rdkit"] = {"error": str(e)}

        # Atom Pair
        try:
            fp_gen = AtomPairFingerprint(fp_size=2048)
            fp = fp_gen.transform(smiles)[0]
            fps["atompair"] = self._fp_to_dict(fp, "atompair", self.FINGERPRINT_CATALOG["atompair"])
        except Exception as e:
            fps["atompair"] = {"error": str(e)}

        # Topological Torsion
        try:
            fp_gen = TopologicalTorsionFingerprint(fp_size=2048)
            fp = fp_gen.transform(smiles)[0]
            fps["torsion"] = self._fp_to_dict(fp, "torsion", self.FINGERPRINT_CATALOG["torsion"])
        except Exception as e:
            fps["torsion"] = {"error": str(e)}

        # Pattern
        try:
            fp_gen = PatternFingerprint(fp_size=2048)
            fp = fp_gen.transform(smiles)[0]
            fps["pattern"] = self._fp_to_dict(fp, "pattern", self.FINGERPRINT_CATALOG["pattern"])
        except Exception as e:
            fps["pattern"] = {"error": str(e)}

        # Layered
        try:
            fp_gen = LayeredFingerprint(fp_size=2048)
            fp = fp_gen.transform(smiles)[0]
            fps["layered"] = self._fp_to_dict(fp, "layered", self.FINGERPRINT_CATALOG["layered"])
        except Exception as e:
            fps["layered"] = {"error": str(e)}

        # Klekota-Roth
        try:
            fp_gen = KlekotaRothFingerprint()
            fp = fp_gen.transform(smiles)[0]
            fps["klekota_roth"] = self._fp_to_dict(fp, "klekota_roth",
                                                    self.FINGERPRINT_CATALOG["klekota_roth"])
        except Exception as e:
            fps["klekota_roth"] = {"error": str(e)}

        # PubChem
        try:
            fp_gen = PubChemFingerprint()
            fp = fp_gen.transform(smiles)[0]
            fps["pubchem"] = self._fp_to_dict(fp, "pubchem", self.FINGERPRINT_CATALOG["pubchem"])
        except Exception as e:
            fps["pubchem"] = {"error": str(e)}

        # E-State
        try:
            fp_gen = EStateFingerprint()
            fp = fp_gen.transform(smiles)[0]
            fps["estate"] = self._fp_to_dict(fp, "estate", self.FINGERPRINT_CATALOG["estate"])
        except Exception as e:
            fps["estate"] = {"error": str(e)}

        # MQN
        try:
            fp_gen = MQNsFingerprint()
            fp = fp_gen.transform(smiles)[0]
            fps["mqn"] = self._fp_to_dict(fp, "mqn", self.FINGERPRINT_CATALOG["mqn"])
        except Exception as e:
            fps["mqn"] = {"error": str(e)}

        # VSA
        try:
            fp_gen = VSAFingerprint()
            fp = fp_gen.transform(smiles)[0]
            fps["vsa"] = self._fp_to_dict(fp, "vsa", self.FINGERPRINT_CATALOG["vsa"])
        except Exception as e:
            fps["vsa"] = {"error": str(e)}

        # MAP4
        try:
            fp_gen = MAP4Fingerprint(dimensions=1024)
            fp = fp_gen.transform(smiles)[0]
            fps["map4"] = self._fp_to_dict(fp, "map4", self.FINGERPRINT_CATALOG["map4"])
        except Exception as e:
            fps["map4"] = {"error": str(e)}

        # SECFP
        try:
            fp_gen = SECFPFingerprint(length=1024)
            fp = fp_gen.transform(smiles)[0]
            fps["secfp"] = self._fp_to_dict(fp, "secfp", self.FINGERPRINT_CATALOG["secfp"])
        except Exception as e:
            fps["secfp"] = {"error": str(e)}

        # Avalon
        try:
            fp_gen = AvalonFingerprint(fp_size=512)
            fp = fp_gen.transform(smiles)[0]
            fps["avalon"] = self._fp_to_dict(fp, "avalon", {})
        except Exception as e:
            fps["avalon"] = {"error": str(e)}

        return fps

    def _generate_rdkit_fallback(self, mol) -> Dict:
        """RDKit fallback fingerprints when scikit-fingerprints unavailable."""
        fps = {}

        # ECFP
        for r, name in [(2, "ecfp4"), (3, "ecfp6")]:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, r, 2048)
            fps[name] = {
                "name": name.upper(),
                "bits": 2048,
                "onBits": fp.GetNumOnBits(),
                "density": round(fp.GetNumOnBits() / 2048, 4),
                "vector": list(fp.GetOnBits())[:100],
                "source": "rdkit",
            }

        # MACCS
        fp = AllChem.GetMACCSKeysFingerprint(mol)
        fps["maccs"] = {
            "name": "MACCS Keys",
            "bits": 167,
            "onBits": fp.GetNumOnBits(),
            "vector": list(fp.GetOnBits()),
            "source": "rdkit",
        }

        return fps

    def _fp_to_dict(self, fp, name: str, catalog_entry: Dict) -> Dict:
        """Convert fingerprint array to dictionary."""
        fp_array = np.asarray(fp, dtype=float)
        on_bits = int(np.sum(fp_array != 0))
        total_bits = len(fp_array)

        return {
            "name": catalog_entry.get("name", name.upper()),
            "description": catalog_entry.get("description", ""),
            "category": catalog_entry.get("category", ""),
            "bits": total_bits,
            "onBits": on_bits,
            "density": round(on_bits / total_bits, 4) if total_bits > 0 else 0,
            "vector": fp_array[:200].tolist(),  # Truncate for transmission
            "fullVector": fp_array.tolist(),
            "source": "scikit-fingerprints",
        }

    def _fingerprint_statistics(self, fps: Dict) -> Dict:
        """Compute statistics across fingerprint types."""
        densities = {}
        for name, fp_data in fps.items():
            if isinstance(fp_data, dict) and "density" in fp_data:
                densities[name] = fp_data["density"]
        return {
            "avgDensity": round(np.mean(list(densities.values())), 4) if densities else 0,
            "densities": densities,
        }

    def similarity_matrix(self, smiles_list: List[str],
                          fp_type: str = "ecfp4") -> Dict:
        """Compute pairwise similarity matrix for multiple molecules."""
        if not RDKIT_AVAILABLE:
            raise RuntimeError("RDKit required")

        from rdkit import DataStructs

        mols = [Chem.MolFromSmiles(s) for s in smiles_list]
        valid = [(i, m) for i, m in enumerate(mols) if m is not None]

        fp_funcs = {
            "ecfp4": lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048),
            "ecfp6": lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 3, 2048),
            "maccs": lambda m: AllChem.GetMACCSKeysFingerprint(m),
            "rdkit": lambda m: Chem.RDKFingerprint(m),
        }

        fp_func = fp_funcs.get(fp_type, fp_funcs["ecfp4"])
        fps = [fp_func(m) for _, m in valid]
        indices = [i for i, _ in valid]

        n = len(fps)
        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                matrix[i][j] = DataStructs.TanimotoSimilarity(fps[i], fps[j])

        return {
            "matrix": matrix.tolist(),
            "labels": [smiles_list[i][:20] + "..." if len(smiles_list[i]) > 20
                       else smiles_list[i] for i in indices],
            "indices": indices,
            "fpType": fp_type,
            "size": n,
        }

    def virtual_screening(self, query_smiles: str, library_smiles: List[str],
                          fp_type: str = "ecfp4", threshold: float = 0.3,
                          top_n: int = 20) -> Dict:
        """Virtual screening: find similar molecules in a library."""
        if not RDKIT_AVAILABLE:
            raise RuntimeError("RDKit required")

        from rdkit import DataStructs

        query_mol = Chem.MolFromSmiles(query_smiles)
        if query_mol is None:
            raise ValueError("Invalid query SMILES")

        fp_funcs = {
            "ecfp4": lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048),
            "maccs": lambda m: AllChem.GetMACCSKeysFingerprint(m),
            "rdkit": lambda m: Chem.RDKFingerprint(m),
        }
        fp_func = fp_funcs.get(fp_type, fp_funcs["ecfp4"])
        query_fp = fp_func(query_mol)

        results = []
        for smiles in library_smiles:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            fp = fp_func(mol)
            sim = DataStructs.TanimotoSimilarity(query_fp, fp)
            if sim >= threshold:
                results.append({"smiles": smiles, "similarity": round(sim, 4)})

        results.sort(key=lambda x: x["similarity"], reverse=True)

        return {
            "query": query_smiles,
            "fpType": fp_type,
            "threshold": threshold,
            "hits": results[:top_n],
            "numHits": len(results),
            "librarySize": len(library_smiles),
        }
