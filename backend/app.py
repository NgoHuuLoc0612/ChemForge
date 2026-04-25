"""
Chemical Formula Builder - Enterprise Backend API
Flask-based REST API server integrating RDKit, OpenBabel, PySCF, ASE,
and scikit-fingerprints for comprehensive chemical informatics.

Author: Enterprise Chemistry Platform
Version: 2.0.0
"""

import os
import sys
import json
import logging
import traceback
import time
from functools import wraps
from typing import Dict, Any, Optional

import numpy as np
import requests
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ─── Logging Setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("chem_api.log", encoding="utf-8"),
    ]
)
logger = logging.getLogger("chem_api")

# ─── Module Imports (graceful degradation) ──────────────────────────────────────
MODULES = {}

try:
    sys.path.insert(0, os.path.dirname(__file__))
    from chemistry.rdkit_ops import RDKitMoleculeProcessor
    MODULES["rdkit"] = RDKitMoleculeProcessor()
    logger.info("✓ RDKit module loaded")
except Exception as e:
    logger.warning(f"✗ RDKit module failed: {e}")
    MODULES["rdkit"] = None

try:
    from chemistry.ase_ops import ASEMoleculeProcessor
    MODULES["ase"] = ASEMoleculeProcessor()
    logger.info("✓ ASE module loaded")
except Exception as e:
    logger.warning(f"✗ ASE module failed: {e}")
    MODULES["ase"] = None

try:
    from chemistry.pyscf_ops import PySCFCalculator
    MODULES["pyscf"] = PySCFCalculator()
    logger.info("✓ PySCF module loaded")
except Exception as e:
    logger.warning(f"✗ PySCF module failed: {e}")
    MODULES["pyscf"] = None

try:
    from chemistry.fingerprints import FingerprintGenerator
    MODULES["fingerprints"] = FingerprintGenerator()
    logger.info("✓ Fingerprints module loaded")
except Exception as e:
    logger.warning(f"✗ Fingerprints module failed: {e}")
    MODULES["fingerprints"] = None

try:
    from chemistry.openbabel_ops import OpenBabelProcessor
    MODULES["openbabel"] = OpenBabelProcessor()
    logger.info("✓ OpenBabel module loaded")
except Exception as e:
    logger.warning(f"✗ OpenBabel module failed: {e}")
    MODULES["openbabel"] = None

# ─── Flask App ──────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="../frontend")
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ─── Decorators ─────────────────────────────────────────────────────────────────

def require_module(module_name: str):
    """Decorator to require a specific chemistry module."""
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            if MODULES.get(module_name) is None:
                return jsonify({
                    "error": f"Module '{module_name}' is not available",
                    "message": f"Please install the required dependency",
                }), 503
            return f(*args, **kwargs)
        return wrapper
    return decorator


def api_endpoint(f):
    """Standard API endpoint wrapper with timing and error handling."""
    @wraps(f)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = f(*args, **kwargs)
            if isinstance(result, tuple):
                response, status_code = result
            else:
                response = result
                status_code = 200

            # Add timing info
            if hasattr(response, 'json'):
                data = response.get_json()
                if isinstance(data, dict):
                    data["_timing_ms"] = round((time.time() - start_time) * 1000, 2)
                    return jsonify(data), status_code
            return response, status_code

        except ValueError as e:
            logger.warning(f"Validation error in {f.__name__}: {e}")
            return jsonify({"error": "Validation Error", "message": str(e)}), 400
        except Exception as e:
            logger.error(f"Error in {f.__name__}: {traceback.format_exc()}")
            return jsonify({"error": type(e).__name__, "message": str(e)}), 500
    return wrapper


def get_smiles_from_request() -> str:
    """Extract SMILES from request body."""
    data = request.get_json(force=True)
    if not data:
        raise ValueError("Request body required")
    smiles = data.get("smiles", "").strip()
    if not smiles:
        raise ValueError("'smiles' field is required")
    return smiles, data


# ─── Health & Status ─────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    """API health check and module status."""
    return jsonify({
        "status": "ok",
        "version": "2.0.0",
        "modules": {
            name: (module is not None)
            for name, module in MODULES.items()
        },
        "endpoints": _list_endpoints(),
    })


@app.route("/api/status", methods=["GET"])
def status():
    """Detailed module status."""
    module_info = {}
    for name, module in MODULES.items():
        if module is not None:
            module_info[name] = {"available": True, "class": type(module).__name__}
        else:
            module_info[name] = {"available": False}
    return jsonify({"modules": module_info})


# ─── Molecule Parsing ─────────────────────────────────────────────────────────────

@app.route("/api/molecule/from-smiles", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def molecule_from_smiles():
    """Parse and validate molecule from SMILES."""
    smiles, data = get_smiles_from_request()
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)
    return jsonify({
        "valid": True,
        "smiles": rdkit.to_smiles(mol),
        "inchi": rdkit.to_inchi(mol),
        "inchiKey": rdkit.to_inchikey(mol),
        "formula": _get_formula(mol),
        "numAtoms": mol.GetNumAtoms(),
        "numBonds": mol.GetNumBonds(),
        "svg2d": rdkit.render_2d_svg(mol, 400, 300),
        "molblock": rdkit.to_molblock(mol),
    })


@app.route("/api/molecule/from-name", methods=["POST"])
@api_endpoint
def molecule_from_name():
    """Resolve chemical name to SMILES via PubChem API."""
    data = request.get_json(force=True)
    name = data.get("name", "").strip()
    if not name:
        raise ValueError("'name' field required")

    # Try PubChem
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{requests.utils.quote(name)}/property/IsomericSMILES,MolecularFormula,MolecularWeight,IUPACName,InChIKey/JSON"
    resp = requests.get(url, timeout=10)
    if resp.status_code != 200:
        raise ValueError(f"Name not found: {name}")

    props = resp.json()["PropertyTable"]["Properties"][0]
    smiles = props.get("IsomericSMILES", "")

    result = {
        "name": name,
        "smiles": smiles,
        "formula": props.get("MolecularFormula"),
        "MW": props.get("MolecularWeight"),
        "iupacName": props.get("IUPACName"),
        "inchiKey": props.get("InChIKey"),
        "pubchemCID": props.get("CID"),
        "source": "PubChem",
    }

    if smiles and MODULES["rdkit"]:
        rdkit = MODULES["rdkit"]
        mol = rdkit.from_smiles(smiles)
        result["svg2d"] = rdkit.render_2d_svg(mol, 400, 300)
        result["molblock"] = rdkit.to_molblock(mol)

    return jsonify(result)


@app.route("/api/molecule/from-inchi", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def molecule_from_inchi():
    """Parse molecule from InChI string."""
    data = request.get_json(force=True)
    inchi = data.get("inchi", "").strip()
    if not inchi:
        raise ValueError("'inchi' field required")
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_inchi(inchi)
    return jsonify({
        "smiles": rdkit.to_smiles(mol),
        "inchi": rdkit.to_inchi(mol),
        "inchiKey": rdkit.to_inchikey(mol),
        "svg2d": rdkit.render_2d_svg(mol, 400, 300),
        "molblock": rdkit.to_molblock(mol),
    })


@app.route("/api/molecule/from-molblock", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def molecule_from_molblock():
    """Parse molecule from MOL/SDF block."""
    data = request.get_json(force=True)
    molblock = data.get("molblock", "")
    if not molblock:
        raise ValueError("'molblock' field required")
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_molblock(molblock)
    return jsonify({
        "smiles": rdkit.to_smiles(mol),
        "inchi": rdkit.to_inchi(mol),
        "svg2d": rdkit.render_2d_svg(mol, 400, 300),
        "numAtoms": mol.GetNumAtoms(),
    })


# ─── Properties ───────────────────────────────────────────────────────────────────

@app.route("/api/molecule/properties", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def molecule_properties():
    """Calculate comprehensive molecular properties."""
    smiles, data = get_smiles_from_request()
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)
    props = rdkit.calculate_full_properties(mol)
    return jsonify(props)


@app.route("/api/molecule/drug-likeness", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def drug_likeness():
    """Check drug-likeness with multiple filter sets."""
    smiles, _ = get_smiles_from_request()
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)
    props = rdkit.calculate_full_properties(mol)
    return jsonify({
        "smiles": smiles,
        "lipinski": props["lipinskiViolations"],
        "veber": props["veberViolations"],
        "egan": props["eganViolations"],
        "ghose": props["ghoseViolations"],
        "pfizerRule375": props["reoViolations"],
        "leadLikeness": props["leadLikeness"],
        "qed": props["qed"],
        "drugLikenessScore": props["drugLikenessScore"],
        "keyProps": {
            "MW": props["avgMW"],
            "logP": props["logP"],
            "HBD": props["hBondDonors"],
            "HBA": props["hBondAcceptors"],
            "TPSA": props["tpsa"],
            "RotBonds": props["numRotatableBonds"],
        },
    })


@app.route("/api/molecule/alerts", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def structural_alerts():
    """Check for PAINS, BRENK, and NIH structural alerts."""
    smiles, _ = get_smiles_from_request()
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)
    return jsonify(rdkit.check_alerts(mol))


@app.route("/api/molecule/stereochemistry", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def stereochemistry():
    """Analyze stereochemistry."""
    smiles, _ = get_smiles_from_request()
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)
    return jsonify(rdkit.analyze_stereochemistry(mol))


# ─── 3D Coordinates & Visualization ──────────────────────────────────────────────

@app.route("/api/molecule/generate-3d", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def generate_3d():
    """Generate 3D coordinates."""
    smiles, data = get_smiles_from_request()
    method = data.get("method", "etkdgv3")
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)
    mol_3d = rdkit.generate_3d_coords(mol, method=method)
    coords = rdkit.get_3d_coordinates(mol_3d)
    coords["pdb"] = rdkit.to_pdb(mol_3d)
    coords["xyz"] = rdkit.to_xyz(mol_3d)
    return jsonify(coords)


@app.route("/api/molecule/render-2d", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def render_2d():
    """Render 2D molecular depiction as SVG."""
    smiles, data = get_smiles_from_request()
    width = data.get("width", 400)
    height = data.get("height", 300)
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)
    svg = rdkit.render_2d_svg(mol, width, height)
    return jsonify({"svg": svg, "format": "svg", "width": width, "height": height})


# ─── Fingerprints ────────────────────────────────────────────────────────────────

@app.route("/api/molecule/fingerprints", methods=["POST"])
@api_endpoint
def molecule_fingerprints():
    """Generate molecular fingerprints."""
    smiles, data = get_smiles_from_request()

    # Use scikit-fingerprints if available, fallback to RDKit
    if MODULES["fingerprints"]:
        fps = MODULES["fingerprints"].generate_all_fingerprints(smiles)
    elif MODULES["rdkit"]:
        mol = MODULES["rdkit"].from_smiles(smiles)
        fps = MODULES["rdkit"].generate_fingerprints(mol)
    else:
        raise RuntimeError("No fingerprint module available")

    return jsonify({"smiles": smiles, "fingerprints": fps})


@app.route("/api/molecule/similarity", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def molecular_similarity():
    """Calculate similarity between two molecules."""
    data = request.get_json(force=True)
    smiles1 = data.get("smiles1", "").strip()
    smiles2 = data.get("smiles2", "").strip()
    fp_type = data.get("fpType", "ecfp4")
    metric = data.get("metric", "tanimoto")

    if not smiles1 or not smiles2:
        raise ValueError("'smiles1' and 'smiles2' required")

    rdkit = MODULES["rdkit"]
    return jsonify(rdkit.calculate_similarity(smiles1, smiles2, metric, fp_type))


@app.route("/api/molecule/similarity-matrix", methods=["POST"])
@api_endpoint
def similarity_matrix():
    """Compute pairwise similarity matrix."""
    data = request.get_json(force=True)
    smiles_list = data.get("smilesList", [])
    fp_type = data.get("fpType", "ecfp4")
    if not smiles_list:
        raise ValueError("'smilesList' required")
    if MODULES["fingerprints"]:
        result = MODULES["fingerprints"].similarity_matrix(smiles_list, fp_type)
    elif MODULES["rdkit"]:
        # Fallback using RDKit
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem
        mols = [Chem.MolFromSmiles(s) for s in smiles_list]
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) for m in mols if m]
        n = len(fps)
        matrix = [[DataStructs.TanimotoSimilarity(fps[i], fps[j]) for j in range(n)]
                  for i in range(n)]
        result = {"matrix": matrix, "labels": smiles_list[:n], "fpType": fp_type, "size": n}
    else:
        raise RuntimeError("No module available")
    return jsonify(result)


@app.route("/api/molecule/virtual-screening", methods=["POST"])
@api_endpoint
def virtual_screening():
    """Virtual screening against a molecule library."""
    data = request.get_json(force=True)
    query = data.get("query", "").strip()
    library = data.get("library", [])
    fp_type = data.get("fpType", "ecfp4")
    threshold = data.get("threshold", 0.3)
    top_n = data.get("topN", 20)

    if not query or not library:
        raise ValueError("'query' and 'library' required")

    if MODULES["fingerprints"]:
        result = MODULES["fingerprints"].virtual_screening(query, library, fp_type, threshold, top_n)
    else:
        raise RuntimeError("Fingerprints module not available")

    return jsonify(result)


# ─── Scaffold & Fragmentation ────────────────────────────────────────────────────

@app.route("/api/molecule/scaffold", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def murcko_scaffold():
    """Extract Murcko scaffold."""
    smiles, _ = get_smiles_from_request()
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)
    return jsonify(rdkit.get_murcko_scaffold(mol))


@app.route("/api/molecule/fragments", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def fragment_molecule():
    """Fragment molecule (BRICS/RECAP)."""
    smiles, _ = get_smiles_from_request()
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)
    return jsonify(rdkit.fragment_molecule(mol))


@app.route("/api/molecule/substructure", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def substructure_search():
    """Substructure matching."""
    data = request.get_json(force=True)
    smiles = data.get("smiles", "").strip()
    query = data.get("query", "").strip()
    if not smiles or not query:
        raise ValueError("'smiles' and 'query' required")
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)
    return jsonify(rdkit.substructure_match(mol, query))


# ─── Format Conversion ────────────────────────────────────────────────────────────

@app.route("/api/molecule/convert", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def convert_format():
    """Convert between chemical formats."""
    data = request.get_json(force=True)
    smiles = data.get("smiles", "").strip()
    output_format = data.get("outputFormat", "molblock")
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)
    mol_3d = rdkit.generate_3d_coords(mol)

    converters = {
        "smiles": lambda: rdkit.to_smiles(mol),
        "inchi": lambda: rdkit.to_inchi(mol),
        "inchikey": lambda: rdkit.to_inchikey(mol),
        "molblock": lambda: rdkit.to_molblock(mol),
        "molblock_v3": lambda: rdkit.to_molblock_v3(mol),
        "xyz": lambda: rdkit.to_xyz(mol_3d),
        "pdb": lambda: rdkit.to_pdb(mol_3d),
        "sdf": lambda: rdkit.to_sdf(mol),
    }

    converter = converters.get(output_format)
    if not converter:
        raise ValueError(f"Unsupported format: {output_format}")

    return jsonify({
        "inputSMILES": smiles,
        "outputFormat": output_format,
        "output": converter(),
    })


@app.route("/api/molecule/all-formats", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def all_formats():
    """Generate all format representations."""
    smiles, _ = get_smiles_from_request()
    rdkit = MODULES["rdkit"]
    mol = rdkit.from_smiles(smiles)

    try:
        mol_3d = rdkit.generate_3d_coords(mol)
        xyz = rdkit.to_xyz(mol_3d)
        pdb = rdkit.to_pdb(mol_3d)
        molblock_3d = rdkit.to_molblock(mol_3d)
    except Exception:
        xyz = pdb = molblock_3d = None

    return jsonify({
        "smiles": rdkit.to_smiles(mol),
        "canonicalSMILES": rdkit.to_smiles(mol, canonical=True),
        "inchi": rdkit.to_inchi(mol),
        "inchiKey": rdkit.to_inchikey(mol),
        "molblock2d": rdkit.to_molblock(mol),
        "molblock3d": molblock_3d,
        "sdf": rdkit.to_sdf(mol),
        "xyz": xyz,
        "pdb": pdb,
    })


# ─── ASE Geometry Optimization ───────────────────────────────────────────────────

@app.route("/api/ase/optimize", methods=["POST"])
@api_endpoint
@require_module("ase")
def ase_optimize():
    """Geometry optimization using ASE."""
    smiles, data = get_smiles_from_request()
    method = data.get("method", "bfgs")
    fmax = data.get("fmax", 0.05)
    steps = data.get("steps", 500)
    calculator = data.get("calculator", "emt")
    ase = MODULES["ase"]
    return jsonify(ase.optimize_geometry(smiles, method, fmax, steps, calculator))


@app.route("/api/ase/single-point", methods=["POST"])
@api_endpoint
@require_module("ase")
def ase_single_point():
    """Single point energy calculation using ASE."""
    smiles, data = get_smiles_from_request()
    calculator = data.get("calculator", "emt")
    ase = MODULES["ase"]
    return jsonify(ase.calculate_single_point_energy(smiles, calculator))


@app.route("/api/ase/vibrations", methods=["POST"])
@api_endpoint
@require_module("ase")
def ase_vibrations():
    """Vibrational frequency analysis using ASE."""
    smiles, data = get_smiles_from_request()
    calculator = data.get("calculator", "emt")
    ase = MODULES["ase"]
    return jsonify(ase.calculate_vibrational_modes(smiles, calculator))


@app.route("/api/ase/molecular-dynamics", methods=["POST"])
@api_endpoint
@require_module("ase")
def ase_md():
    """Short molecular dynamics simulation using ASE."""
    smiles, data = get_smiles_from_request()
    temperature = data.get("temperature", 300.0)
    timestep = data.get("timestep", 1.0)
    steps = data.get("steps", 200)
    calculator = data.get("calculator", "emt")
    ase = MODULES["ase"]
    return jsonify(ase.run_molecular_dynamics(smiles, temperature, timestep, steps, calculator))


# ─── PySCF Quantum Chemistry ─────────────────────────────────────────────────────

@app.route("/api/quantum/hf", methods=["POST"])
@api_endpoint
@require_module("pyscf")
def quantum_hf():
    """Hartree-Fock calculation."""
    smiles, data = get_smiles_from_request()
    basis = data.get("basis", "sto-3g")
    charge = data.get("charge", 0)
    spin = data.get("spin", 0)
    pyscf = MODULES["pyscf"]
    return jsonify(pyscf.run_hf(smiles, basis, charge, spin))


@app.route("/api/quantum/dft", methods=["POST"])
@api_endpoint
@require_module("pyscf")
def quantum_dft():
    """DFT calculation."""
    smiles, data = get_smiles_from_request()
    functional = data.get("functional", "b3lyp")
    basis = data.get("basis", "6-31g*")
    charge = data.get("charge", 0)
    spin = data.get("spin", 0)
    pyscf = MODULES["pyscf"]
    return jsonify(pyscf.run_dft(smiles, functional, basis, charge, spin))


@app.route("/api/quantum/mp2", methods=["POST"])
@api_endpoint
@require_module("pyscf")
def quantum_mp2():
    """MP2 post-HF calculation."""
    smiles, data = get_smiles_from_request()
    basis = data.get("basis", "6-31g*")
    charge = data.get("charge", 0)
    pyscf = MODULES["pyscf"]
    return jsonify(pyscf.run_mp2(smiles, basis, charge))


@app.route("/api/quantum/tddft", methods=["POST"])
@api_endpoint
@require_module("pyscf")
def quantum_tddft():
    """TDDFT excited state calculation."""
    smiles, data = get_smiles_from_request()
    functional = data.get("functional", "b3lyp")
    basis = data.get("basis", "6-31g*")
    nstates = data.get("nstates", 10)
    pyscf = MODULES["pyscf"]
    return jsonify(pyscf.run_tddft(smiles, functional, basis, nstates))


@app.route("/api/quantum/molecular-orbitals", methods=["POST"])
@api_endpoint
@require_module("pyscf")
def quantum_mo():
    """Molecular orbital analysis."""
    smiles, data = get_smiles_from_request()
    basis = data.get("basis", "sto-3g")
    method = data.get("method", "hf")
    charge = data.get("charge", 0)
    pyscf = MODULES["pyscf"]
    return jsonify(pyscf.analyze_molecular_orbitals(smiles, basis, method, charge))


@app.route("/api/quantum/population", methods=["POST"])
@api_endpoint
@require_module("pyscf")
def quantum_population():
    """Population and charge analysis."""
    smiles, data = get_smiles_from_request()
    basis = data.get("basis", "sto-3g")
    method = data.get("method", "b3lyp")
    pyscf = MODULES["pyscf"]
    return jsonify(pyscf.run_population_analysis(smiles, basis, method))


# ─── OpenBabel Format Conversion ─────────────────────────────────────────────────

@app.route("/api/babel/convert", methods=["POST"])
@api_endpoint
def babel_convert():
    """OpenBabel format conversion."""
    data = request.get_json(force=True)
    molecule_str = data.get("molecule", "")
    input_format = data.get("inputFormat", "smiles")
    output_format = data.get("outputFormat", "mol")
    gen3d = data.get("gen3d", False)
    optimize = data.get("optimize", False)

    if MODULES["openbabel"]:
        return jsonify(MODULES["openbabel"].convert_format(
            molecule_str, input_format, output_format, gen3d, optimize))
    elif MODULES["rdkit"]:
        # Fallback to RDKit conversion
        rdkit = MODULES["rdkit"]
        mol = rdkit.from_smiles(molecule_str)
        converters = {
            "mol": rdkit.to_molblock,
            "xyz": rdkit.to_xyz,
            "pdb": rdkit.to_pdb,
            "inchi": rdkit.to_inchi,
            "smiles": rdkit.to_smiles,
        }
        if output_format in converters:
            if output_format in ["xyz", "pdb"]:
                mol_3d = rdkit.generate_3d_coords(mol)
                output = converters[output_format](mol_3d)
            else:
                output = converters[output_format](mol)
            return jsonify({"output": output, "outputFormat": output_format})
        raise ValueError(f"Format {output_format} not supported without OpenBabel")
    else:
        raise RuntimeError("No conversion module available")


@app.route("/api/babel/all-formats", methods=["POST"])
@api_endpoint
@require_module("openbabel")
def babel_all_formats():
    """Generate all format representations via OpenBabel."""
    smiles, _ = get_smiles_from_request()
    return jsonify(MODULES["openbabel"].generate_all_formats(smiles))


@app.route("/api/babel/optimize-3d", methods=["POST"])
@api_endpoint
@require_module("openbabel")
def babel_optimize_3d():
    """OpenBabel 3D optimization."""
    smiles, data = get_smiles_from_request()
    ff = data.get("forceField", "mmff94")
    steps = data.get("steps", 2500)
    return jsonify(MODULES["openbabel"].optimize_3d(smiles, ff, steps))


@app.route("/api/babel/charges", methods=["POST"])
@api_endpoint
@require_module("openbabel")
def babel_charges():
    """Calculate partial charges via OpenBabel."""
    smiles, data = get_smiles_from_request()
    return jsonify(MODULES["openbabel"].calculate_partial_charges(smiles))


# ─── External APIs ────────────────────────────────────────────────────────────────

@app.route("/api/external/pubchem/search", methods=["GET", "POST"])
@api_endpoint
def pubchem_search():
    """Search PubChem by name, CID, or SMILES."""
    if request.method == "POST":
        data = request.get_json(force=True)
        query = data.get("query", "").strip()
        query_type = data.get("queryType", "name")  # name, cid, smiles, inchi
    else:
        query = request.args.get("query", "")
        query_type = request.args.get("type", "name")

    if not query:
        raise ValueError("'query' required")

    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/{query_type}/{requests.utils.quote(query)}/property/IsomericSMILES,MolecularFormula,MolecularWeight,IUPACName,InChIKey,XLogP,TPSA,HBondDonorCount,HBondAcceptorCount,RotatableBondCount,ExactMass,MonoisotopicMass/JSON"
    resp = requests.get(url, timeout=15)

    if resp.status_code != 200:
        raise ValueError(f"PubChem query failed for: {query}")

    props_list = resp.json()["PropertyTable"]["Properties"]

    results = []
    for p in props_list[:10]:
        results.append({
            "cid": p.get("CID"),
            "smiles": p.get("IsomericSMILES"),
            "formula": p.get("MolecularFormula"),
            "MW": p.get("MolecularWeight"),
            "iupacName": p.get("IUPACName"),
            "inchiKey": p.get("InChIKey"),
            "xlogP": p.get("XLogP"),
            "tpsa": p.get("TPSA"),
            "hbd": p.get("HBondDonorCount"),
            "hba": p.get("HBondAcceptorCount"),
            "rotBonds": p.get("RotatableBondCount"),
            "exactMass": p.get("ExactMass"),
        })

    return jsonify({"results": results, "count": len(results), "query": query})


@app.route("/api/external/pubchem/structure/<int:cid>", methods=["GET"])
@api_endpoint
def pubchem_structure(cid: int):
    """Get molecule structure from PubChem CID."""
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/record/JSON"
    resp = requests.get(url, timeout=10)
    if resp.status_code != 200:
        raise ValueError(f"CID {cid} not found")

    data = resp.json()
    compound = data["PC_Compounds"][0]

    return jsonify({
        "cid": cid,
        "atoms": compound.get("atoms", {}),
        "bonds": compound.get("bonds", {}),
        "coords": compound.get("coords", []),
        "props": compound.get("props", []),
    })


@app.route("/api/external/chembl/search", methods=["GET", "POST"])
@api_endpoint
def chembl_search():
    """Search ChEMBL database."""
    if request.method == "POST":
        data = request.get_json(force=True)
        query = data.get("query", "").strip()
        search_type = data.get("searchType", "molecule")
    else:
        query = request.args.get("query", "")
        search_type = request.args.get("type", "molecule")

    if not query:
        raise ValueError("'query' required")

    url = f"https://www.ebi.ac.uk/chembl/api/data/molecule?molecule_synonyms__molecule_synonym__icontains={requests.utils.quote(query)}&format=json&limit=10"
    resp = requests.get(url, timeout=15)
    if resp.status_code != 200:
        raise ValueError(f"ChEMBL query failed")

    chembl_data = resp.json()
    molecules = chembl_data.get("molecules", [])

    results = []
    for mol in molecules[:10]:
        struct = mol.get("molecule_structures", {}) or {}
        props = mol.get("molecule_properties", {}) or {}
        results.append({
            "chemblId": mol.get("molecule_chembl_id"),
            "name": mol.get("pref_name"),
            "smiles": struct.get("canonical_smiles"),
            "inchiKey": struct.get("standard_inchi_key"),
            "MW": props.get("mw_freebase"),
            "logP": props.get("alogp"),
            "hbd": props.get("hbd"),
            "hba": props.get("hba"),
            "tpsa": props.get("psa"),
            "maxPhase": mol.get("max_phase"),
            "moleculeType": mol.get("molecule_type"),
        })

    return jsonify({"results": results, "count": len(results), "query": query})


@app.route("/api/external/chembl/bioactivity/<chembl_id>", methods=["GET"])
@api_endpoint
def chembl_bioactivity(chembl_id: str):
    """Get bioactivity data from ChEMBL."""
    url = f"https://www.ebi.ac.uk/chembl/api/data/activity?molecule_chembl_id={chembl_id}&format=json&limit=20"
    resp = requests.get(url, timeout=15)
    if resp.status_code != 200:
        raise ValueError(f"ChEMBL activity query failed for {chembl_id}")

    data = resp.json()
    activities = data.get("activities", [])

    results = []
    for act in activities[:20]:
        results.append({
            "activityId": act.get("activity_id"),
            "targetChemblId": act.get("target_chembl_id"),
            "targetName": act.get("target_pref_name"),
            "assayType": act.get("assay_type"),
            "standardType": act.get("standard_type"),
            "standardValue": act.get("standard_value"),
            "standardUnits": act.get("standard_units"),
            "pChembl": act.get("pchembl_value"),
        })

    return jsonify({"activities": results, "count": len(results), "chemblId": chembl_id})


@app.route("/api/external/unichem/search", methods=["POST"])
@api_endpoint
def unichem_search():
    """Search UniChem for cross-references."""
    data = request.get_json(force=True)
    inchikey = data.get("inchiKey", "").strip()
    if not inchikey:
        raise ValueError("'inchiKey' required")

    url = f"https://www.ebi.ac.uk/unichem/rest/inchikey/{inchikey}"
    resp = requests.get(url, timeout=10)
    if resp.status_code != 200:
        return jsonify({"results": [], "inchiKey": inchikey})

    return jsonify({
        "results": resp.json(),
        "inchiKey": inchikey,
        "source": "UniChem",
    })


@app.route("/api/external/opsin/name-to-smiles", methods=["POST"])
@api_endpoint
def opsin_name_to_smiles():
    """Convert IUPAC name to SMILES via OPSIN web service."""
    data = request.get_json(force=True)
    name = data.get("name", "").strip()
    if not name:
        raise ValueError("'name' required")

    url = f"https://opsin.ch.cam.ac.uk/opsin/{requests.utils.quote(name)}"
    resp = requests.get(url, timeout=10, headers={"Accept": "chemical/x-daylight-smiles"})
    if resp.status_code != 200:
        raise ValueError(f"OPSIN could not resolve: {name}")

    smiles = resp.text.strip()
    result = {"name": name, "smiles": smiles, "source": "OPSIN"}

    if smiles and MODULES["rdkit"]:
        mol = MODULES["rdkit"].from_smiles(smiles)
        result["svg2d"] = MODULES["rdkit"].render_2d_svg(mol, 400, 300)

    return jsonify(result)


# ─── Full Analysis Pipeline ────────────────────────────────────────────────────────

@app.route("/api/molecule/full-analysis", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def full_analysis():
    """Complete molecular analysis pipeline."""
    smiles, _ = get_smiles_from_request()
    rdkit = MODULES["rdkit"]
    return jsonify(rdkit.full_analysis(smiles))


@app.route("/api/molecule/compare", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def compare_molecules():
    """Side-by-side comparison of two molecules."""
    data = request.get_json(force=True)
    smiles1 = data.get("smiles1", "").strip()
    smiles2 = data.get("smiles2", "").strip()

    if not smiles1 or not smiles2:
        raise ValueError("'smiles1' and 'smiles2' required")

    rdkit = MODULES["rdkit"]
    mol1 = rdkit.from_smiles(smiles1)
    mol2 = rdkit.from_smiles(smiles2)

    props1 = rdkit.calculate_full_properties(mol1)
    props2 = rdkit.calculate_full_properties(mol2)
    sim = rdkit.calculate_similarity(smiles1, smiles2)

    return jsonify({
        "molecule1": {
            "smiles": smiles1,
            "properties": props1,
            "svg2d": rdkit.render_2d_svg(mol1, 350, 250),
        },
        "molecule2": {
            "smiles": smiles2,
            "properties": props2,
            "svg2d": rdkit.render_2d_svg(mol2, 350, 250),
        },
        "similarity": sim,
        "propertyDifferences": _property_diff(props1, props2),
    })


# ─── Batch Operations ─────────────────────────────────────────────────────────────

@app.route("/api/batch/properties", methods=["POST"])
@api_endpoint
@require_module("rdkit")
def batch_properties():
    """Calculate properties for a batch of SMILES."""
    data = request.get_json(force=True)
    smiles_list = data.get("smilesList", [])
    if not smiles_list:
        raise ValueError("'smilesList' required")
    if len(smiles_list) > 100:
        raise ValueError("Maximum 100 molecules per batch")

    rdkit = MODULES["rdkit"]
    results = []
    for smiles in smiles_list:
        try:
            mol = rdkit.from_smiles(smiles)
            props = rdkit.calculate_full_properties(mol)
            results.append({"smiles": smiles, "properties": props, "error": None})
        except Exception as e:
            results.append({"smiles": smiles, "properties": None, "error": str(e)})

    return jsonify({"results": results, "total": len(results)})


# ─── Helpers ───────────────────────────────────────────────────────────────────────

def _get_formula(mol) -> str:
    """Get molecular formula."""
    try:
        from rdkit.Chem import rdMolDescriptors
        return rdMolDescriptors.CalcMolFormula(mol)
    except Exception:
        return ""


def _property_diff(props1: Dict, props2: Dict) -> Dict:
    """Compute numerical differences between property dicts."""
    numeric_props = ["avgMW", "logP", "tpsa", "hBondDonors", "hBondAcceptors",
                     "numRotatableBonds", "numRings", "numAromaticRings", "qed"]
    diffs = {}
    for prop in numeric_props:
        v1 = props1.get(prop)
        v2 = props2.get(prop)
        if v1 is not None and v2 is not None:
            diffs[prop] = {
                "mol1": v1,
                "mol2": v2,
                "delta": round(v2 - v1, 4),
                "percentChange": round((v2 - v1) / max(abs(v1), 1e-10) * 100, 2),
            }
    return diffs


def _list_endpoints() -> list:
    """List all registered API endpoints."""
    endpoints = []
    for rule in app.url_map.iter_rules():
        if rule.rule.startswith("/api"):
            endpoints.append({
                "path": rule.rule,
                "methods": list(rule.methods - {"OPTIONS", "HEAD"}),
            })
    return sorted(endpoints, key=lambda x: x["path"])


# ─── Frontend Serving ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("../frontend", "index.html")


@app.route("/<path:filename>")
def serve_static(filename):
    return send_from_directory("../frontend", filename)


# ─── Main ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("DEBUG", "false").lower() == "true"

    logger.info(f"Starting Chemical Formula Builder API on port {port}")
    logger.info(f"Available modules: {[k for k, v in MODULES.items() if v is not None]}")

    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)
