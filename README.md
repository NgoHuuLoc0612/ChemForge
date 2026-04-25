# ChemForge — Molecular Intelligence Platform

A single-page web app for computational chemistry, backed by a Flask REST API. Runs entirely locally — no cloud, no accounts.

## Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Vanilla JS, Bootstrap 5.3, Chart.js 4.4, NGL Viewer |
| Backend | Python 3.11 + Flask |
| Cheminformatics | RDKit, OpenBabel |
| Geometry | ASE (BFGS / L-BFGS / GPMin / FIRE) |
| Quantum | PySCF (HF / DFT / MP2 / TD-DFT) |
| Fingerprints | scikit-fingerprints, RDKit |

## Project Structure

```
files/
├── frontend/
│   └── index.html          # Single-page app
└── backend/
    ├── app.py              # Flask REST API (46 endpoints)
    └── chemistry/
        ├── rdkit_ops.py    # Molecular parsing, properties, fingerprints, scaffolds
        ├── ase_ops.py      # Geometry optimization, MD, vibrational analysis
        ├── pyscf_ops.py    # Quantum chemistry calculations
        ├── fingerprints.py # Extended fingerprint types
        └── openbabel_ops.py# Format conversion, 3D generation
```

## Quick Start

```bash
# 1. Create conda environment (recommended)
conda create -n chem python=3.11 -y
conda activate chem

# 2. Install core dependencies
pip install flask flask-cors rdkit numpy requests scikit-fingerprints

# 3. Install optional heavy dependencies
pip install ase pyscf openbabel-wheel

# 4. Start backend
cd backend
python app.py

# 5. Open frontend
# Navigate to http://localhost:5000 or open frontend/index.html directly
```

The backend uses graceful degradation — modules that fail to import are skipped, and their endpoints return a 503. The frontend still works for features backed by available modules.

## API Endpoints

### Molecule (`/api/molecule/`)

| Endpoint | Description |
|----------|-------------|
| `POST /from-smiles` | Parse SMILES → 2D SVG, properties, InChI |
| `POST /from-name` | IUPAC / common name → SMILES |
| `POST /from-inchi` | InChI → molecule |
| `POST /from-molblock` | MOL/SDF block → molecule |
| `POST /properties` | 30+ RDKit descriptors (MW, LogP, TPSA, …) |
| `POST /drug-likeness` | Lipinski, Veber, Egan, Ghose, Pfizer rules + QED |
| `POST /alerts` | PAINS, Brenk structural alerts |
| `POST /stereochemistry` | Chiral centers, E/Z bonds |
| `POST /generate-3d` | ETKDGv3 / MMFF / UFF 3D coordinates |
| `POST /render-2d` | SVG 2D depiction |
| `POST /fingerprints` | ECFP4/6/8, FCFP4, MACCS, RDKit, AtomPair, Torsion |
| `POST /similarity` | Tanimoto / Dice / Cosine between two SMILES |
| `POST /similarity-matrix` | N×N similarity matrix |
| `POST /virtual-screening` | Screen a library against a query |
| `POST /scaffold` | Murcko scaffold extraction |
| `POST /fragments` | BRICS + RECAP fragmentation |
| `POST /substructure` | SMARTS substructure match |
| `POST /convert` | Single format conversion |
| `POST /all-formats` | SMILES / InChI / MOL / SDF / XYZ / PDB in one call |
| `POST /full-analysis` | All of the above in one call |
| `POST /compare` | Side-by-side property comparison of two molecules |

### ASE Geometry (`/api/ase/`)

| Endpoint | Description |
|----------|-------------|
| `POST /optimize` | Geometry optimization (BFGS / L-BFGS / GPMin / FIRE) |
| `POST /single-point` | Single-point energy with EMT or LJ calculator |
| `POST /vibrations` | Vibrational frequencies + zero-point energy |
| `POST /molecular-dynamics` | NVT Langevin MD trajectory |

### Quantum Chemistry (`/api/quantum/`)

| Endpoint | Description |
|----------|-------------|
| `POST /hf` | Hartree-Fock energy + MO coefficients |
| `POST /dft` | DFT (B3LYP / PBE / M06-2X / …) |
| `POST /mp2` | MP2 correlation energy |
| `POST /tddft` | TD-DFT excited states + UV-Vis spectrum |
| `POST /molecular-orbitals` | MO energies + HOMO-LUMO gap |
| `POST /population` | Mulliken + Löwdin population analysis |

### OpenBabel (`/api/babel/`)

| Endpoint | Description |
|----------|-------------|
| `POST /convert` | Convert between any supported format pair |
| `POST /all-formats` | Generate all major formats at once |
| `POST /optimize-3d` | Force-field 3D optimization (MMFF94 / UFF) |
| `POST /charges` | Partial charges (Gasteiger / MMFF94 / QEq) |

### External Databases (`/api/external/`)

| Endpoint | Description |
|----------|-------------|
| `GET/POST /pubchem/search` | PubChem compound search |
| `GET /pubchem/structure/<cid>` | Fetch structure by CID |
| `GET/POST /chembl/search` | ChEMBL compound search |
| `GET /chembl/bioactivity/<id>` | Bioactivity data |
| `POST /unichem/search` | Cross-database ID lookup |
| `POST /opsin/name-to-smiles` | IUPAC name → SMILES via OPSIN |

### Batch & Utility

| Endpoint | Description |
|----------|-------------|
| `POST /api/batch/properties` | Compute properties for up to 100 molecules |
| `GET /api/health` | Health check |
| `GET /api/status` | Module availability status |

## Known Fixes Applied

| File | Fix |
|------|-----|
| `rdkit_ops.py` | `RECAP` import: `from rdkit.Chem.Recap import RecapDecompose` |
| `rdkit_ops.py` | Morgan fingerprints: replaced deprecated `GetMorganFingerprintAsBitVect` with `MorganGenerator` API |
| `rdkit_ops.py` | `to_sdf()`: removed stray `SDWriter(None)` causing text/binary mode error |
| `ase_ops.py` | `optimize_geometry`: cast `converged` to `bool()` (numpy `bool_` not JSON-serializable) |
| `ase_ops.py` | `_calculate_bond_lengths`: cast atom indices to `int()` (numpy `int64` not JSON-serializable) |
| `index.html` | Removed all ChemDoodle dependencies (CSS, JS, Sketcher card, 3D viewer card, all related JS functions) |
| `index.html` | NGL Viewer: switched from `ngl@2.0.0-dev.37` (unpkg) to `@nglviewer/ngl@2.3.1` (jsdelivr) |
| `index.html` | NGL `setNGL()`: added `autoView()` after changing representation |
