# Force-Direction-Enhanced Machine Learning for U–X–Y Ternary Alloys

This repository contains the **code** supporting the manuscript:

**From Bulk Stability Screening to Surface H₂ Adsorption in Uranium-Rich U–X–Y Ternary Alloys: A First-Principles Study Assisted by Force-Direction-Enhanced Machine Learning**

The corresponding **datasets, MLFF training frames, trained checkpoints, and adsorption data** are archived separately on Zenodo.

## Code and Data Availability

- **Code (GitHub)**: https://github.com/Qinghuai66-s/Force-Direction-Enhanced-Machine-Learning
- **Data archived on Zenodo (v1)**: https://doi.org/10.5281/zenodo.25201051
- Additional data supporting the findings are provided in the Supplementary Material.

## Workflow Overview

1. **Descriptor-based formation-energy prescreening**  
   SOAP descriptors and Bayesian Ridge regression are used to prescreen candidate U–X–Y structures. Scripts are in `dataA/`. Initial CIF structures are archived in the Zenodo data package.

2. **MLFF training with an explicit force-direction loss**  
   An EquiformerV2-based MLFF is trained on Dataset B with an explicit force-direction constraint. Training configurations are in `configs/`. Dataset B and trained checkpoints are archived on Zenodo.

3. **MLFF–ASE/LBFGS structural relaxation**  
   Prescreened U–X–Y candidates are relaxed with the trained MLFF coupled to ASE and the LBFGS optimizer. See `ASE-MLFF/` and `batch_relax_poscar_1.py`.

4. **DFT validation of 100 low-formation-energy structures**  
   The 100 selected low-energy structures are validated by DFT; the data are archived as `100.csv` on Zenodo.

5. **DFT-based surface H₂ adsorption calculations**  
   H₂ adsorption calculations are performed on U–X–Y(110) slabs constructed from DFT-validated low-energy bulk structures; the data are archived as `H2 adsorption.csv` on Zenodo.

## Repository Structure (GitHub – Code)

- `ocpmodels/`: modified OCPModels/EquiformerV2 code, including the force-direction loss implementation.
- `configs/`: MLFF training configuration files.
- `ASE-MLFF/`: ASE relaxation scripts coupled to the trained MLFF.
- `batch_relax_poscar_1.py`: batch relaxation entry script.
- `dataA/`: scripts for descriptor-based prescreening and formation-energy analysis.
- `Python3.9 virtual environment.txt`: recorded Python environment.
- `README.md`: this file.

## Archived Data (Zenodo – Data)

The Zenodo archive (`data.zip`) contains:

- `dataA/initial_structures/`: initial CIF structures for prescreening.
- `dataB/`: MLFF training dataset (Dataset B) including energy–force frames.
- `checkpoints/`: trained MLFF checkpoints.
- `100.csv`: DFT validation data for 100 low-formation-energy structures.
- `H2 adsorption.csv`: H₂ adsorption calculation results.

> Note: Because `data.zip` contains many internal files, Zenodo's online preview may show a warning (`Too many files inside the ZIP file`). Please download the full ZIP archive.

## Environment and Paths

The workflow was developed with Python 3.9. Required packages include PyTorch, OCPModels/EquiformerV2 dependencies, ASE, DScribe, NumPy, pandas, and scikit-learn. See `Python3.9 virtual environment.txt` for details.

Many scripts contain local file paths for Dataset B, checkpoints, and structure folders. After downloading the Zenodo data archive, users should modify these paths to match their local directory structure.
