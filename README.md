# Certified diagnoses for encrypted medical inference

Code and results for the B.Tech project *Evaluating Diagnostic Consistency and Efficiency
in Homomorphically Encrypted Inference* (Department of Computer Science and Engineering, Shiv Nadar
University).

Integer homomorphic encryption (BFV/BGV) computes exactly but only on integers, so a model's inputs
and weights are rounded to fixed point, and rounding can silently change a patient's diagnosis.
This repository implements a per-patient certificate: from its decrypted score and a published
error bound, the client proves that rounding did not change its diagnosis, and patients who cannot
be certified are escalated to higher precision or referred.

The companion repository
[fhe-scheme-comparison](https://github.com/Akshiza/fhe-scheme-comparison) contains the comparison
of CKKS, BGV, BFV and Paillier for encrypted logistic-regression inference and a preliminary
encrypted-training study.

## Contents

| Path | What it is |
|---|---|
| `src/certified/lr.py`, `certify.py` | Fixed-point logistic regression, the error bound, the certificate, certify-or-escalate |
| `src/certified/net.py` | Square-activation networks: training, exact integer simulation, global and per-patient bounds |
| `src/certified/bound_int.py` | The per-patient bound in exact integers, as the server computes it under encryption |
| `src/certified/fhe_net.py` | Encrypted network inference: BFV with CRT plaintext moduli and certificates; CKKS reference |
| `scripts/` | Experiments: `lr_verify.py`, `net_patient.py`, `task_screen.py`, `encrypted_oct.py`, `bfv_modulus_probe.py`, ... |
| `results/` | Saved results (JSON) behind every reported number |

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/); OpenFHE is installed from PyPI
(`openfhe==1.6.1.0.24.4`).

```sh
uv sync
uv run pytest
```

Datasets are public but not included; see [Datasets](#datasets) below.

## Reproducing the main results

```sh
OMP_NUM_THREADS=1 uv run python scripts/lr_verify.py            # certificate on logistic regression (BFV)
uv run python scripts/task_screen.py                            # which medical image tasks benefit from depth
uv run python scripts/task_escalation.py oct_abnormal 28        # trains and caches the OCT networks
OMP_NUM_THREADS=1 uv run python scripts/encrypted_oct.py        # encrypted OCT inference: certified BFV vs CKKS
OMP_NUM_THREADS=1 uv run python scripts/bfv_modulus_probe.py    # plaintext-modulus limits of OpenFHE BFV
```

All reported timings were measured on one thread of an Intel Core Ultra 7 255H (16 logical CPUs,
30 GiB RAM) running Linux Mint 22.3.

## Datasets

All datasets are public research datasets and are not included. Download them into `data/` and
check the SHA-256 values (downloaded 2026-11-28). The image datasets are from MedMNIST v2 (Yang et al.,
*Scientific Data* 10, 41, 2023), 28×28 pixels with official train/validation/test splits.

| File | Dataset | Source | SHA-256 |
|---|---|---|---|
| `Heart_failure_clinical_records_dataset.csv` | Heart Failure Clinical Records (UCI 519) | https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip (saved with a capital H) | `9c73cea7468ff5d517801ec050fe9993da5912fce4b56f296f8df3b38dd75912` |
| `pima-indians-diabetes.csv` | Pima Indians Diabetes | https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv (mirror; the UCI page was withdrawn) | `6bfe5d0f379d17a0e0819b996407e3c09bf80febd4287f2ed212190dfff154af` |
| `processed.cleveland.data` | Heart Disease, Cleveland subset (UCI 45) | https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data | `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8` |
| `wdbc.data` | Breast Cancer Wisconsin (Diagnostic) (UCI 17) | https://archive.ics.uci.edu/dataset/17 | `d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a` |
| `pneumoniamnist.npz` | PneumoniaMNIST: paediatric chest X-rays (Kermany et al., 2018) | https://zenodo.org/records/10519652/files/pneumoniamnist.npz | `e1792d3f03751cb101e99f19a63b3c1941436c988665f47853417b05be250cd8` |
| `breastmnist.npz` | BreastMNIST: breast ultrasound (Al-Dhabyani et al., 2020) | https://zenodo.org/records/10519652/files/breastmnist.npz | `3a22d2a4625e7dd8903f0f59030e81a3d0c222bece2e5e10927456cb50efdec1` |
| `octmnist.npz` | OCTMNIST: retinal OCT (Kermany et al., 2018) | https://zenodo.org/records/10519652/files/octmnist.npz | `2f909b7563c0279881a5d51c85a64833f3d4e42eace52b43ac2f22d15ff24986` |
| `dermamnist.npz` | DermaMNIST: dermatoscopic images (HAM10000) | https://zenodo.org/records/10519652/files/dermamnist.npz | `1a309fec2e33bb6aba88e7d078e5ccbb9736c84a0b415ac197eb3c8fa331e050` |
| `bloodmnist.npz` | BloodMNIST: blood-cell microscopy (Acevedo et al., 2020) | https://zenodo.org/records/10519652/files/bloodmnist.npz | `062023e186f537e26b3c21ea3b2614ddfc475e8a14825dfd20663bbb7e37bddc` |
| `pathmnist.npz` | PathMNIST: colorectal histology (Kather et al., 2019) | https://zenodo.org/records/10519652/files/pathmnist.npz | `81823f52dc622e69db2db4c72f8e8e617938dd6864d3c1f23d4e49724a28ea72` |

Known data issues, handled in preprocessing:

- **Pima:** zeros in glucose, blood pressure, skin thickness, insulin and BMI are missing values,
  not real measurements.
- **Cleveland:** 6 rows contain `?` (in `ca` and `thal`); `cp`, `restecg`, `slope` and `thal` are
  categorical codes.
- No dataset here establishes clinical utility.

## Authors

Akshita Siddamshetty and Samarth Patel, under the supervision of Snehasis Mukherjee.
