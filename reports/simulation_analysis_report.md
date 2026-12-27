# MolSim Intelligence - Simulation Analysis Report

**Generated:** 2026-10-25 10:03:19 UTC

## 1. Dataset Overview

- Number of frames: 98
- Metrics analyzed: RMSD and radius of gyration (Rg)
- Data source: existing `sample_metrics` DuckDB table

## 2. RMSD Statistics

- Mean: 4.3942 angstrom
- Sample standard deviation: 2.0446 angstrom
- Minimum: 0.000001 angstrom
- Maximum: 6.8544 angstrom

## 3. Radius of Gyration Statistics

- Mean: 18.2655 angstrom
- Sample standard deviation: 1.0204 angstrom
- Minimum: 16.6690 angstrom
- Maximum: 19.5916 angstrom

## 4. RMSD-Rg Correlation

- Frames included: 98
- Pearson correlation coefficient: 0.992604

Interpretation: the coefficient describes the strength and direction of the linear association between RMSD and Rg. Correlation alone does not establish causation.

## 5. Statistical Anomaly Screening

- Method: Absolute sample z-score threshold
- Absolute z-score threshold: 2.0
- Frames flagged: 1

| Frame | Time (ps) | RMSD (angstrom) | Rg (angstrom) | RMSD z-score | Rg z-score | Flagged metrics |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 1.000 | 0.000001 | 16.6690 | -2.1492 | -1.5646 | RMSD |

Statistical flags do not prove simulation failure, instability, or physical abnormality.

## 6. Scientific Limitations

- Statistical flags do not prove a simulation error or instability.
- RMSD and Rg alone cannot establish equilibration or stability.
- The current dataset is a software/test sample, not a documented scientific benchmark.
- Interpret these results in the context of the molecular system, simulation protocol, and trajectory quality.

## 7. Reproducibility

- Analysis functions: `src/molsim/tools.py`
- Database: `outputs/molsim.duckdb`
- Anomaly threshold: 2.0 sample standard deviations

