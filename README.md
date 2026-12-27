# MolSim-Intelligence

**AI-Powered Automated Workflow for Computational Chemistry and Molecular Dynamics Analytics**

MolSim-Intelligence is an AI-integrated computational chemistry analytics platform designed to simplify and automate molecular dynamics (MD) data processing, analysis, visualization, and scientific reporting.

The project combines molecular simulation analysis tools with data engineering, machine learning, and Gemini-powered AI integration to make computational chemistry workflows more efficient and accessible.

## Key Features

- **Molecular Dynamics Analysis:** Process and analyze molecular dynamics simulation data using MDAnalysis.
- **Structural Analysis:** Extract structural features and calculate metrics such as RMSD, radius of gyration (Rg), and RMSF.
- **Data Processing:** Organize and process scientific data using Pandas, PyArrow, and DuckDB.
- **Statistical Analysis:** Perform correlation analysis, statistical summaries, and anomaly screening.
- **Interactive Dashboard:** Visualize molecular simulation metrics and analysis results using Streamlit.
- **AI Integration:** Integrate Google Gemini with tool-calling capabilities to assist with computational chemistry workflows and analysis.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Molecular Analysis | MDAnalysis |
| Data Processing | Pandas, PyArrow |
| Database | DuckDB |
| Machine Learning | Scikit-learn |
| Dashboard | Streamlit |
| AI Integration | Google Gemini API |
| Testing | Pytest |

## Project Structure

```text
MolSim-Intelligence/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
│
├── data/
│   └── processed/
│       ├── conformational_states.csv
│       ├── residue_rmsf.csv
│       ├── sample_manifest.json
│       ├── sample_metrics.csv
│       ├── sample_metrics.parquet
│       └── structural_frame_features.csv
│
├── outputs/
│
├── reports/
│   └── simulation_analysis_report.md
│
├── src/
│   └── molsim/
│
├── tests/
│
└── test_gemini.py
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/pechettisivamanikumar/MolSim-Intelligence.git
cd MolSim-Intelligence
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment**

Windows:

```bash
.venv\Scripts\activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

## Environment Configuration

Create a `.env` file in the project root and configure your Gemini API key using the variable specified in `.env.example`.

Never upload your actual API key or `.env` file to GitHub.

## Run the Application

```bash
streamlit run app.py
```

## Sample Analysis Results

The current 98-frame software test dataset produced the following results:

| Metric | Result |
|---|---:|
| Mean RMSD | 4.3942 Å |
| Mean Radius of Gyration | 18.2655 Å |
| RMSD–Rg Correlation | 0.992604 |
| Frames Analyzed | 98 |

*Note: These are software/test sample results, not a validated scientific benchmark.*

## Project Objective

The long-term objective of MolSim-Intelligence is to develop an intelligent computational chemistry platform that reduces repetitive manual analysis, streamlines molecular dynamics workflows, and integrates AI-assisted scientific data interpretation.



*MolSim-Intelligence – Bridging Molecular Simulations, Data Science, and Artificial Intelligence.*