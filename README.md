# 🧬 MolSim-Intelligence

### AI-Powered Agentic Workflow for Computational Chemistry and Molecular Dynamics Analytics

MolSim-Intelligence is an AI-integrated computational chemistry analytics platform that combines **Agentic AI, Large Language Models (LLMs), Machine Learning, and Data Science** to automate molecular dynamics (MD) analysis workflows.

The platform integrates LLM APIs with scientific Python tools, enabling users to interact with simulation data through natural-language queries. Its AI agent can select and execute analytical tools, process scientific data, and generate meaningful interpretations of the results.

The goal is to reduce repetitive manual analysis and build an intelligent, automated scientific data analysis workflow.

---

## 🚀 Key Features

### 1. Agentic AI & LLM Integration
- LLM-powered scientific analysis assistant.
- Google Gemini API integration.
- OpenAI-compatible API support and OpenRouter integration.
- Provider-independent LLM architecture.
- AI agent with function calling and tool-calling capabilities.
- Dynamic tool selection based on natural-language queries.
- Iterative tool execution and result interpretation.
- AI-assisted scientific reporting and explanations.

### 2. Automated Scientific Workflow
- Natural-language interaction with molecular simulation data.
- Automated execution of predefined Python analysis tools.
- Integration between AI reasoning and scientific computation.
- Automated retrieval and interpretation of analytical results.
- Streamlit-based interactive interface.

### 3. Machine Learning & Data Science
- Scikit-learn-based machine learning utilities.
- Feature extraction and engineering from molecular simulation data.
- Statistical analysis and descriptive statistics.
- Correlation analysis using Pearson correlation.
- Statistical anomaly detection using Z-score analysis.
- Data preprocessing and structured dataset generation.
- Analytical workflows for identifying patterns in simulation metrics.

### 4. Computational Chemistry & Molecular Dynamics
- Molecular dynamics trajectory processing using MDAnalysis.
- Structural analysis of molecular systems.
- Root Mean Square Deviation (RMSD).
- Radius of Gyration (Rg).
- Root Mean Square Fluctuation (RMSF).
- Conformational state analysis.
- Residue-level structural analysis.

### 5. Data Engineering & Visualization
- Structured scientific data processing using Pandas.
- Columnar data storage using Apache Parquet and PyArrow.
- Analytical database management using DuckDB.
- Interactive data visualization using Streamlit.
- Automated generation of scientific analysis reports.

---

## 🧠 AI Agent Architecture

The platform follows an LLM-powered tool-calling architecture.

```mermaid
flowchart TD
    A["User Natural Language Query"] --> B["LLM API - Gemini / OpenAI Compatible"]
    B --> C["AI Agent"]
    C --> D["Tool Selection & Function Calling"]
    D --> E["Scientific Python Analysis Tools"]
    E --> F["Data Processing & Computation"]
    F --> G["Results Returned to LLM"]
    G --> H["AI Interpretation & Explanation"]
    H --> I["Streamlit Dashboard / Scientific Report"]
```

**Workflow:**

1. The user submits a scientific query through the application.
2. The LLM processes the query and determines the appropriate analytical tool.
3. The AI agent invokes the selected Python function through tool calling.
4. The scientific tool processes the molecular simulation data.
5. The computed results are returned to the LLM.
6. The LLM generates a natural-language explanation based on the analytical results.
7. Results are presented through the interactive dashboard.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Generative AI | Google Gemini API, LLM Integration |
| AI Architecture | Agentic AI, Function Calling, Tool Calling |
| API Integration | Gemini API, OpenAI-compatible APIs, OpenRouter |
| Machine Learning | Scikit-learn |
| Data Science | Pandas, NumPy, Statistical Analysis |
| Computational Chemistry | MDAnalysis |
| Data Engineering | PyArrow, Apache Parquet |
| Database | DuckDB |
| Visualization | Streamlit |
| Testing | Pytest |
| Development | Git, GitHub, Linux |

---

## 📂 Project Structure

```text
MolSim-Intelligence/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
│
├── src/
│   └── molsim/
│       ├── agent.py
│       ├── llm_provider.py
│       └── tools.py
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
├── tests/
│
├── test_gemini.py
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/pechettisivamanikumar/MolSim-Intelligence.git

cd MolSim-Intelligence
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```powershell
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure API credentials

Create a `.env` file using the provided `.env.example` template.

Add the required API credentials according to the selected LLM provider.

Never upload API keys or the actual `.env` file to GitHub.

### 6. Launch the application

```bash
streamlit run app.py
```

---

## 📊 Sample Analysis Results

The current software test dataset contains 98 frames.

| Analysis Metric | Result |
|---|---:|
| Mean RMSD | 4.3942 Å |
| Mean Radius of Gyration | 18.2655 Å |
| RMSD–Rg Pearson Correlation | 0.992604 |
| Frames Analyzed | 98 |

These values demonstrate the data-processing and statistical analysis workflow. They represent a software test dataset, not a validated scientific benchmark.

---

## 🎯 Project Objective

MolSim-Intelligence aims to bridge the gap between computational chemistry, data science, and artificial intelligence.

By combining LLM-powered agents with scientific computing and analytical tools, the platform explores how repetitive molecular simulation workflows can be automated through intelligent tool execution and AI-assisted interpretation.

Future development focuses on expanding analytical capabilities, improving machine learning integration, and building more advanced AI-driven scientific workflows.

---


**MolSim-Intelligence | Integrating Agentic AI, Machine Learning, Data Science & Computational Chemistry.**