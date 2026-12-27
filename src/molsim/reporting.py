"""
reporting.py – Reproducible Markdown and HTML scientific reports.

Generates complete reports containing:
  - Research question
  - Input file metadata
  - Analysis parameters
  - Results (with units)
  - Figures (linked)
  - Limitations
  - Software versions

Reports use only actual analysis output.  No fabricated data.
"""

from __future__ import annotations

import platform
import sys
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"


# ---------------------------------------------------------------------------
# Software versions snapshot
# ---------------------------------------------------------------------------

def _software_versions() -> Dict[str, str]:
    """Collect relevant software version strings."""
    versions: Dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in (
        "MDAnalysis", "numpy", "pandas", "scipy",
        "scikit-learn", "plotly", "streamlit",
    ):
        try:
            import importlib
            m = importlib.import_module(pkg.replace("-", "_").lower())
            versions[pkg] = getattr(m, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not installed"
    return versions


# ---------------------------------------------------------------------------
# Markdown report builder
# ---------------------------------------------------------------------------

def generate_structural_report(
    summary: Dict,
    correlation: Dict,
    anomalies: Dict,
    conformational: Optional[Dict] = None,
    flexible_residues: Optional[Dict] = None,
    input_metadata: Optional[Dict] = None,
    report_name: str = "structural_analysis_report",
    figure_paths: Optional[List[str]] = None,
) -> Path:
    """
    Generate a reproducible Markdown report for structural analyses.

    Parameters
    ----------
    summary:
        Output of :func:`tools.get_simulation_summary`.
    correlation:
        Output of :func:`tools.get_rmsd_rg_correlation`.
    anomalies:
        Output of :func:`tools.detect_structural_anomalies`.
    conformational:
        Optional cluster summary.
    flexible_residues:
        Optional RMSF result.
    input_metadata:
        Dict describing input files, versions, parameters.
    report_name:
        Base filename (without extension).
    figure_paths:
        List of absolute paths to figures to embed.

    Returns
    -------
    Path to the generated report file.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    versions = _software_versions()

    pearson_r = correlation.get("pearson_correlation")
    corr_text = f"{pearson_r:.6f}" if pearson_r is not None else "Unavailable"

    lines = [
        f"# MolSim Intelligence – Structural Analysis Report",
        "",
        f"**Generated:** {generated_at}",
        f"**MolSim version:** 2.0.0",
        "",
        "## 1. Dataset Overview",
        "",
    ]

    if input_metadata:
        lines += [
            f"- **Topology:** `{input_metadata.get('topology_file', 'N/A')}`",
            f"- **Trajectory:** `{input_metadata.get('trajectory_file', 'N/A')}`",
            f"- **Atom selection:** `{input_metadata.get('atom_selection', 'N/A')}`",
            f"- **Stride:** {input_metadata.get('stride', 'N/A')}",
            f"- **Frames selected:** {input_metadata.get('n_frames_selected', 'N/A')}",
            "",
        ]

    lines += [
        f"- **Number of frames analyzed:** {summary.get('n_frames', 'N/A')}",
        "- **Metrics:** Backbone RMSD, Radius of gyration (Rg)",
        "",
        "## 2. RMSD Statistics",
        "",
        f"- **Mean:** {summary.get('mean_rmsd_A', 'N/A'):.4f} angstrom" if summary.get("mean_rmsd_A") else "- Mean: N/A",
        f"- **Std:** {summary.get('sd_rmsd_A', 'N/A'):.4f} angstrom" if summary.get("sd_rmsd_A") else "- Std: N/A",
        f"- **Min:** {summary.get('min_rmsd_A', 'N/A'):.4f} angstrom" if summary.get("min_rmsd_A") is not None else "- Min: N/A",
        f"- **Max:** {summary.get('max_rmsd_A', 'N/A'):.4f} angstrom" if summary.get("max_rmsd_A") is not None else "- Max: N/A",
        "",
        "## 3. Radius of Gyration Statistics",
        "",
        f"- **Mean:** {summary.get('mean_rg_A', 'N/A'):.4f} angstrom" if summary.get("mean_rg_A") else "- Mean: N/A",
        f"- **Std:** {summary.get('sd_rg_A', 'N/A'):.4f} angstrom" if summary.get("sd_rg_A") else "- Std: N/A",
        f"- **Min:** {summary.get('min_rg_A', 'N/A'):.4f} angstrom" if summary.get("min_rg_A") is not None else "- Min: N/A",
        f"- **Max:** {summary.get('max_rg_A', 'N/A'):.4f} angstrom" if summary.get("max_rg_A") is not None else "- Max: N/A",
        "",
        "## 4. RMSD–Rg Correlation",
        "",
        f"- **Frames included:** {correlation.get('n_frames', 'N/A')}",
        f"- **Pearson correlation coefficient:** {corr_text}",
        "",
        (
            "Correlation describes the strength of the linear association "
            "between RMSD and Rg. It does not establish causation."
        ),
        "",
        "## 5. Statistical Anomaly Screening",
        "",
        f"- **Method:** {anomalies.get('method', 'N/A')}",
        f"- **Threshold:** {anomalies.get('threshold_sd', 'N/A')} sample standard deviations",
        f"- **Frames flagged:** {anomalies.get('n_flagged_frames', 'N/A')}",
        "",
    ]

    if anomalies.get("flagged_frames"):
        lines += [
            "| Frame | Time (ps) | RMSD (A) | Rg (A) | RMSD z | Rg z | Flagged |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
        for f in anomalies["flagged_frames"]:
            flagged = ", ".join(f.get("flagged_metrics", []))
            rz = f.get("rmsd_z_score")
            gz = f.get("rg_z_score")
            lines.append(
                f"| {f['frame']} | {f['time_ps']:.2f} | {f['rmsd_A']:.4f} | "
                f"{f['rg_A']:.4f} | {rz:.4f if rz else 'N/A'} | "
                f"{gz:.4f if gz else 'N/A'} | {flagged} |"
            )
        lines.append("")
    else:
        lines += ["No frames exceeded the threshold.", ""]

    if conformational:
        n_cl = conformational.get("n_clusters", "N/A")
        lines += [
            "## 6. Conformational Clustering",
            "",
            f"- **Number of clusters:** {n_cl}",
            f"- **Total frames:** {conformational.get('total_frames', 'N/A')}",
            "",
        ]
        for cl in conformational.get("clusters", []):
            lines.append(
                f"  - Cluster {cl['cluster']}: {cl['n_frames']} frames "
                f"({cl['fraction_of_frames']:.1%})"
            )
        lines += [
            "",
            (
                "*Note:* Clusters are exploratory in feature space. "
                "They do not automatically represent validated physical states."
            ),
            "",
        ]

    if flexible_residues:
        lines += [
            "## 7. Most Flexible Residues (RMSF)",
            "",
            "| Residue ID | Residue | RMSF (A) |",
            "|---:|---|---:|",
        ]
        for res in flexible_residues.get("residues", []):
            lines.append(
                f"| {res.get('resid', '?')} | {res.get('resname', '?')} | {res.get('rmsf_A', '?'):.4f} |"
            )
        lines.append("")

    if figure_paths:
        lines += ["## Figures", ""]
        for p in figure_paths:
            fname = Path(p).name
            lines.append(f"![{fname}]({p})")
        lines.append("")

    lines += [
        "## Scientific Limitations",
        "",
        "- Statistical flags do not prove simulation error or instability.",
        "- RMSD and Rg alone cannot establish equilibration or physical stability.",
        "- Cluster assignments are exploratory, not validated physical states.",
        "- The current dataset may be a software test sample.",
        "- Interpret results in the context of the molecular system and protocol.",
        "",
        "## Software Versions",
        "",
    ]
    for pkg, ver in versions.items():
        lines.append(f"- **{pkg}:** {ver}")

    lines += [
        "",
        "## Reproducibility",
        "",
        "- Analysis scripts: `src/molsim/`",
        "- Database: `outputs/molsim.duckdb`",
        "- Anomaly threshold: 2.0 sample standard deviations",
        "",
    ]

    report_path = REPORTS_DIR / f"{report_name}.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Report written: %s", report_path)
    return report_path


# ---------------------------------------------------------------------------
# HTML report wrapper
# ---------------------------------------------------------------------------

def markdown_to_html(md_path: Path) -> Path:
    """
    Convert a Markdown report to HTML using markdown2 or a simple wrapper.

    Returns
    -------
    Path to the generated HTML file (same directory as Markdown).
    """
    try:
        import markdown2  # type: ignore
        text = md_path.read_text(encoding="utf-8")
        html_body = markdown2.markdown(
            text, extras=["tables", "fenced-code-blocks", "header-ids"]
        )
    except ImportError:
        text = md_path.read_text(encoding="utf-8")
        # Basic fallback: wrap in <pre>
        html_body = f"<pre>{text}</pre>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>MolSim Intelligence Report</title>
  <style>
    body {{ font-family: Inter, sans-serif; max-width: 960px; margin: 0 auto; padding: 2rem; background: #0f172a; color: #e2e8f0; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #334155; padding: .5rem; text-align: right; }}
    th {{ background: #1e293b; text-align: left; }}
    code {{ background: #1e293b; padding: .1em .4em; border-radius: 4px; }}
    pre {{ background: #1e293b; padding: 1rem; overflow-x: auto; }}
    h1, h2, h3 {{ color: #7c3aed; }}
  </style>
</head>
<body>
{html_body}
</body>
</html>
"""
    html_path = md_path.with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")
    logger.info("HTML report written: %s", html_path)
    return html_path
