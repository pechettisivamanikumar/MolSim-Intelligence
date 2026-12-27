
from datetime import datetime, timezone
from pathlib import Path

from src.molsim.tools import (
    get_simulation_summary,
    get_rmsd_rg_correlation,
    detect_structural_anomalies,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"


def generate_report() -> Path:
    """Generate a scientific Markdown report from local analysis tools."""

    # Run the existing analysis functions.
    summary = get_simulation_summary()
    correlation = get_rmsd_rg_correlation()
    anomalies = detect_structural_anomalies(threshold=2.0)

    generated_at = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )

    # Ensure that the reports directory exists.
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORTS_DIR / "simulation_analysis_report.md"

    # Format the correlation result safely.
    pearson_r = correlation["pearson_correlation"]

    if pearson_r is None:
        correlation_text = "Unavailable"
    else:
        correlation_text = f"{pearson_r:.6f}"

    # Build the report using ASCII-compatible text.
    lines = [
        "# MolSim Intelligence - Simulation Analysis Report",
        "",
        f"**Generated:** {generated_at}",
        "",
        "## 1. Dataset Overview",
        "",
        f"- Number of frames: {summary['n_frames']}",
        "- Metrics analyzed: RMSD and radius of gyration (Rg)",
        "- Data source: existing `sample_metrics` DuckDB table",
        "",
        "## 2. RMSD Statistics",
        "",
        f"- Mean: {summary['mean_rmsd_A']:.4f} angstrom",
        (
            "- Sample standard deviation: "
            f"{summary['sd_rmsd_A']:.4f} angstrom"
        ),
        f"- Minimum: {summary['min_rmsd_A']:.6f} angstrom",
        f"- Maximum: {summary['max_rmsd_A']:.4f} angstrom",
        "",
        "## 3. Radius of Gyration Statistics",
        "",
        f"- Mean: {summary['mean_rg_A']:.4f} angstrom",
        (
            "- Sample standard deviation: "
            f"{summary['sd_rg_A']:.4f} angstrom"
        ),
        f"- Minimum: {summary['min_rg_A']:.4f} angstrom",
        f"- Maximum: {summary['max_rg_A']:.4f} angstrom",
        "",
        "## 4. RMSD-Rg Correlation",
        "",
        f"- Frames included: {correlation['n_frames']}",
        f"- Pearson correlation coefficient: {correlation_text}",
        "",
        (
            "Interpretation: the coefficient describes the strength and "
            "direction of the linear association between RMSD and Rg. "
            "Correlation alone does not establish causation."
        ),
        "",
        "## 5. Statistical Anomaly Screening",
        "",
        f"- Method: {anomalies['method']}",
        f"- Absolute z-score threshold: {anomalies['threshold_sd']}",
        f"- Frames flagged: {anomalies['n_flagged_frames']}",
        "",
    ]

    # Add a table of flagged frames, if any.
    if anomalies["flagged_frames"]:
        lines.extend([
            (
                "| Frame | Time (ps) | RMSD (angstrom) | "
                "Rg (angstrom) | RMSD z-score | Rg z-score | "
                "Flagged metrics |"
            ),
            (
                "|---:|---:|---:|---:|---:|---:|---|"
            ),
        ])

        for frame in anomalies["flagged_frames"]:
            flagged_metrics = ", ".join(frame["flagged_metrics"])

            lines.append(
                f"| {frame['frame']} "
                f"| {frame['time_ps']:.3f} "
                f"| {frame['rmsd_A']:.6f} "
                f"| {frame['rg_A']:.4f} "
                f"| {frame['rmsd_z_score']:.4f} "
                f"| {frame['rg_z_score']:.4f} "
                f"| {flagged_metrics} |"
            )
    else:
        lines.append(
            "No frames exceeded the configured absolute z-score threshold."
        )

    lines.extend([
        "",
        anomalies["interpretation_note"],
        "",
        "## 6. Scientific Limitations",
        "",
        "- Statistical flags do not prove a simulation error or instability.",
        "- RMSD and Rg alone cannot establish equilibration or stability.",
        (
            "- The current dataset is a software/test sample, "
            "not a documented scientific benchmark."
        ),
        (
            "- Interpret these results in the context of the molecular "
            "system, simulation protocol, and trajectory quality."
        ),
        "",
        "## 7. Reproducibility",
        "",
        "- Analysis functions: `src/molsim/tools.py`",
        "- Database: `outputs/molsim.duckdb`",
        "- Anomaly threshold: 2.0 sample standard deviations",
        "",
    ])

    # Explicit UTF-8 encoding preserves the report consistently.
    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return report_path


if __name__ == "__main__":
    generated_path = generate_report()
    print(f"Report generated successfully: {generated_path}")
