
from src.molsim.tools import (
    get_simulation_summary,
    get_rmsd_rg_correlation,
    get_conformational_state_summary,
    get_cluster_transitions,
    get_most_flexible_residues,
    compare_structural_clusters,
    detect_structural_anomalies,
)


def investigate_structural_changes() -> dict:
    """
    Combine several analysis tools into one evidence-based
    investigation of structural changes.

    This function uses measured outputs only. It does not claim
    to identify a physical cause from these metrics alone.
    """

    summary = get_simulation_summary()
    correlation = get_rmsd_rg_correlation()
    clusters = get_conformational_state_summary()
    transitions = get_cluster_transitions()
    flexible_residues = get_most_flexible_residues(top_n=10)
    cluster_comparison = compare_structural_clusters()
    anomalies = detect_structural_anomalies(threshold=2.0)

    findings = []

    # 1. Overall RMSD and compactness.
    mean_rmsd = summary.get("mean_rmsd_A")
    mean_rg = summary.get("mean_rg_A")

    findings.append({
        "question": "What are the overall structural metrics?",
        "observations": {
            "frames": summary.get("n_frames"),
            "mean_rmsd_A": mean_rmsd,
            "mean_rg_A": mean_rg,
            "min_rmsd_A": summary.get("min_rmsd_A"),
            "max_rmsd_A": summary.get("max_rmsd_A"),
        },
    })

    # 2. Association between RMSD and Rg.
    r = correlation.get("pearson_correlation")

    if r is not None:
        if r >= 0.7:
            strength = "strong positive linear association"
        elif r >= 0.3:
            strength = "moderate positive linear association"
        elif r > -0.3:
            strength = "weak linear association"
        elif r > -0.7:
            strength = "moderate negative linear association"
        else:
            strength = "strong negative linear association"

        findings.append({
            "question": "Do RMSD and Rg vary together?",
            "observations": {
                "pearson_correlation": r,
                "description": strength,
            },
            "caution": (
                "Correlation does not establish causation. "
                "A high correlation can reflect shared trends."
            ),
        })

    # 3. Compare discovered conformational clusters.
    findings.append({
        "question": "Are there distinguishable groups of frames?",
        "observations": clusters,
        "cluster_metric_comparison": cluster_comparison,
    })

    # 4. Detect changes in cluster labels over time.
    findings.append({
        "question": "Where do adjacent-frame cluster labels change?",
        "observations": transitions,
    })

    # 5. Highlight flexible residues.
    findings.append({
        "question": "Which residues fluctuate most?",
        "observations": flexible_residues,
    })

    # 6. Statistical outlier screening.
    findings.append({
        "question": "Were unusual frames flagged?",
        "observations": anomalies,
    })

    limitations = [
        "This report describes the available trajectory only.",
        "The current dataset is a software test sample, not a "
        "validated scientific benchmark.",
        "RMSD, Rg, RMSF, correlation, and cluster assignments "
        "cannot independently establish the physical cause of a change.",
        "A cluster-label change is not proof of a physical transition.",
        "Use structural inspection, residue-level analyses, and "
        "independent replicas to test mechanistic hypotheses.",
    ]

    return {
        "report_title": "MolSim Intelligence: Structural Investigation",
        "analysis_scope": "Exploratory multi-tool analysis",
        "findings": findings,
        "limitations": limitations,
        "next_analyses_to_consider": [
            "Plot RMSD and Rg against time to inspect their trends.",
            "Inspect the structure before and after a suspected change.",
            "Map flexible residues onto the protein structure.",
            "Calculate relevant contacts and hydrogen bonds.",
            "Compare independent simulation replicas if available.",
        ],
    }


if __name__ == "__main__":
    import json

    result = investigate_structural_changes()
    print(json.dumps(result, indent=2, default=str))
