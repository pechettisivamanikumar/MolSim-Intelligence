
import json

from src.molsim.tools import (
    get_simulation_summary,
    get_rmsd_rg_correlation,
    detect_structural_anomalies,
)


def run_local_analysis(question: str) -> dict:
    """Run relevant local analysis tools without an API call."""

    q = question.lower()
    results = {
        "question": question,
        "tools_executed": [],
    }

    asks_about_anomalies = any(word in q for word in [
        "anomaly", "anomalies", "outlier", "outliers",
        "unusual", "flagged",
    ])

    asks_about_correlation = any(word in q for word in [
        "correlation", "relationship", "associated",
    ])

    asks_about_summary = any(word in q for word in [
        "dataset", "data", "summary", "statistics",
        "describe the simulation",
        "how many frames",
    ])

    # Execute only the tools relevant to the question.
    if asks_about_summary:
        results["simulation_summary"] = get_simulation_summary()
        results["tools_executed"].append(
            "get_simulation_summary"
        )

    if asks_about_correlation:
        results["correlation"] = get_rmsd_rg_correlation()
        results["tools_executed"].append(
            "get_rmsd_rg_correlation"
        )

    if asks_about_anomalies:
        results["anomalies"] = detect_structural_anomalies(
            threshold=2.0
        )
        results["tools_executed"].append(
            "detect_structural_anomalies"
        )

    if not results["tools_executed"]:
        results["message"] = (
            "No local analysis tool matched this question. "
            "A language model would normally interpret the "
            "question and choose the appropriate tool."
        )

    return results


if __name__ == "__main__":
    questions = [
        "What does this dataset contain?",
        "What is the correlation between RMSD and radius of gyration?",
        "Which frames were flagged as anomalies?",
    ]

    for question in questions:
        print("\n" + "=" * 65)
        print("QUESTION:", question)
        print(json.dumps(
            run_local_analysis(question),
            indent=2,
            default=str,
        ))
