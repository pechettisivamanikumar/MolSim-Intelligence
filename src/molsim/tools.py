
from pathlib import Path

import duckdb
import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "outputs" / "molsim.duckdb"

FEATURES_PATH = PROJECT_ROOT / "data" / "processed"
STATES_PATH = FEATURES_PATH / "conformational_states.csv"
RMSF_PATH = FEATURES_PATH / "residue_rmsf.csv"


# --------------------------------------------------
# Existing tool 1: Simulation summary
# --------------------------------------------------

def get_simulation_summary() -> dict:
    """Return measured summary statistics for RMSD and Rg."""

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DATABASE_PATH}")

    query = """
        SELECT
            COUNT(*) AS n_frames,
            AVG(rmsd_A) AS mean_rmsd_A,
            STDDEV_SAMP(rmsd_A) AS sd_rmsd_A,
            MIN(rmsd_A) AS min_rmsd_A,
            MAX(rmsd_A) AS max_rmsd_A,
            AVG(rg_A) AS mean_rg_A,
            STDDEV_SAMP(rg_A) AS sd_rg_A,
            MIN(rg_A) AS min_rg_A,
            MAX(rg_A) AS max_rg_A
        FROM sample_metrics
    """

    with duckdb.connect(str(DATABASE_PATH), read_only=True) as con:
        row = con.execute(query).fetchone()

    columns = [
        "n_frames",
        "mean_rmsd_A",
        "sd_rmsd_A",
        "min_rmsd_A",
        "max_rmsd_A",
        "mean_rg_A",
        "sd_rg_A",
        "min_rg_A",
        "max_rg_A",
    ]

    result = dict(zip(columns, row))

    return {
        key: int(value) if key == "n_frames" and value is not None
        else float(value) if value is not None
        else None
        for key, value in result.items()
    }


# --------------------------------------------------
# Existing tool 2: RMSD-Rg correlation
# --------------------------------------------------

def get_rmsd_rg_correlation() -> dict:
    """Calculate Pearson correlation between RMSD and Rg."""

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DATABASE_PATH}")

    query = """
        SELECT
            COUNT(*) AS n_frames,
            CORR(rmsd_A, rg_A) AS pearson_correlation
        FROM sample_metrics
        WHERE rmsd_A IS NOT NULL
          AND rg_A IS NOT NULL
    """

    with duckdb.connect(str(DATABASE_PATH), read_only=True) as con:
        row = con.execute(query).fetchone()

    return {
        "n_frames": int(row[0]),
        "pearson_correlation": (
            float(row[1]) if row[1] is not None else None
        ),
        "interpretation_note": (
            "Correlation describes association, not causation."
        ),
    }


# --------------------------------------------------
# Existing tool 3: Statistical anomaly detection
# --------------------------------------------------

def detect_structural_anomalies(threshold: float = 2.0) -> dict:
    """
    Flag frames where RMSD or Rg deviates from its mean by more
    than the requested number of sample standard deviations.
    """

    if threshold <= 0:
        raise ValueError("threshold must be greater than zero.")

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DATABASE_PATH}")

    query = """
        WITH stats AS (
            SELECT
                AVG(rmsd_A) AS mean_rmsd,
                STDDEV_SAMP(rmsd_A) AS sd_rmsd,
                AVG(rg_A) AS mean_rg,
                STDDEV_SAMP(rg_A) AS sd_rg
            FROM sample_metrics
        ),
        scored AS (
            SELECT
                s.frame,
                s.time_ps,
                s.rmsd_A,
                s.rg_A,
                CASE
                    WHEN stats.sd_rmsd > 0
                    THEN (s.rmsd_A - stats.mean_rmsd) / stats.sd_rmsd
                    ELSE NULL
                END AS rmsd_z_score,
                CASE
                    WHEN stats.sd_rg > 0
                    THEN (s.rg_A - stats.mean_rg) / stats.sd_rg
                    ELSE NULL
                END AS rg_z_score
            FROM sample_metrics AS s
            CROSS JOIN stats
        )
        SELECT
            frame, time_ps, rmsd_A, rg_A,
            rmsd_z_score, rg_z_score
        FROM scored
        WHERE ABS(rmsd_z_score) > ?
           OR ABS(rg_z_score) > ?
        ORDER BY frame
    """

    with duckdb.connect(str(DATABASE_PATH), read_only=True) as con:
        rows = con.execute(query, [threshold, threshold]).fetchall()

    anomalies = []

    for row in rows:
        frame, time_ps, rmsd_A, rg_A, rmsd_z, rg_z = row

        flagged_metrics = []

        if rmsd_z is not None and abs(rmsd_z) > threshold:
            flagged_metrics.append("RMSD")

        if rg_z is not None and abs(rg_z) > threshold:
            flagged_metrics.append("Rg")

        anomalies.append({
            "frame": int(frame),
            "time_ps": float(time_ps),
            "rmsd_A": float(rmsd_A),
            "rg_A": float(rg_A),
            "rmsd_z_score": (
                float(rmsd_z) if rmsd_z is not None else None
            ),
            "rg_z_score": float(rg_z) if rg_z is not None else None,
            "flagged_metrics": flagged_metrics,
        })

    return {
        "method": "Absolute sample z-score threshold",
        "threshold_sd": float(threshold),
        "n_flagged_frames": len(anomalies),
        "flagged_frames": anomalies,
        "interpretation_note": (
            "Statistical flags do not prove simulation failure, "
            "instability, or physical abnormality."
        ),
    }


# --------------------------------------------------
# Helper: Load generated analysis files
# --------------------------------------------------

def _load_processed_csv(path: Path) -> pd.DataFrame:
    """Load a processed CSV file with a helpful error if missing."""

    if not path.exists():
        raise FileNotFoundError(
            f"Analysis file not found: {path}. "
            "Run the corresponding analysis module first."
        )

    return pd.read_csv(path)


# --------------------------------------------------
# New tool 4: Conformational-state summary
# --------------------------------------------------

def get_conformational_state_summary() -> dict:
    """Summarize cluster populations and mean structural metrics."""

    df = _load_processed_csv(STATES_PATH)

    required = {"frame", "cluster"}

    if not required.issubset(df.columns):
        raise ValueError(f"Required columns missing: {required}")

    clusters = []

    for cluster, group in df.groupby("cluster", sort=True):
        item = {
            "cluster": int(cluster),
            "n_frames": int(len(group)),
            "fraction_of_frames": round(len(group) / len(df), 4),
        }

        for metric in ("rmsd_A", "rg_A"):
            if metric in group.columns:
                item[f"mean_{metric}"] = (
                    round(float(group[metric].mean()), 4)
                )

        clusters.append(item)

    return {
        "total_frames": int(len(df)),
        "n_clusters": int(df["cluster"].nunique()),
        "clusters": clusters,
        "interpretation_note": (
            "These are exploratory clusters in feature space, "
            "not automatically validated physical states."
        ),
    }


# --------------------------------------------------
# New tool 5: Consecutive-frame cluster transitions
# --------------------------------------------------

def get_cluster_transitions() -> dict:
    """Find cluster changes between adjacent observed frames."""

    df = _load_processed_csv(STATES_PATH)

    required = {"frame", "cluster", "time_ps"}

    if not required.issubset(df.columns):
        raise ValueError(f"Required columns missing: {required}")

    df = df.sort_values("frame").reset_index(drop=True)
    transitions = []

    for i in range(1, len(df)):
        previous = df.iloc[i - 1]
        current = df.iloc[i]

        # Only compare genuinely adjacent frames.
        if int(current["frame"]) != int(previous["frame"]) + 1:
            continue

        if previous["cluster"] != current["cluster"]:
            transitions.append({
                "from_frame": int(previous["frame"]),
                "to_frame": int(current["frame"]),
                "from_cluster": int(previous["cluster"]),
                "to_cluster": int(current["cluster"]),
                "time_ps": float(current["time_ps"]),
            })

    return {
        "n_observed_transitions": len(transitions),
        "transitions": transitions,
        "interpretation_note": (
            "These are changes in sampled cluster assignments. "
            "They do not establish physical transition pathways "
            "or kinetic rates."
        ),
    }


# --------------------------------------------------
# New tool 6: Most flexible residues
# --------------------------------------------------

def get_most_flexible_residues(top_n: int = 10) -> dict:
    """Rank residues by their calculated RMSF."""

    if not isinstance(top_n, int) or isinstance(top_n, bool):
        raise ValueError("top_n must be a positive integer.")

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    df = _load_processed_csv(RMSF_PATH)

    required = {"resid", "resname", "rmsf_A"}

    if not required.issubset(df.columns):
        raise ValueError(f"Required columns missing: {required}")

    df["rmsf_A"] = pd.to_numeric(df["rmsf_A"], errors="raise")

    residues = (
        df.sort_values("rmsf_A", ascending=False)
        .head(top_n)
        .to_dict(orient="records")
    )

    return {
        "ranking_metric": "RMSF in angstroms",
        "top_n": len(residues),
        "residues": residues,
        "interpretation_note": (
            "Higher RMSF indicates greater positional fluctuation "
            "in this aligned sample trajectory; it does not by "
            "itself establish functional importance."
        ),
    }


# --------------------------------------------------
# New tool 7: Compare cluster structural metrics
# --------------------------------------------------

def compare_structural_clusters() -> dict:
    """Compare mean RMSD and Rg between discovered clusters."""

    df = _load_processed_csv(STATES_PATH)

    if "cluster" not in df.columns:
        raise ValueError("Required column 'cluster' is missing.")

    metrics = [
        metric for metric in ("rmsd_A", "rg_A")
        if metric in df.columns
    ]

    if not metrics:
        raise ValueError("No RMSD or Rg columns found in cluster results.")

    grouped = df.groupby("cluster")[metrics].mean()

    means = {
        str(int(cluster)): {
            metric: round(float(value), 4)
            for metric, value in row.items()
        }
        for cluster, row in grouped.iterrows()
    }

    differences = {}
    clusters = list(grouped.index)

    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            a, b = clusters[i], clusters[j]
            key = f"cluster_{int(a)}_minus_cluster_{int(b)}"

            differences[key] = {
                metric: round(
                    float(grouped.loc[a, metric] - grouped.loc[b, metric]),
                    4,
                )
                for metric in metrics
            }

    return {
        "mean_metrics_by_cluster": means,
        "pairwise_mean_differences": differences,
        "interpretation_note": (
            "Differences are descriptive, not proof that cluster "
            "membership causes a structural change."
        ),
    }


# --------------------------------------------------
# Run a quick local check
# --------------------------------------------------

if __name__ == "__main__":
    print("Simulation summary:")
    print(get_simulation_summary())

    print("\nRMSD-Rg correlation:")
    print(get_rmsd_rg_correlation())

    print("\nAnomaly detection:")
    print(detect_structural_anomalies())

    print("\nConformational-state summary:")
    print(get_conformational_state_summary())

    print("\nCluster transitions:")
    print(get_cluster_transitions())

    print("\nTop 5 flexible residues:")
    print(get_most_flexible_residues(5))

    print("\nStructural cluster comparison:")
    print(compare_structural_clusters())
