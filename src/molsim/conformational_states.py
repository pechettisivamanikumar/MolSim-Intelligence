
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
from MDAnalysis.analysis import align
from MDAnalysisTests.datafiles import DCD, PSF
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def discover_conformational_states():
    """Use aligned C-alpha coordinates, PCA, and K-means to group frames."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mobile = mda.Universe(PSF, DCD)
    reference = mda.Universe(PSF, DCD)

    align.AlignTraj(
        mobile,
        reference,
        select="protein and backbone",
        in_memory=True,
    ).run()

    ca = mobile.select_atoms("protein and name CA")

    if len(ca) == 0:
        raise ValueError("No protein C-alpha atoms were found.")

    coordinates = []

    for ts in mobile.trajectory:
        coordinates.append(ca.positions.copy().flatten())

    X = np.asarray(coordinates, dtype=np.float64)

    # Reduce coordinate dimensions while retaining major variations.
    n_components = min(10, X.shape[0] - 1, X.shape[1])
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X)

    print(f"Frames analyzed: {len(X)}")
    print(f"C-alpha atoms: {len(ca)}")
    print(
        "Variance explained by first "
        f"{n_components} PCs: "
        f"{pca.explained_variance_ratio_.sum():.2%}"
    )

    # Select the cluster count with the best silhouette score.
    max_k = min(6, len(X) - 1)
    candidates = range(2, max_k + 1)

    best_k = None
    best_score = -1.0
    best_labels = None

    # Use the first up to five PCs for clustering.
    clustering_features = scores[:, :min(5, scores.shape[1])]

    for k in candidates:
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
        )
        labels = model.fit_predict(clustering_features)

        if len(np.unique(labels)) < 2:
            continue

        score = silhouette_score(clustering_features, labels)
        print(f"k={k}: silhouette score={score:.4f}")

        if score > best_score:
            best_k = k
            best_score = score
            best_labels = labels

    if best_labels is None:
        raise RuntimeError("Could not find a valid clustering solution.")

    results = {
        "frame": np.arange(len(X)),
        "time_ps": [
            float(ts.time) for ts in mobile.trajectory
        ],
        "cluster": best_labels,
    }

    for i in range(min(5, scores.shape[1])):
        results[f"PC{i + 1}"] = scores[:, i]

    frame_df = pd.DataFrame(results)

    # Add existing structural metrics if they are available.
    metrics_path = OUTPUT_DIR / "structural_frame_features.csv"

    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        frame_df = frame_df.merge(
            metrics[["frame", "rmsd_A", "rg_A"]],
            on="frame",
            how="left",
        )

    output_path = OUTPUT_DIR / "conformational_states.csv"
    frame_df.to_csv(output_path, index=False)

    print(f"\nSelected number of clusters: {best_k}")
    print(f"Best silhouette score: {best_score:.4f}")

    print("\nFrames per cluster:")
    print(frame_df["cluster"].value_counts().sort_index())

    if {"rmsd_A", "rg_A"}.issubset(frame_df.columns):
        print("\nMean structural metrics per cluster:")
        print(
            frame_df.groupby("cluster")[["rmsd_A", "rg_A"]]
            .mean()
            .round(4)
        )

    print(f"\nSaved results: {output_path}")

    return frame_df


if __name__ == "__main__":
    discover_conformational_states()
