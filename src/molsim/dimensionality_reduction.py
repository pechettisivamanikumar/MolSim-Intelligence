"""
dimensionality_reduction.py – PCA, TICA, optional UMAP, clustering, FES.

Implements:
  - Feature extraction from aligned C-alpha coordinates
  - PCA with explained variance
  - TICA (time-lagged ICA) via scikit-learn or deeptime if available
  - Optional UMAP
  - KMeans / DBSCAN / AgglomerativeClustering with silhouette selection
  - Free-energy surfaces from probability density
  - Representative structure extraction

All methods operate on user-supplied arrays or universes, not just the
built-in sample dataset.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_ca_coordinates(
    universe: "mda.Universe",
    selection: str = "protein and name CA",
    start: Optional[int] = None,
    stop: Optional[int] = None,
    stride: int = 1,
    align_first: bool = True,
) -> Tuple[np.ndarray, List[float]]:
    """
    Extract flattened C-alpha (or user selection) coordinates from each frame.

    Parameters
    ----------
    universe:
        MDAnalysis Universe (should be pre-aligned, or *align_first=True*).
    selection:
        Atom selection string.
    start, stop, stride:
        Frame range.
    align_first:
        Align the trajectory to the first frame before extraction.

    Returns
    -------
    (X, times) where X has shape (n_frames, n_atoms * 3) and times is
    a list of time values in ps.
    """
    atoms = universe.select_atoms(selection)
    if len(atoms) == 0:
        raise ValueError(f"Empty selection: '{selection}'")

    if align_first:
        try:
            from MDAnalysis.analysis import align as mda_align
            mda_align.AlignTraj(
                universe,
                universe,
                select=selection,
                in_memory=True,
            ).run(start=start, stop=stop, step=stride)
        except Exception as exc:
            logger.warning("AlignTraj failed (%s); proceeding unaligned.", exc)

    coords: List[np.ndarray] = []
    times: List[float] = []

    for ts in universe.trajectory[start:stop:stride]:
        coords.append(atoms.positions.copy().flatten())
        times.append(float(ts.time))

    if not coords:
        raise ValueError("No frames were extracted. Check start/stop/stride.")

    return np.array(coords, dtype=np.float64), times


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

def compute_pca(
    X: np.ndarray,
    n_components: Optional[int] = None,
    scale: bool = False,
) -> Dict:
    """
    Perform PCA on the feature matrix X.

    Parameters
    ----------
    X:
        Shape (n_frames, n_features).
    n_components:
        Number of PCs. Defaults to min(n_frames-1, n_features, 10).
    scale:
        If True, standardise features to unit variance before PCA.

    Returns
    -------
    dict with ``scores``, ``loadings``, ``explained_variance_ratio``,
    ``cumulative_variance``, ``n_components``.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"X must have shape (n_frames≥2, n_features), got {X.shape}")

    if scale:
        X = StandardScaler().fit_transform(X)

    n = n_components or min(X.shape[0] - 1, X.shape[1], 10)
    n = min(n, X.shape[0] - 1, X.shape[1])

    pca = PCA(n_components=n, random_state=42)
    scores = pca.fit_transform(X)
    evr = pca.explained_variance_ratio_

    return {
        "scores": scores,
        "loadings": pca.components_,
        "explained_variance_ratio": evr.tolist(),
        "cumulative_variance": np.cumsum(evr).tolist(),
        "n_components": int(n),
        "total_variance_explained": float(np.sum(evr)),
    }


# ---------------------------------------------------------------------------
# TICA (time-lagged independent component analysis)
# ---------------------------------------------------------------------------

def compute_tica(
    X: np.ndarray,
    lag: int = 10,
    n_components: int = 5,
    scale: bool = False,
) -> Dict:
    """
    Compute TICA using deeptime (preferred) or a simple manual implementation.

    Parameters
    ----------
    X:
        Shape (n_frames, n_features).
    lag:
        Lag time in frames.
    n_components:
        Number of tICA components.
    scale:
        Standardise features before TICA.

    Returns
    -------
    dict with ``scores``, ``timescales_frames``, ``lag``, ``n_components``,
    or ``available=False`` with an explanatory message.
    """
    if lag >= len(X) - 1:
        return {
            "available": False,
            "message": (
                f"lag={lag} is too large for trajectory length {len(X)}. "
                "Choose a smaller lag time."
            ),
        }

    if scale:
        from sklearn.preprocessing import StandardScaler
        X = StandardScaler().fit_transform(X)

    try:
        import deeptime.decomposition as dt_decomp  # type: ignore
        tica = dt_decomp.TICA(lagtime=lag, dim=min(n_components, X.shape[1] - 1))
        model = tica.fit(X).fetch_model()
        scores = model.transform(X)
        timescales = model.timescales[:n_components].tolist()
        return {
            "available": True,
            "method": "deeptime TICA",
            "scores": scores,
            "timescales_frames": timescales,
            "lag_frames": lag,
            "n_components": scores.shape[1],
        }
    except ImportError:
        pass

    # Fallback: manual TICA using covariance matrices
    try:
        n = len(X)
        X0 = X[:n - lag]
        Xt = X[n - lag:]
        C0 = np.cov(X0.T)
        Ct = (X0 - X0.mean(0)).T @ (Xt - Xt.mean(0)) / (n - lag - 1)
        Ct = (Ct + Ct.T) / 2  # symmetrise
        # Generalised eigenvalue problem
        from scipy.linalg import eigh
        eigenvalues, eigenvectors = eigh(Ct, C0)
        idx = np.argsort(-eigenvalues)
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        n_comp = min(n_components, len(eigenvalues))
        scores = X @ eigenvectors[:, :n_comp]
        # Eigenvalue > 1 would be unphysical
        ev_clipped = np.clip(eigenvalues[:n_comp], -1 + 1e-9, 1 - 1e-9)
        timescales = (
            -lag / np.log(np.abs(ev_clipped))
        ).tolist()
        return {
            "available": True,
            "method": "Manual covariance TICA (fallback)",
            "scores": scores,
            "timescales_frames": timescales,
            "lag_frames": lag,
            "n_components": n_comp,
            "note": (
                "Install deeptime for a more robust TICA implementation: "
                "pip install deeptime"
            ),
        }
    except Exception as exc:
        return {
            "available": False,
            "message": f"TICA failed: {exc}",
        }


# ---------------------------------------------------------------------------
# UMAP (optional)
# ---------------------------------------------------------------------------

def compute_umap(
    X: np.ndarray,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> Dict:
    """
    Compute UMAP embedding.  Requires ``umap-learn``.

    Returns
    -------
    dict with ``embedding`` or ``available=False`` and install instructions.
    """
    try:
        import umap  # type: ignore
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=random_state,
        )
        embedding = reducer.fit_transform(X)
        return {
            "available": True,
            "embedding": embedding,
            "n_components": n_components,
            "n_neighbors": n_neighbors,
            "min_dist": min_dist,
        }
    except ImportError:
        return {
            "available": False,
            "message": (
                "umap-learn is not installed. "
                "Install with: pip install umap-learn"
            ),
        }
    except Exception as exc:
        return {"available": False, "message": f"UMAP failed: {exc}"}


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def cluster_frames(
    scores: np.ndarray,
    method: str = "kmeans",
    n_clusters: Optional[int] = None,
    max_k: int = 8,
    random_state: int = 42,
    eps: float = 0.5,
    min_samples: int = 5,
) -> Dict:
    """
    Cluster frames using KMeans, DBSCAN, or Agglomerative.

    If ``method='kmeans'`` and ``n_clusters`` is None, selects the best k
    by silhouette score over k in [2, max_k].

    Parameters
    ----------
    scores:
        Shape (n_frames, n_features) – typically PCA or TICA scores.
    method:
        ``'kmeans'``, ``'dbscan'``, or ``'agglomerative'``.
    n_clusters:
        Number of clusters. Auto-selected if None and method='kmeans'.
    max_k:
        Maximum k to try in auto-selection.
    random_state:
        Random seed for reproducibility.
    eps, min_samples:
        DBSCAN parameters.

    Returns
    -------
    dict with ``labels``, ``n_clusters``, ``silhouette_score``,
    ``method``, ``populations``.
    """
    from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    if len(scores) < 4:
        return {
            "available": False,
            "message": "Too few frames for clustering (need ≥ 4).",
        }

    X = scores if scores.ndim == 2 else scores.reshape(-1, 1)
    method = method.lower()

    if method == "kmeans":
        if n_clusters is not None:
            model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
            labels = model.fit_predict(X)
        else:
            best_k, best_score, best_labels = 2, -1.0, None
            for k in range(2, min(max_k + 1, len(X))):
                m = KMeans(n_clusters=k, random_state=random_state, n_init=10)
                lbs = m.fit_predict(X)
                if len(np.unique(lbs)) < 2:
                    continue
                sc = silhouette_score(X, lbs)
                if sc > best_score:
                    best_k, best_score, best_labels = k, sc, lbs
            labels = best_labels
            n_clusters = best_k

    elif method == "dbscan":
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X)
        n_clusters = int(len(set(labels)) - (1 if -1 in labels else 0))

    elif method == "agglomerative":
        k = n_clusters or 3
        model = AgglomerativeClustering(n_clusters=k)
        labels = model.fit_predict(X)
        n_clusters = k

    else:
        return {"available": False, "message": f"Unknown clustering method: '{method}'"}

    if labels is None or len(np.unique(labels[labels >= 0])) < 2:
        return {
            "available": False,
            "message": "Clustering produced fewer than 2 valid clusters.",
        }

    try:
        sil = float(silhouette_score(X, labels))
    except Exception:
        sil = None

    populations = {
        int(k): int(np.sum(labels == k))
        for k in sorted(np.unique(labels))
    }

    return {
        "available": True,
        "labels": labels,
        "n_clusters": int(n_clusters),
        "silhouette_score": sil,
        "method": method,
        "populations": populations,
        "note": (
            "Cluster assignments are exploratory in feature space. "
            "They do not automatically identify validated physical states."
        ),
    }


# ---------------------------------------------------------------------------
# Free-energy surface
# ---------------------------------------------------------------------------

def free_energy_surface(
    x: np.ndarray,
    y: Optional[np.ndarray] = None,
    temperature_K: float = 300.0,
    n_bins: int = 50,
) -> Dict:
    """
    Compute the free-energy surface from a 1-D or 2-D probability distribution.

    F(x) = -kT ln P(x), normalised so the minimum is 0.

    Parameters
    ----------
    x, y:
        1-D arrays (for 1-D FES provide only x; for 2-D provide both).
    temperature_K:
        Temperature in Kelvin.
    n_bins:
        Number of histogram bins per dimension.

    Returns
    -------
    dict with ``fes`` values (kcal/mol), bin edges/centers, ``kT_kcal_mol``.
    """
    kB = 0.001987204  # kcal/(mol·K)
    kT = kB * temperature_K

    if y is None:
        counts, edges = np.histogram(x, bins=n_bins, density=True)
        counts = np.where(counts > 0, counts, np.nan)
        fes = -kT * np.log(counts)
        fes -= np.nanmin(fes)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return {
            "dimensions": 1,
            "x_centers": centers.tolist(),
            "fes_kcal_mol": fes.tolist(),
            "kT_kcal_mol": kT,
            "temperature_K": temperature_K,
        }
    else:
        H, xedges, yedges = np.histogram2d(x, y, bins=n_bins, density=True)
        H = np.where(H > 0, H, np.nan)
        fes = -kT * np.log(H)
        fes -= np.nanmin(fes)
        xcen = 0.5 * (xedges[:-1] + xedges[1:])
        ycen = 0.5 * (yedges[:-1] + yedges[1:])
        return {
            "dimensions": 2,
            "x_centers": xcen.tolist(),
            "y_centers": ycen.tolist(),
            "fes_kcal_mol": fes.tolist(),
            "kT_kcal_mol": kT,
            "temperature_K": temperature_K,
        }


# ---------------------------------------------------------------------------
# Representative structure extraction
# ---------------------------------------------------------------------------

def find_representative_frames(
    labels: np.ndarray,
    scores: np.ndarray,
) -> Dict:
    """
    For each cluster, find the frame closest to the cluster centroid in
    reduced-coordinate space.

    Returns
    -------
    dict mapping cluster id → representative frame index.
    """
    representatives: Dict[int, int] = {}
    for c in np.unique(labels):
        if c < 0:
            continue
        mask = labels == c
        indices = np.where(mask)[0]
        cluster_points = scores[mask]
        centroid = cluster_points.mean(axis=0)
        dists = np.linalg.norm(cluster_points - centroid, axis=1)
        rep_idx = int(indices[np.argmin(dists)])
        representatives[int(c)] = rep_idx
    return {
        "representative_frames": representatives,
        "note": (
            "Representative frame = the frame in reduced space nearest to the cluster centroid. "
            "Save this frame for structural inspection."
        ),
    }
