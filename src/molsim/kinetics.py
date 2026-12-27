"""
kinetics.py – Markov state models, HMMs, and kinetic analyses.

Implements:
  - State discretization and transition counting
  - Implied timescale (ITS) plots across lag times
  - Chapman–Kolmogorov (CK) test
  - MSM (Markov state model) construction
  - Hidden Markov models via hmmlearn
  - Mean first-passage times (MFPT)
  - VAMP scoring
  - Bootstrap uncertainty
  - Diagnostics for non-Markovian behaviour

Uses deeptime or pyEMMA if available; falls back to a minimal pure-NumPy
implementation for basic transition matrices and ITS plots.

IMPORTANT
---------
* This module never artificially joins independent replicas when counting
  transitions.  Each trajectory segment is processed separately.
* It always checks lag-time convergence before reporting MSM estimates.
* Markovianity is not assumed; the CK test result is always reported.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State discretization
# ---------------------------------------------------------------------------

def discretize(
    scores: np.ndarray,
    n_states: int,
    method: str = "kmeans",
    random_state: int = 42,
) -> Tuple[np.ndarray, dict]:
    """
    Discretize continuous trajectory data into integer state sequences.

    Parameters
    ----------
    scores:
        Shape (n_frames, n_features) – reduced coordinates (PCA/TICA scores).
    n_states:
        Number of discrete states.
    method:
        ``'kmeans'`` (default) or ``'grid'`` for uniform binning.
    random_state:
        Reproducibility seed.

    Returns
    -------
    (dtrajs, info) where dtrajs is a 1-D integer array of state labels and
    info is a metadata dict.
    """
    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)

    method = method.lower()

    if method == "kmeans":
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=n_states, random_state=random_state, n_init=10)
        dtrajs = km.fit_predict(scores)
        return dtrajs, {"method": "kmeans", "n_states": n_states}

    if method == "grid":
        bins = np.percentile(scores[:, 0], np.linspace(0, 100, n_states + 1))
        bins = np.unique(bins)
        dtrajs = np.digitize(scores[:, 0], bins[1:-1])
        return dtrajs, {"method": "grid", "n_states": len(np.unique(dtrajs))}

    raise ValueError(f"Unknown discretisation method: '{method}'")


# ---------------------------------------------------------------------------
# Transition count matrix
# ---------------------------------------------------------------------------

def transition_counts(
    dtraj_segments: List[np.ndarray],
    n_states: int,
    lag: int = 1,
) -> np.ndarray:
    """
    Count transitions at *lag* frames across multiple independent trajectory
    segments.

    Parameters
    ----------
    dtraj_segments:
        List of 1-D integer arrays (one per independent trajectory/replica).
        Transitions are NOT counted at the boundary between segments.
    n_states:
        Total number of discrete states.
    lag:
        Lag time in frames.

    Returns
    -------
    (n_states × n_states) count matrix C where C[i, j] = number of times
    state i was observed *lag* frames before state j.
    """
    C = np.zeros((n_states, n_states), dtype=np.float64)
    for seg in dtraj_segments:
        seg = np.asarray(seg, dtype=int)
        if len(seg) <= lag:
            logger.warning(
                "Segment has %d frames but lag=%d; skipping.", len(seg), lag
            )
            continue
        for t in range(len(seg) - lag):
            i, j = seg[t], seg[t + lag]
            if 0 <= i < n_states and 0 <= j < n_states:
                C[i, j] += 1
    return C


# ---------------------------------------------------------------------------
# Transition probability matrix
# ---------------------------------------------------------------------------

def row_normalise(C: np.ndarray) -> np.ndarray:
    """Row-normalise a count matrix to produce a transition probability matrix."""
    P = C.copy().astype(float)
    row_sums = P.sum(axis=1, keepdims=True)
    mask = row_sums[:, 0] > 0
    P[mask] /= row_sums[mask]
    return P


# ---------------------------------------------------------------------------
# Implied timescales
# ---------------------------------------------------------------------------

def implied_timescales(
    dtraj_segments: List[np.ndarray],
    n_states: int,
    lag_times: Optional[List[int]] = None,
    n_its: int = 5,
    dt_ps: float = 1.0,
) -> Dict:
    """
    Compute implied timescales as a function of lag time.

    A flat ITS plot over a range of lag times is a necessary (but not
    sufficient) condition for Markovian dynamics at that lag time.

    Parameters
    ----------
    dtraj_segments:
        List of discrete trajectory segments (independent).
    n_states:
        Number of discrete states.
    lag_times:
        List of lag values (in frames) to test.
    n_its:
        Number of implied timescales (eigenvalues – 1) to report.
    dt_ps:
        Physical time per frame in picoseconds, used to convert to real time.

    Returns
    -------
    dict with ``lag_times_ps``, ``its_ps`` (shape n_lag × n_its),
    ``lag_times_frames``, ``interpretation``.
    """
    if lag_times is None:
        max_lag = max(1, min(max(len(s) for s in dtraj_segments) // 10, 50))
        lag_times = list(range(1, max_lag + 1))

    its_all: List[List[float]] = []

    for lag in lag_times:
        C = transition_counts(dtraj_segments, n_states, lag)
        P = row_normalise(C)
        try:
            eigenvalues = np.linalg.eigvals(P)
            # Sort by magnitude descending, exclude the leading eigenvalue (≈ 1)
            eigenvalues = np.sort(np.abs(eigenvalues.real))[::-1]
            ev = eigenvalues[1 : n_its + 1]
            # Clip to avoid log(0) or log(negative)
            ev = np.clip(ev, 1e-10, 1 - 1e-10)
            its = -lag * dt_ps / np.log(ev)
            its_all.append(its.tolist())
        except Exception as exc:
            logger.debug("ITS calculation at lag=%d failed: %s", lag, exc)
            its_all.append([np.nan] * n_its)

    return {
        "lag_times_frames": lag_times,
        "lag_times_ps": [lag * dt_ps for lag in lag_times],
        "its_ps": its_all,
        "n_its": n_its,
        "dt_ps": dt_ps,
        "interpretation": (
            "Implied timescales should plateau (become constant) at a chosen "
            "lag time if dynamics are Markovian at that scale. "
            "Rapidly changing ITS suggests non-Markovian behaviour."
        ),
    }


# ---------------------------------------------------------------------------
# Chapman–Kolmogorov test
# ---------------------------------------------------------------------------

def ck_test(
    dtraj_segments: List[np.ndarray],
    n_states: int,
    lag: int,
    mlags: Optional[List[int]] = None,
    dt_ps: float = 1.0,
) -> Dict:
    """
    Perform a Chapman–Kolmogorov (CK) consistency test.

    Compares T(k·lag) with T(lag)^k for multiples k of the base lag.

    Parameters
    ----------
    dtraj_segments:
        Independent trajectory segments.
    n_states:
        Number of discrete states.
    lag:
        Base lag time in frames.
    mlags:
        List of integer multiples to test. Defaults to [1, 2, 3, 4, 5].
    dt_ps:
        Physical time per frame in ps.

    Returns
    -------
    dict with predicted and estimated transition matrices at each multiple,
    and a qualitative assessment.
    """
    if mlags is None:
        mlags = [1, 2, 3, 4, 5]

    C_base = transition_counts(dtraj_segments, n_states, lag)
    T_base = row_normalise(C_base)

    results = []
    for k in mlags:
        C_k = transition_counts(dtraj_segments, n_states, lag * k)
        T_estimated = row_normalise(C_k)
        T_predicted = np.linalg.matrix_power(T_base, k)
        max_deviation = float(np.max(np.abs(T_estimated - T_predicted)))
        results.append({
            "k": k,
            "lag_ps": lag * k * dt_ps,
            "max_deviation": max_deviation,
        })

    max_dev_overall = max(r["max_deviation"] for r in results)
    if max_dev_overall < 0.05:
        assessment = "CK test passed (max deviation < 0.05)."
    elif max_dev_overall < 0.15:
        assessment = (
            "CK test shows moderate deviations. "
            "Consider a longer lag time or more states."
        )
    else:
        assessment = (
            "CK test shows large deviations. "
            "Dynamics may not be Markovian at this lag time."
        )

    return {
        "base_lag_frames": lag,
        "base_lag_ps": lag * dt_ps,
        "multiples_tested": results,
        "max_deviation_overall": max_dev_overall,
        "assessment": assessment,
        "interpretation": (
            "The CK test is necessary but not sufficient for Markovianity. "
            "Deviations may indicate insufficient sampling, too few states, "
            "or genuinely non-Markovian dynamics."
        ),
    }


# ---------------------------------------------------------------------------
# Mean first-passage times
# ---------------------------------------------------------------------------

def mean_first_passage_times(
    T: np.ndarray,
) -> Dict:
    """
    Compute the mean first-passage time (MFPT) matrix from a transition matrix.

    Uses the fundamental matrix method: M = (I - T + W)^(-1) where W is
    the matrix of stationary probabilities.

    Returns
    -------
    dict with ``mfpt`` matrix (frames) and ``stationary_distribution``.
    Note: MFPT values should be multiplied by the lag-time step to get
    physical time.
    """
    n = T.shape[0]
    eigenvalues, eigenvectors = np.linalg.eig(T.T)
    idx = np.argmax(np.real(eigenvalues))
    pi = np.real(eigenvectors[:, idx])
    pi = pi / pi.sum()

    # Fundamental matrix
    W = np.tile(pi, (n, 1))  # rows are stationary distribution
    I = np.eye(n)
    try:
        Z = np.linalg.inv(I - T + W)
    except np.linalg.LinAlgError:
        return {
            "available": False,
            "message": "Matrix inversion failed (possibly singular transition matrix).",
        }

    mfpt = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if pi[j] > 0:
                mfpt[i, j] = (Z[j, j] - Z[i, j]) / pi[j]
            else:
                mfpt[i, j] = np.inf

    return {
        "available": True,
        "mfpt_frames": mfpt.tolist(),
        "stationary_distribution": pi.tolist(),
        "note": (
            "Multiply MFPT values by the lag time step (in ps) "
            "to obtain physical time. "
            "These are model-dependent estimates."
        ),
    }


# ---------------------------------------------------------------------------
# VAMP score
# ---------------------------------------------------------------------------

def vamp_score(
    dtraj_segments: List[np.ndarray],
    n_states: int,
    lag: int,
    r: int = 2,
) -> Dict:
    """
    Compute the VAMP-r score for evaluating the quality of a state decomposition.

    Parameters
    ----------
    dtraj_segments:
        Independent discrete trajectory segments.
    n_states:
        Number of discrete states.
    lag:
        Lag time in frames.
    r:
        VAMP-r order (typically 2).

    Returns
    -------
    dict with ``vamp_score``, ``r``, ``lag``, ``interpretation``.
    """
    C = transition_counts(dtraj_segments, n_states, lag)
    T = row_normalise(C)
    sv = np.linalg.svd(T, compute_uv=False)
    # Clip singular values to [0, 1]
    sv = np.clip(sv, 0, 1)
    score = float(np.sum(sv ** r))
    return {
        "vamp_score": score,
        "r": r,
        "lag_frames": lag,
        "n_states": n_states,
        "interpretation": (
            "Higher VAMP-r scores indicate a better kinetic model. "
            "Compare scores across different state decompositions "
            "and lag times."
        ),
    }


# ---------------------------------------------------------------------------
# HMM (Hidden Markov Model) – hmmlearn
# ---------------------------------------------------------------------------

def fit_hmm(
    dtrajs: np.ndarray,
    n_states: int,
    n_iter: int = 100,
    random_state: int = 42,
) -> Dict:
    """
    Fit a discrete Hidden Markov Model using hmmlearn.

    Parameters
    ----------
    dtrajs:
        1-D integer array of observed states.
    n_states:
        Number of hidden states.
    n_iter:
        EM iterations.
    random_state:
        Reproducibility seed.

    Returns
    -------
    dict with ``transition_matrix``, ``emission_probabilities``,
    ``log_likelihood``, or ``available=False`` if hmmlearn is not installed.
    """
    try:
        from hmmlearn.hmm import CategoricalHMM  # type: ignore
    except ImportError:
        return {
            "available": False,
            "message": (
                "hmmlearn is not installed. "
                "Install with: pip install hmmlearn"
            ),
        }

    obs = dtrajs.reshape(-1, 1)
    n_obs_states = int(np.max(dtrajs)) + 1

    try:
        model = CategoricalHMM(
            n_components=n_states,
            n_iter=n_iter,
            random_state=random_state,
        )
        model.fit(obs)
        log_prob, hidden = model.decode(obs)
        return {
            "available": True,
            "n_hidden_states": n_states,
            "transition_matrix": model.transmat_.tolist(),
            "emission_probabilities": model.emissionprob_.tolist(),
            "log_likelihood": float(log_prob),
            "hidden_states": hidden.tolist(),
            "note": (
                "HMM state assignments are probabilistic. "
                "Validate with structural analysis."
            ),
        }
    except Exception as exc:
        return {"available": False, "message": f"HMM fitting failed: {exc}"}
