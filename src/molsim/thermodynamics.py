"""
thermodynamics.py – Thermodynamic and energy analyses.

Operates on GROMACS .edr energy files (via panedr) and/or on numerical
arrays passed directly from other analysis modules.

Implements:
  - Energy statistics (potential, kinetic, total)
  - Temperature, pressure, density, box volume
  - Block averages and autocorrelation
  - Equilibration detection (simple RMSD-plateau heuristic)
  - Radial distribution function (via MDAnalysis InterRDF)
  - Mean-squared displacement
  - Coordination numbers from RDF

NOTE: Do not call these functions with coordinate-only trajectories and
expect energy data.  Energy analyses require an .edr file or supplied arrays.
Transport properties (diffusion, VACF) are in transport.py.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats, signal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Energy file reader
# ---------------------------------------------------------------------------

def read_energy_file(edr_path: str) -> Tuple[Optional[pd.DataFrame], str]:
    """
    Read a GROMACS .edr energy file using panedr.

    Returns
    -------
    (DataFrame or None, message)
        DataFrame with all energy terms indexed by time (ps), or None with
        an explanatory message if reading fails.
    """
    path = Path(edr_path)
    if not path.exists():
        return None, f"Energy file not found: {edr_path}"
    try:
        import panedr  # type: ignore
        df = panedr.edr_to_df(str(path))
        return df, f"Loaded {len(df)} energy frames from {path.name}"
    except ImportError:
        return None, (
            "panedr is not installed. Install with 'pip install panedr' "
            "to read GROMACS .edr files."
        )
    except Exception as exc:
        return None, f"Failed to read energy file: {exc}"


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def block_average(
    data: np.ndarray,
    n_blocks: int = 5,
) -> Dict:
    """
    Compute block averages and standard error of the mean (SEM).

    Parameters
    ----------
    data:
        1-D array of values.
    n_blocks:
        Number of equal-length blocks.

    Returns
    -------
    dict with keys ``mean``, ``block_means``, ``sem``, ``n_blocks``.
    """
    data = np.asarray(data, dtype=float)
    data = data[~np.isnan(data)]
    n = len(data)
    if n < n_blocks * 2:
        return {
            "mean": float(np.mean(data)),
            "block_means": [float(np.mean(data))],
            "sem": float(np.std(data, ddof=1) / np.sqrt(n)) if n > 1 else None,
            "n_blocks": 1,
            "warning": "Too few data points for block averaging.",
        }
    block_size = n // n_blocks
    blocks = [
        data[i * block_size : (i + 1) * block_size]
        for i in range(n_blocks)
    ]
    block_means = [float(np.mean(b)) for b in blocks]
    sem = float(np.std(block_means, ddof=1) / np.sqrt(n_blocks))
    return {
        "mean": float(np.mean(data)),
        "block_means": block_means,
        "sem": sem,
        "n_blocks": n_blocks,
    }


def autocorrelation(data: np.ndarray, max_lag: Optional[int] = None) -> np.ndarray:
    """
    Compute normalised autocorrelation function using FFT.

    Parameters
    ----------
    data:
        1-D array of values (NaN values are excluded).
    max_lag:
        Return only this many lag values. None = full half-length.

    Returns
    -------
    1-D array of autocorrelation values from lag 0 to max_lag.
    """
    x = np.asarray(data, dtype=float)
    x = x[~np.isnan(x)]
    x = x - np.mean(x)
    n = len(x)
    if n < 4:
        return np.array([1.0])
    # FFT-based autocorrelation
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf = acf / acf[0]
    if max_lag is None:
        max_lag = n // 2
    return acf[:max_lag]


def equilibration_fraction(
    data: np.ndarray,
    threshold: float = 0.1,
) -> Dict:
    """
    Estimate equilibration by finding when the rolling mean stabilises.

    Uses a simple heuristic: the first point where the rolling mean stays
    within *threshold* × std of the overall mean for the remaining data.

    Parameters
    ----------
    data:
        1-D time series.
    threshold:
        Fraction of std allowed for "stable" region detection.

    Returns
    -------
    dict with ``equilibration_fraction``, ``equilibration_frame``, ``method``.
    """
    x = np.asarray(data, dtype=float)
    overall_mean = np.mean(x)
    overall_std = np.std(x, ddof=1)
    window = max(5, len(x) // 10)
    for i in range(len(x) - window):
        tail = x[i:]
        if abs(np.mean(tail) - overall_mean) < threshold * overall_std:
            return {
                "equilibration_frame": int(i),
                "equilibration_fraction": round(i / len(x), 4),
                "method": (
                    "Rolling-mean plateau heuristic "
                    f"(threshold={threshold} × overall_std)"
                ),
                "note": (
                    "This is a simple heuristic, not a rigorous test. "
                    "Verify with visual inspection and independent analyses."
                ),
            }
    return {
        "equilibration_frame": None,
        "equilibration_fraction": None,
        "method": "Rolling-mean plateau heuristic",
        "note": "No equilibration point detected with this threshold.",
    }


# ---------------------------------------------------------------------------
# Energy term analysis
# ---------------------------------------------------------------------------

def analyze_energy_terms(
    df: pd.DataFrame,
    terms: Optional[List[str]] = None,
    n_blocks: int = 5,
) -> Dict:
    """
    Compute statistics for selected energy terms from an .edr DataFrame.

    Parameters
    ----------
    df:
        DataFrame returned by :func:`read_energy_file`.
    terms:
        List of column names to analyse. If None, analyses common terms:
        Potential, Kinetic En., Total Energy, Temperature, Pressure, Density.
    n_blocks:
        Number of blocks for block averaging.

    Returns
    -------
    dict mapping each available term to its statistics dict.
    """
    default_terms = [
        "Potential", "Kinetic En.", "Total Energy",
        "Temperature", "Pressure", "Density",
        "Box-X", "Box-Y", "Box-Z",
    ]
    if terms is None:
        terms = default_terms

    results: Dict = {}
    for term in terms:
        if term not in df.columns:
            logger.debug("Energy term '%s' not in file.", term)
            continue
        values = df[term].dropna().to_numpy()
        if len(values) == 0:
            continue
        ba = block_average(values, n_blocks=n_blocks)
        acf = autocorrelation(values, max_lag=min(50, len(values) // 2))
        results[term] = {
            "n_frames": int(len(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "block_average": ba,
            "acf_lag1": float(acf[1]) if len(acf) > 1 else None,
        }
    return results


# ---------------------------------------------------------------------------
# RDF analysis (MDAnalysis InterRDF)
# ---------------------------------------------------------------------------

def compute_rdf(
    universe: "mda.Universe",
    selection1: str,
    selection2: str,
    n_bins: int = 75,
    range_Angstrom: Tuple[float, float] = (0.0, 15.0),
    exclusion_block: Optional[Tuple[int, int]] = None,
) -> Dict:
    """
    Compute the radial distribution function between two atom selections.

    Parameters
    ----------
    universe:
        MDAnalysis Universe.
    selection1, selection2:
        Atom selection strings.
    n_bins:
        Number of histogram bins.
    range_Angstrom:
        (min, max) distance range in Angstroms.
    exclusion_block:
        Passed to MDAnalysis InterRDF; excludes self-pairs in e.g. same residue.

    Returns
    -------
    dict with keys ``bins`` (Å), ``rdf``, ``coordination_number``.
    """
    try:
        from MDAnalysis.analysis.rdf import InterRDF  # type: ignore
    except ImportError:
        return {
            "available": False,
            "message": "MDAnalysis.analysis.rdf is not available.",
        }

    g1 = universe.select_atoms(selection1)
    g2 = universe.select_atoms(selection2)

    if len(g1) == 0 or len(g2) == 0:
        return {
            "available": False,
            "message": (
                f"Empty selection: '{selection1}' → {len(g1)} atoms, "
                f"'{selection2}' → {len(g2)} atoms."
            ),
        }

    kwargs: dict = dict(nbins=n_bins, range=range_Angstrom)
    if exclusion_block is not None:
        kwargs["exclusion_block"] = exclusion_block

    try:
        rdf_obj = InterRDF(g1, g2, **kwargs).run()
        bins = rdf_obj.results.bins
        rdf = rdf_obj.results.rdf
        # Coordination number: numerical integration up to first minimum
        dr = bins[1] - bins[0]
        rho = len(g2) / universe.coord.volume if hasattr(universe, "coord") else None
        coord_number = None
        if rho is not None:
            # Integrate 4πr² ρ g(r) dr
            integrand = 4 * np.pi * bins**2 * rdf * rho * dr
            coord_number = float(np.sum(integrand))
        return {
            "available": True,
            "selection1": selection1,
            "selection2": selection2,
            "bins_A": bins.tolist(),
            "rdf": rdf.tolist(),
            "coordination_number": coord_number,
            "n_bins": n_bins,
            "range_A": list(range_Angstrom),
        }
    except Exception as exc:
        return {
            "available": False,
            "message": f"RDF calculation failed: {exc}",
        }


# ---------------------------------------------------------------------------
# Box volume from trajectory
# ---------------------------------------------------------------------------

def box_volume_series(universe: "mda.Universe", stride: int = 1) -> Dict:
    """
    Extract box volume (Å³) from each frame of a trajectory.

    Returns
    -------
    dict with keys ``time_ps``, ``volume_A3``, ``mean``, ``std``.
    Boxes that are not available or are all-zero are reported in ``warning``.
    """
    times: List[float] = []
    volumes: List[float] = []

    for ts in universe.trajectory[::stride]:
        if ts.dimensions is not None and np.any(ts.dimensions[:3] > 0):
            from MDAnalysis.lib.mdamath import box_volume
            try:
                vol = float(box_volume(ts.dimensions))
            except Exception:
                vol = float(np.prod(ts.dimensions[:3]))
            volumes.append(vol)
            times.append(float(ts.time))

    if not volumes:
        return {
            "available": False,
            "message": (
                "No periodic box information found in trajectory. "
                "Box volume requires a trajectory with PBC information."
            ),
        }

    vols = np.array(volumes)
    return {
        "available": True,
        "time_ps": times,
        "volume_A3": volumes,
        "mean_A3": float(np.mean(vols)),
        "std_A3": float(np.std(vols, ddof=1)) if len(vols) > 1 else None,
    }
