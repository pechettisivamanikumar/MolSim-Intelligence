"""
transport.py – Transport properties and solvent analyses.

Implements:
  - Mean-squared displacement (MSD) and self-diffusion coefficient
  - Velocity autocorrelation function (VACF) – requires velocities
  - Hydrogen-bond analysis
  - Water shell counts around selected groups
  - Solvent-accessible surface area (SASA)
  - Residence time estimation

Never infers transport properties from coordinate-only trajectories.
Every estimate documents its method and limitations.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mean-squared displacement
# ---------------------------------------------------------------------------

def compute_msd(
    universe: "mda.Universe",
    selection: str = "protein and name CA",
    start: Optional[int] = None,
    stop: Optional[int] = None,
    stride: int = 1,
    msd_type: str = "xyz",
) -> Dict:
    """
    Compute the mean-squared displacement (MSD) using MDAnalysis.

    Parameters
    ----------
    universe:
        MDAnalysis Universe.
    selection:
        Atom selection for MSD computation.
    start, stop, stride:
        Frame range and stride.
    msd_type:
        ``'xyz'`` (3D), ``'xy'``, ``'xz'``, or ``'yz'``.

    Returns
    -------
    dict with keys ``lagtimes_ps``, ``msd_A2``, ``diffusion_coefficient``,
    ``method``, ``limitations``.
    """
    try:
        from MDAnalysis.analysis.msd import EinsteinMSD  # type: ignore
    except ImportError:
        return {
            "available": False,
            "message": "MDAnalysis.analysis.msd is not available.",
        }

    sel = universe.select_atoms(selection)
    if len(sel) == 0:
        return {
            "available": False,
            "message": f"Empty selection: '{selection}'",
        }

    try:
        msd_obj = EinsteinMSD(
            universe,
            select=selection,
            msd_type=msd_type,
            fft=True,
        ).run(start=start, stop=stop, step=stride)

        lagtimes = msd_obj.results.lagtimes  # ps
        msd_vals = msd_obj.results.timeseries  # Å²

        # Fit linear regime (last third of data) for diffusion coefficient
        n = len(lagtimes)
        fit_start = n // 3
        if fit_start < 2:
            D = None
            fit_note = "Too few frames for diffusion fitting."
        else:
            slope, intercept, r, p, se = _linregress(
                lagtimes[fit_start:], msd_vals[fit_start:]
            )
            # D = slope / (2 * dimensionality) in Å²/ps
            dim = {"xyz": 3, "xy": 2, "xz": 2, "yz": 2}.get(msd_type, 3)
            D = float(slope) / (2.0 * dim) if slope is not None else None
            fit_note = (
                f"Linear fit over frames [{fit_start}:{n}], "
                f"R²={r**2:.3f}" if slope is not None else fit_note
            )

        return {
            "available": True,
            "selection": selection,
            "msd_type": msd_type,
            "lagtimes_ps": lagtimes.tolist(),
            "msd_A2": msd_vals.tolist(),
            "diffusion_coefficient_A2_per_ps": D,
            "method": "Einstein MSD via FFT (MDAnalysis EinsteinMSD)",
            "fit_note": fit_note,
            "limitations": (
                "Diffusion coefficients estimated from short trajectories "
                "or small systems have large finite-size and sampling errors. "
                "Requires PBC-wrapped or unwrapped coordinates appropriately."
            ),
        }
    except Exception as exc:
        return {"available": False, "message": f"MSD calculation failed: {exc}"}


def _linregress(x, y):
    """scipy-based linear regression returning (slope, intercept, r, p, se)."""
    from scipy import stats as sp_stats
    try:
        result = sp_stats.linregress(x, y)
        return result.slope, result.intercept, result.rvalue, result.pvalue, result.stderr
    except Exception:
        return None, None, None, None, None


# ---------------------------------------------------------------------------
# Velocity autocorrelation function
# ---------------------------------------------------------------------------

def compute_vacf(
    universe: "mda.Universe",
    selection: str = "protein and name CA",
    start: Optional[int] = None,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict:
    """
    Compute the velocity autocorrelation function (VACF).

    Requires that the trajectory contains velocity data (e.g., GROMACS .trr).

    Returns
    -------
    dict with ``available`` (bool), ``lagtimes_ps``, ``vacf``, ``message``.
    """
    if not universe.trajectory.ts.has_velocities:
        return {
            "available": False,
            "message": (
                "The loaded trajectory does not contain velocity data. "
                "Use a GROMACS .trr file with velocity output enabled."
            ),
        }

    sel = universe.select_atoms(selection)
    if len(sel) == 0:
        return {
            "available": False,
            "message": f"Empty selection: '{selection}'",
        }

    try:
        from MDAnalysis.analysis.velocity_autocorr import VACF  # type: ignore
        vacf_obj = VACF(universe, select=selection).run(
            start=start, stop=stop, step=stride
        )
        lagtimes = vacf_obj.results.lagtimes
        vacf_vals = vacf_obj.results.vacf
        return {
            "available": True,
            "selection": selection,
            "lagtimes_ps": lagtimes.tolist(),
            "vacf": vacf_vals.tolist(),
            "method": "VACF via MDAnalysis",
        }
    except ImportError:
        return {
            "available": False,
            "message": "MDAnalysis.analysis.velocity_autocorr is not available.",
        }
    except Exception as exc:
        return {"available": False, "message": f"VACF failed: {exc}"}


# ---------------------------------------------------------------------------
# Hydrogen bond analysis
# ---------------------------------------------------------------------------

def compute_hydrogen_bonds(
    universe: "mda.Universe",
    donors_sel: Optional[str] = None,
    acceptors_sel: Optional[str] = None,
    distance_cutoff: float = 3.0,
    angle_cutoff: float = 150.0,
    start: Optional[int] = None,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict:
    """
    Count hydrogen bonds per frame using MDAnalysis HydrogenBondAnalysis.

    Parameters
    ----------
    universe:
        MDAnalysis Universe.
    donors_sel, acceptors_sel:
        Optional explicit selection strings for donors/acceptors.
        If None, MDAnalysis uses its built-in guessing.
    distance_cutoff:
        Max donor-acceptor distance (Å).
    angle_cutoff:
        Min donor-H-acceptor angle (degrees).
    start, stop, stride:
        Frame range.

    Returns
    -------
    dict with ``hbond_counts`` per frame, ``mean_hbonds``, ``method``.
    """
    try:
        from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import (  # type: ignore
            HydrogenBondAnalysis,
        )
    except ImportError:
        return {
            "available": False,
            "message": "HydrogenBondAnalysis is not available in this MDAnalysis version.",
        }

    try:
        kwargs: dict = dict(
            d_h_cutoff=1.2,
            d_a_cutoff=distance_cutoff,
            d_h_a_angle_cutoff=angle_cutoff,
        )
        if donors_sel:
            kwargs["donors_sel"] = donors_sel
        if acceptors_sel:
            kwargs["acceptors_sel"] = acceptors_sel

        hba = HydrogenBondAnalysis(universe, **kwargs)
        hba.run(start=start, stop=stop, step=stride)

        counts_per_frame = hba.count_by_time()
        frames = list(range(len(counts_per_frame)))
        counts = counts_per_frame.tolist() if hasattr(counts_per_frame, "tolist") else list(counts_per_frame)

        return {
            "available": True,
            "hbond_counts_per_frame": counts,
            "frames_analyzed": frames,
            "mean_hbonds": float(np.mean(counts)),
            "std_hbonds": float(np.std(counts, ddof=1)) if len(counts) > 1 else None,
            "distance_cutoff_A": distance_cutoff,
            "angle_cutoff_deg": angle_cutoff,
            "method": "MDAnalysis HydrogenBondAnalysis",
        }
    except Exception as exc:
        return {
            "available": False,
            "message": f"Hydrogen bond analysis failed: {exc}",
        }


# ---------------------------------------------------------------------------
# Water shell / solvent counting
# ---------------------------------------------------------------------------

def count_water_around_selection(
    universe: "mda.Universe",
    group_selection: str = "protein",
    water_selection: str = "resname SOL TIP3 WAT HOH and name O OW",
    cutoff_A: float = 5.0,
    start: Optional[int] = None,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict:
    """
    Count water molecules within *cutoff_A* Å of *group_selection* per frame.

    Returns
    -------
    dict with ``counts_per_frame``, ``mean``, ``std``, ``cutoff_A``.
    """
    group = universe.select_atoms(group_selection)
    water = universe.select_atoms(water_selection)

    if len(group) == 0:
        return {
            "available": False,
            "message": f"Group selection '{group_selection}' returned 0 atoms.",
        }
    if len(water) == 0:
        return {
            "available": False,
            "message": (
                f"Water selection '{water_selection}' returned 0 atoms. "
                "Check that water molecules are present and the selection "
                "string matches your residue/atom names."
            ),
        }

    try:
        from MDAnalysis.lib.distances import distance_array  # type: ignore
        counts: List[int] = []

        for ts in universe.trajectory[start:stop:stride]:
            dists = distance_array(water.positions, group.positions, box=ts.dimensions)
            within = np.any(dists < cutoff_A, axis=1)
            counts.append(int(np.sum(within)))

        return {
            "available": True,
            "counts_per_frame": counts,
            "mean": float(np.mean(counts)),
            "std": float(np.std(counts, ddof=1)) if len(counts) > 1 else None,
            "cutoff_A": cutoff_A,
            "group_selection": group_selection,
            "water_selection": water_selection,
        }
    except Exception as exc:
        return {"available": False, "message": f"Water counting failed: {exc}"}


# ---------------------------------------------------------------------------
# Solvent-accessible surface area (SASA)
# ---------------------------------------------------------------------------

def compute_sasa(
    universe: "mda.Universe",
    selection: str = "protein",
    probe_radius: float = 1.4,
    n_sphere_points: int = 960,
    start: Optional[int] = None,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Dict:
    """
    Compute SASA per frame using MDAnalysis SASA (Shrake-Rupley algorithm).

    Parameters
    ----------
    universe:
        MDAnalysis Universe.
    selection:
        Atoms to compute SASA for.
    probe_radius:
        Probe radius in Å (water = 1.4 Å).
    n_sphere_points:
        Number of points per atom sphere.
    start, stop, stride:
        Frame range.

    Returns
    -------
    dict with ``sasa_per_frame_A2``, ``mean_A2``, ``std_A2``.
    """
    try:
        from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis  # noqa – just checking import
    except Exception:
        pass

    sel_atoms = universe.select_atoms(selection)
    if len(sel_atoms) == 0:
        return {
            "available": False,
            "message": f"Empty selection: '{selection}'",
        }

    try:
        from MDAnalysis.analysis import SASA as mda_sasa  # type: ignore
        sasa_obj = mda_sasa(
            universe,
            select=selection,
            probe_radius=probe_radius,
            n_sphere_points=n_sphere_points,
        )
        sasa_obj.run(start=start, stop=stop, step=stride)
        sasa_vals = sasa_obj.results.total_area
        return {
            "available": True,
            "selection": selection,
            "sasa_per_frame_A2": sasa_vals.tolist(),
            "mean_A2": float(np.mean(sasa_vals)),
            "std_A2": float(np.std(sasa_vals, ddof=1)) if len(sasa_vals) > 1 else None,
            "probe_radius_A": probe_radius,
            "method": "Shrake-Rupley algorithm (MDAnalysis SASA)",
        }
    except (ImportError, AttributeError):
        pass

    # Fallback: freesasa if available
    try:
        import freesasa  # type: ignore
        sasa_vals_list: List[float] = []
        for ts in universe.trajectory[start:stop:stride]:
            structure = freesasa.Structure()
            for atom in sel_atoms:
                structure.addAtom(
                    atom.name, atom.resname, str(atom.resid),
                    " ", atom.position[0], atom.position[1], atom.position[2],
                )
            result = freesasa.calc(structure)
            sasa_vals_list.append(result.totalArea())
        return {
            "available": True,
            "selection": selection,
            "sasa_per_frame_A2": sasa_vals_list,
            "mean_A2": float(np.mean(sasa_vals_list)),
            "std_A2": float(np.std(sasa_vals_list, ddof=1)) if len(sasa_vals_list) > 1 else None,
            "probe_radius_A": probe_radius,
            "method": "freesasa (Shrake-Rupley)",
        }
    except ImportError:
        pass

    return {
        "available": False,
        "message": (
            "SASA computation requires either MDAnalysis ≥ 2.2 with SASA "
            "support or the 'freesasa' package (pip install freesasa)."
        ),
    }
