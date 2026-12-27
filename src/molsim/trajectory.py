"""
trajectory.py – Universal MD input and trajectory-loading layer.

Supports GROMACS (.xtc, .trr, .tpr, .gro), .pdb, PSF/DCD, and any format
supported by MDAnalysis. Validates topology, trajectory, frame counts, atom
counts, and provides configurable frame stride and atom selections.

Never assumes every format contains all the data needed for every analysis.
Energy data is handled separately from coordinate trajectories.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

import MDAnalysis as mda
from MDAnalysis.analysis import align

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TrajectoryConfig:
    """Parameters describing a single trajectory segment or replica."""

    topology: str
    """Topology file path (PSF, PDB, TPR, GRO, …)."""

    trajectory: Optional[str] = None
    """Coordinate trajectory path (DCD, XTC, TRR, …).
    May be None for single-frame topologies such as PDB or GRO."""

    label: str = "replica_0"
    """Human-readable label for this trajectory / replica."""

    atom_selection: str = "protein"
    """MDAnalysis selection string applied for analyses."""

    stride: int = 1
    """Read every Nth frame (1 = every frame)."""

    start_frame: Optional[int] = None
    """First frame to include (inclusive, 0-based). None = from the beginning."""

    stop_frame: Optional[int] = None
    """Last frame to include (exclusive). None = to the end."""


@dataclass
class LoadedTrajectory:
    """A validated, ready-to-use MDAnalysis Universe plus metadata."""

    universe: mda.Universe
    config: TrajectoryConfig
    n_frames: int
    n_atoms_total: int
    n_atoms_selection: int
    time_unit: str
    has_velocities: bool
    has_forces: bool
    metadata: dict = field(default_factory=dict)

    def iter_frames(self) -> Iterator[mda.coordinates.base.Timestep]:
        """Iterate over frames respecting stride and start/stop."""
        cfg = self.config
        for ts in self.universe.trajectory[
            cfg.start_frame : cfg.stop_frame : cfg.stride
        ]:
            yield ts


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _check_file_exists(path: str, role: str) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{role} not found: {path}")
    if p.stat().st_size == 0:
        raise ValueError(f"{role} is empty (0 bytes): {path}")
    return p


def _supported_topology_extensions() -> set:
    return {
        ".psf", ".pdb", ".gro", ".tpr", ".mol2", ".prmtop",
        ".parm7", ".xyz", ".crd", ".cor", ".cif",
    }


def _supported_trajectory_extensions() -> set:
    return {
        ".dcd", ".xtc", ".trr", ".nc", ".ncdf", ".crd", ".lammpsdump",
        ".trz", ".dms", ".h5md", ".xyz", ".gsd",
    }


def _guess_format(path: Path) -> str:
    return path.suffix.lower()


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

def load_trajectory(config: TrajectoryConfig) -> LoadedTrajectory:
    """
    Validate and load a trajectory according to *config*.

    Parameters
    ----------
    config:
        A :class:`TrajectoryConfig` describing topology, optional trajectory,
        atom selection and frame stride.

    Returns
    -------
    LoadedTrajectory
        Validated universe and derived metadata.

    Raises
    ------
    FileNotFoundError
        If a specified file does not exist.
    ValueError
        If the format is incompatible, the selection is empty, or the
        frame range is invalid.
    """
    # -- Validate files --
    topo_path = _check_file_exists(config.topology, "Topology")
    traj_path: Optional[Path] = None

    if config.trajectory is not None:
        traj_path = _check_file_exists(config.trajectory, "Trajectory")

    # -- Warn about known limitations --
    topo_ext = _guess_format(topo_path)
    if topo_ext not in _supported_topology_extensions():
        logger.warning(
            "Topology extension '%s' is not in the known list; "
            "MDAnalysis will attempt to auto-detect the format.",
            topo_ext,
        )

    if traj_path is not None:
        traj_ext = _guess_format(traj_path)
        if traj_ext not in _supported_trajectory_extensions():
            logger.warning(
                "Trajectory extension '%s' is not in the known list; "
                "MDAnalysis will attempt to auto-detect the format.",
                traj_ext,
            )

    # -- Load Universe --
    try:
        if traj_path is not None:
            u = mda.Universe(str(topo_path), str(traj_path))
        else:
            u = mda.Universe(str(topo_path))
    except Exception as exc:
        raise ValueError(
            f"MDAnalysis failed to load topology='{config.topology}' "
            f"trajectory='{config.trajectory}': {exc}"
        ) from exc

    # -- Validate atom selection --
    try:
        sel = u.select_atoms(config.atom_selection)
    except Exception as exc:
        raise ValueError(
            f"Invalid atom selection '{config.atom_selection}': {exc}"
        ) from exc

    if len(sel) == 0:
        raise ValueError(
            f"Atom selection '{config.atom_selection}' returned 0 atoms. "
            "Check your selection string and ensure the topology contains "
            "matching atoms."
        )

    # -- Validate stride --
    if config.stride < 1:
        raise ValueError(f"stride must be >= 1, got {config.stride}")

    # -- Validate frame range --
    n_total = len(u.trajectory)
    start = config.start_frame if config.start_frame is not None else 0
    stop = config.stop_frame if config.stop_frame is not None else n_total

    if start < 0 or start >= n_total:
        raise ValueError(
            f"start_frame={start} is outside [0, {n_total - 1}]"
        )
    if stop > n_total:
        raise ValueError(
            f"stop_frame={stop} exceeds trajectory length {n_total}"
        )
    if stop <= start:
        raise ValueError(
            f"stop_frame={stop} must be > start_frame={start}"
        )

    n_frames_selected = len(range(start, stop, config.stride))

    # -- Detect available data --
    try:
        u.trajectory[0]
        has_velocities = u.trajectory.ts.has_velocities
        has_forces = u.trajectory.ts.has_forces
    except Exception:
        has_velocities = False
        has_forces = False

    # -- Detect time unit (best effort) --
    try:
        time_unit = u.trajectory.units.get("time", "unknown")
        if time_unit is None:
            time_unit = "unknown"
    except AttributeError:
        time_unit = "unknown"

    meta = {
        "topology_file": str(topo_path.resolve()),
        "trajectory_file": str(traj_path.resolve()) if traj_path else None,
        "n_atoms_total": len(u.atoms),
        "n_residues": len(u.residues),
        "n_segments": len(u.segments),
        "n_frames_total": n_total,
        "n_frames_selected": n_frames_selected,
        "stride": config.stride,
        "start_frame": start,
        "stop_frame": stop,
        "atom_selection": config.atom_selection,
        "n_atoms_selection": len(sel),
        "has_velocities": has_velocities,
        "has_forces": has_forces,
        "time_unit": time_unit,
        "label": config.label,
    }

    logger.info(
        "Loaded '%s': %d atoms, %d frames selected (stride=%d), "
        "velocities=%s, forces=%s, time_unit=%s",
        config.label,
        len(u.atoms),
        n_frames_selected,
        config.stride,
        has_velocities,
        has_forces,
        time_unit,
    )

    return LoadedTrajectory(
        universe=u,
        config=config,
        n_frames=n_frames_selected,
        n_atoms_total=len(u.atoms),
        n_atoms_selection=len(sel),
        time_unit=time_unit,
        has_velocities=has_velocities,
        has_forces=has_forces,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Multi-replica loader
# ---------------------------------------------------------------------------

def load_replicas(configs: Sequence[TrajectoryConfig]) -> List[LoadedTrajectory]:
    """
    Load multiple trajectory replicas or segments.

    Parameters
    ----------
    configs:
        One :class:`TrajectoryConfig` per replica.

    Returns
    -------
    list of :class:`LoadedTrajectory`
        Successfully loaded replicas. Failed replicas are logged and skipped.
    """
    replicas: List[LoadedTrajectory] = []
    for cfg in configs:
        try:
            loaded = load_trajectory(cfg)
            replicas.append(loaded)
        except (FileNotFoundError, ValueError) as exc:
            logger.error("Skipping replica '%s': %s", cfg.label, exc)
    return replicas


# ---------------------------------------------------------------------------
# Sample data helper (MDAnalysisTests – always available)
# ---------------------------------------------------------------------------

def load_sample_trajectory() -> LoadedTrajectory:
    """
    Load the built-in MDAnalysisTests sample trajectory (ADK adenylate kinase).

    This is a software-test trajectory, not a research benchmark.
    It is always available because MDAnalysisTests is installed.
    """
    from MDAnalysisTests.datafiles import DCD, PSF  # type: ignore

    cfg = TrajectoryConfig(
        topology=PSF,
        trajectory=DCD,
        label="sample_adk",
        atom_selection="protein",
        stride=1,
    )
    return load_trajectory(cfg)


# ---------------------------------------------------------------------------
# Energy file helper (separate from coordinate trajectories)
# ---------------------------------------------------------------------------

def validate_energy_file(energy_path: str) -> dict:
    """
    Validate and describe a GROMACS .edr energy file.

    Requires the ``panedr`` package.  Returns a dict with keys
    ``available`` (bool) and ``message`` (str), plus ``columns`` if successful.
    """
    path = Path(energy_path)

    if not path.exists():
        return {
            "available": False,
            "message": f"Energy file not found: {energy_path}",
        }

    try:
        import panedr  # type: ignore

        df = panedr.edr_to_df(str(path))
        return {
            "available": True,
            "path": str(path.resolve()),
            "n_frames": len(df),
            "columns": list(df.columns),
            "message": f"Loaded {len(df)} energy frames, {len(df.columns)} properties.",
        }
    except ImportError:
        return {
            "available": False,
            "message": (
                "panedr is not installed. Install it with "
                "'pip install panedr' to read .edr energy files."
            ),
        }
    except Exception as exc:
        return {
            "available": False,
            "message": f"Failed to read energy file: {exc}",
        }
