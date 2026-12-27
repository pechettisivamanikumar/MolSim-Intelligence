"""
test_trajectory.py – Tests for the trajectory loading layer.
"""

from __future__ import annotations

from pathlib import Path
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample_config():
    from MDAnalysisTests.datafiles import DCD, PSF
    from src.molsim.trajectory import TrajectoryConfig
    return TrajectoryConfig(
        topology=PSF,
        trajectory=DCD,
        label="test_adk",
        atom_selection="protein",
        stride=1,
    )


# ---------------------------------------------------------------------------
# TrajectoryConfig validation
# ---------------------------------------------------------------------------

class TestTrajectoryConfig:
    def test_load_sample_trajectory(self):
        from src.molsim.trajectory import load_trajectory
        loaded = load_trajectory(_sample_config())
        assert loaded.n_atoms_total > 0
        assert loaded.n_frames > 0
        assert loaded.n_atoms_selection > 0
        assert loaded.universe is not None

    def test_metadata_keys(self):
        from src.molsim.trajectory import load_trajectory
        loaded = load_trajectory(_sample_config())
        required_keys = {
            "topology_file", "trajectory_file", "n_frames_total",
            "n_frames_selected", "stride", "atom_selection",
        }
        assert required_keys.issubset(loaded.metadata.keys())

    def test_invalid_topology_raises(self, tmp_path):
        from src.molsim.trajectory import TrajectoryConfig, load_trajectory
        cfg = TrajectoryConfig(topology=str(tmp_path / "nonexistent.psf"))
        with pytest.raises(FileNotFoundError):
            load_trajectory(cfg)

    def test_invalid_selection_raises(self):
        from src.molsim.trajectory import load_trajectory
        cfg = _sample_config()
        cfg.atom_selection = "resname ZZZNOTEXIST"
        with pytest.raises(ValueError, match="returned 0 atoms"):
            load_trajectory(cfg)

    def test_invalid_stride_raises(self):
        from src.molsim.trajectory import load_trajectory
        cfg = _sample_config()
        cfg.stride = 0
        with pytest.raises(ValueError, match="stride must be >= 1"):
            load_trajectory(cfg)

    def test_stride_reduces_frame_count(self):
        from src.molsim.trajectory import load_trajectory
        cfg = _sample_config()
        full = load_trajectory(cfg)

        cfg2 = _sample_config()
        cfg2.stride = 2
        strided = load_trajectory(cfg2)

        assert strided.n_frames < full.n_frames

    def test_start_stop_frame(self):
        from src.molsim.trajectory import load_trajectory
        cfg = _sample_config()
        full = load_trajectory(cfg)
        n = full.n_frames

        cfg2 = _sample_config()
        cfg2.start_frame = 0
        cfg2.stop_frame = n // 2
        partial = load_trajectory(cfg2)

        assert partial.n_frames == n // 2

    def test_load_sample_helper(self):
        from src.molsim.trajectory import load_sample_trajectory
        loaded = load_sample_trajectory()
        assert loaded.n_frames >= 10
        assert loaded.config.label == "sample_adk"

    def test_iter_frames(self):
        from src.molsim.trajectory import load_trajectory
        cfg = _sample_config()
        cfg.stride = 5
        loaded = load_trajectory(cfg)
        frames = list(loaded.iter_frames())
        assert len(frames) == loaded.n_frames


# ---------------------------------------------------------------------------
# Multi-replica loader
# ---------------------------------------------------------------------------

class TestMultiReplicaLoader:
    def test_loads_valid_replicas(self):
        from src.molsim.trajectory import load_replicas
        configs = [_sample_config(), _sample_config()]
        replicas = load_replicas(configs)
        assert len(replicas) == 2

    def test_skips_invalid_replica(self, tmp_path):
        from src.molsim.trajectory import TrajectoryConfig, load_replicas
        good = _sample_config()
        bad = TrajectoryConfig(topology=str(tmp_path / "missing.psf"))
        replicas = load_replicas([good, bad])
        assert len(replicas) == 1  # bad skipped


# ---------------------------------------------------------------------------
# Energy file validation
# ---------------------------------------------------------------------------

class TestEnergyFileValidation:
    def test_missing_file_returns_available_false(self, tmp_path):
        from src.molsim.trajectory import validate_energy_file
        result = validate_energy_file(str(tmp_path / "nosuch.edr"))
        assert result["available"] is False
