"""
test_analysis.py – Tests for structural, thermodynamic, and kinetic analyses.

All tests use real MDAnalysis sample data or synthetic arrays.
No LLM API calls.
"""

from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Thermodynamics
# ---------------------------------------------------------------------------

class TestThermodynamics:
    def test_block_average_returns_mean(self):
        from src.molsim.thermodynamics import block_average
        data = np.arange(100.0)
        result = block_average(data, n_blocks=5)
        assert result["mean"] == pytest.approx(49.5, abs=0.1)
        assert len(result["block_means"]) == 5
        assert result["sem"] is not None

    def test_block_average_too_few_points(self):
        from src.molsim.thermodynamics import block_average
        result = block_average(np.array([1.0, 2.0]), n_blocks=5)
        assert result["mean"] == pytest.approx(1.5)
        assert "warning" in result

    def test_autocorrelation_returns_one_at_zero(self):
        from src.molsim.thermodynamics import autocorrelation
        data = np.sin(np.linspace(0, 4 * np.pi, 100))
        acf = autocorrelation(data)
        assert acf[0] == pytest.approx(1.0, abs=1e-9)

    def test_autocorrelation_too_short(self):
        from src.molsim.thermodynamics import autocorrelation
        acf = autocorrelation(np.array([1.0, 2.0]))
        assert len(acf) >= 1

    def test_equilibration_fraction_range(self):
        from src.molsim.thermodynamics import equilibration_fraction
        data = np.concatenate([np.linspace(0, 10, 50), 10 + np.random.default_rng(42).normal(0, 0.5, 50)])
        result = equilibration_fraction(data)
        if result["equilibration_frame"] is not None:
            assert 0 <= result["equilibration_fraction"] <= 1.0


# ---------------------------------------------------------------------------
# Dimensionality reduction
# ---------------------------------------------------------------------------

class TestDimensionalityReduction:
    def _make_X(self):
        rng = np.random.default_rng(42)
        return rng.standard_normal((50, 20))

    def test_pca_reduces_dimensions(self):
        from src.molsim.dimensionality_reduction import compute_pca
        X = self._make_X()
        result = compute_pca(X, n_components=5)
        assert result["scores"].shape == (50, 5)
        assert len(result["explained_variance_ratio"]) == 5
        assert sum(result["explained_variance_ratio"]) <= 1.001  # tolerance

    def test_pca_cumulative_variance_monotone(self):
        from src.molsim.dimensionality_reduction import compute_pca
        X = self._make_X()
        result = compute_pca(X)
        cv = result["cumulative_variance"]
        assert all(cv[i] <= cv[i + 1] + 1e-9 for i in range(len(cv) - 1))

    def test_pca_too_few_frames(self):
        from src.molsim.dimensionality_reduction import compute_pca
        with pytest.raises(ValueError):
            compute_pca(np.array([[1.0, 2.0]]))  # 1 frame

    def test_tica_valid(self):
        from src.molsim.dimensionality_reduction import compute_tica
        X = self._make_X()
        result = compute_tica(X, lag=5, n_components=3)
        assert result["available"] is True
        assert "scores" in result

    def test_tica_lag_too_large(self):
        from src.molsim.dimensionality_reduction import compute_tica
        X = self._make_X()
        result = compute_tica(X, lag=100)
        assert result["available"] is False

    def test_cluster_frames_kmeans(self):
        from src.molsim.dimensionality_reduction import cluster_frames
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal([0, 0], 0.3, (20, 2)),
                       rng.normal([3, 3], 0.3, (20, 2))])
        result = cluster_frames(X, method="kmeans", n_clusters=2)
        assert result["available"] is True
        assert result["n_clusters"] == 2
        assert len(result["labels"]) == 40

    def test_cluster_frames_too_few(self):
        from src.molsim.dimensionality_reduction import cluster_frames
        result = cluster_frames(np.array([[1.0, 2.0], [3.0, 4.0]]))
        assert result["available"] is False

    def test_free_energy_surface_1d(self):
        from src.molsim.dimensionality_reduction import free_energy_surface
        x = np.random.default_rng(0).standard_normal(200)
        fes = free_energy_surface(x)
        assert fes["dimensions"] == 1
        assert all(np.isfinite(v) or np.isnan(v) for v in fes["fes_kcal_mol"])

    def test_free_energy_surface_2d(self):
        from src.molsim.dimensionality_reduction import free_energy_surface
        rng = np.random.default_rng(0)
        x, y = rng.standard_normal(200), rng.standard_normal(200)
        fes = free_energy_surface(x, y)
        assert fes["dimensions"] == 2


# ---------------------------------------------------------------------------
# Kinetics
# ---------------------------------------------------------------------------

class TestKinetics:
    def _make_dtrajs(self):
        """Two independent discrete trajectories."""
        rng = np.random.default_rng(1)
        return [
            rng.integers(0, 3, 100),
            rng.integers(0, 3, 80),
        ]

    def test_transition_counts_shape(self):
        from src.molsim.kinetics import transition_counts
        segs = self._make_dtrajs()
        C = transition_counts(segs, n_states=3, lag=1)
        assert C.shape == (3, 3)
        assert C.sum() > 0

    def test_no_cross_segment_transitions(self):
        """Last frame of seg1 to first frame of seg2 must NOT be counted."""
        from src.molsim.kinetics import transition_counts
        seg1 = np.array([0, 0, 0])  # always state 0
        seg2 = np.array([2, 2, 2])  # always state 2
        C = transition_counts([seg1, seg2], n_states=3, lag=1)
        # No 0→2 transitions should appear
        assert C[0, 2] == 0

    def test_row_normalise(self):
        from src.molsim.kinetics import row_normalise
        C = np.array([[3.0, 1.0], [2.0, 2.0]])
        P = row_normalise(C)
        assert P[0, 0] == pytest.approx(0.75)
        assert P[0].sum() == pytest.approx(1.0)

    def test_implied_timescales_returns_correct_shape(self):
        from src.molsim.kinetics import implied_timescales
        segs = self._make_dtrajs()
        result = implied_timescales(segs, n_states=3, lag_times=[1, 2, 3], n_its=2)
        assert len(result["lag_times_frames"]) == 3
        assert len(result["its_ps"]) == 3
        assert "interpretation" in result

    def test_ck_test_structure(self):
        from src.molsim.kinetics import ck_test
        segs = self._make_dtrajs()
        result = ck_test(segs, n_states=3, lag=1, mlags=[1, 2])
        assert "assessment" in result
        assert len(result["multiples_tested"]) == 2

    def test_vamp_score_positive(self):
        from src.molsim.kinetics import vamp_score
        segs = self._make_dtrajs()
        result = vamp_score(segs, n_states=3, lag=1, r=2)
        assert result["vamp_score"] > 0

    def test_mfpt_shape(self):
        from src.molsim.kinetics import row_normalise, mean_first_passage_times, transition_counts
        segs = self._make_dtrajs()
        C = transition_counts(segs, n_states=3, lag=1)
        T = row_normalise(C)
        result = mean_first_passage_times(T)
        if result["available"]:
            mfpt = np.array(result["mfpt_frames"])
            assert mfpt.shape == (3, 3)


# ---------------------------------------------------------------------------
# Plotting (smoke tests – check return type, no rendering required)
# ---------------------------------------------------------------------------

class TestPlotting:
    def test_plot_rmsd_returns_figure(self):
        from src.molsim.plotting import plot_rmsd
        import plotly.graph_objects as go
        fig = plot_rmsd([0, 1, 2], [1.0, 1.5, 2.0])
        assert isinstance(fig, go.Figure)

    def test_plot_rg_returns_figure(self):
        from src.molsim.plotting import plot_rg
        import plotly.graph_objects as go
        fig = plot_rg([0, 1, 2], [15.0, 15.2, 15.4])
        assert isinstance(fig, go.Figure)

    def test_plot_rmsf_returns_figure(self):
        from src.molsim.plotting import plot_rmsf
        import plotly.graph_objects as go
        fig = plot_rmsf([1, 2, 3], [0.5, 1.2, 0.8])
        assert isinstance(fig, go.Figure)

    def test_plot_pca_scatter_returns_figure(self):
        from src.molsim.plotting import plot_pca_scatter
        import plotly.graph_objects as go
        scores = np.random.default_rng(0).standard_normal((30, 3))
        fig = plot_pca_scatter(scores)
        assert isinstance(fig, go.Figure)

    def test_plot_hbond_counts(self):
        from src.molsim.plotting import plot_hbond_counts
        import plotly.graph_objects as go
        fig = plot_hbond_counts([0, 1, 2], [10, 12, 9])
        assert isinstance(fig, go.Figure)

    def test_plot_replica_overlay(self):
        from src.molsim.plotting import plot_replica_rmsd_overlay
        import plotly.graph_objects as go
        replicas = [
            {"time_ps": [0, 1, 2], "rmsd_A": [1.0, 1.2, 1.1], "label": "rep1"},
            {"time_ps": [0, 1, 2], "rmsd_A": [1.5, 1.6, 1.4], "label": "rep2"},
        ]
        fig = plot_replica_rmsd_overlay(replicas)
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

class TestReporting:
    def test_structural_report_created(self, tmp_path):
        from src.molsim.reporting import generate_structural_report
        import src.molsim.reporting as rp_mod
        # Temporarily redirect reports dir
        original = rp_mod.REPORTS_DIR
        rp_mod.REPORTS_DIR = tmp_path

        try:
            summary = {
                "n_frames": 10, "mean_rmsd_A": 1.5, "sd_rmsd_A": 0.3,
                "min_rmsd_A": 0.5, "max_rmsd_A": 3.0,
                "mean_rg_A": 15.0, "sd_rg_A": 0.2,
                "min_rg_A": 14.5, "max_rg_A": 15.5,
            }
            corr = {"n_frames": 10, "pearson_correlation": 0.95}
            anom = {
                "method": "z-score", "threshold_sd": 2.0,
                "n_flagged_frames": 0, "flagged_frames": [],
                "interpretation_note": "test",
            }
            path = generate_structural_report(summary, corr, anom)
            assert path.exists()
            text = path.read_text()
            assert "RMSD" in text
            assert "angstrom" in text
        finally:
            rp_mod.REPORTS_DIR = original
