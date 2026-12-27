
import pytest

from src.molsim.tools import (
    get_simulation_summary,
    get_rmsd_rg_correlation,
    detect_structural_anomalies,
)


def test_simulation_summary():
    result = get_simulation_summary()

    assert result["n_frames"] == 98
    assert result["mean_rmsd_A"] == pytest.approx(4.394245, abs=1e-5)
    assert result["mean_rg_A"] == pytest.approx(18.265496, abs=1e-5)


def test_rmsd_rg_correlation():
    result = get_rmsd_rg_correlation()

    assert result["n_frames"] == 98
    assert result["pearson_correlation"] == pytest.approx(
        0.9926045, abs=1e-6
    )


def test_anomaly_detection():
    result = detect_structural_anomalies(threshold=2.0)

    assert result["n_flagged_frames"] == 1

    frame = result["flagged_frames"][0]

    assert frame["frame"] == 0
    assert frame["rmsd_z_score"] == pytest.approx(-2.149170, abs=1e-5)
    assert frame["rg_z_score"] == pytest.approx(-1.564567, abs=1e-5)
    assert frame["flagged_metrics"] == ["RMSD"]


def test_anomaly_detection_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="threshold must be greater than zero"):
        detect_structural_anomalies(threshold=0)


def test_anomaly_detection_rejects_negative_threshold():
    with pytest.raises(ValueError, match="threshold must be greater than zero"):
        detect_structural_anomalies(threshold=-1)
