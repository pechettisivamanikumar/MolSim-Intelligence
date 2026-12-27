
from pathlib import Path

from src.molsim.report import generate_report


def test_report_is_generated():
    report_path = generate_report()

    assert report_path.exists()
    assert report_path.name == "simulation_analysis_report.md"


def test_report_contains_analysis_sections():
    report_path = generate_report()
    content = report_path.read_text(encoding="utf-8")

    assert "Dataset Overview" in content
    assert "RMSD Statistics" in content
    assert "Radius of Gyration Statistics" in content
    assert "RMSD-Rg Correlation" in content
    assert "Statistical Anomaly Screening" in content
    assert "Scientific Limitations" in content
    assert "Reproducibility" in content


def test_report_contains_correct_analysis_results():
    report_path = generate_report()
    content = report_path.read_text(encoding="utf-8")

    assert "Number of frames: 98" in content
    assert "Pearson correlation coefficient: 0.992604" in content
    assert "Frames flagged: 1" in content
    assert "-2.1492" in content
    assert "-1.5646" in content


def test_report_uses_ascii_compatible_units():
    report_path = generate_report()
    content = report_path.read_text(encoding="utf-8")

    assert "angstrom" in content
    assert "Ã…" not in content
    assert "â€”" not in content
