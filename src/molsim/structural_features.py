
from pathlib import Path

import MDAnalysis as mda
import pandas as pd
from MDAnalysis.analysis import align, rms
from MDAnalysisTests.datafiles import DCD, PSF


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def extract_structural_features():
    """Calculate frame-level and residue-level structural features."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load the sample molecular dynamics trajectory.
    mobile = mda.Universe(PSF, DCD)
    reference = mda.Universe(PSF, DCD)

    protein = mobile.select_atoms("protein")
    backbone = mobile.select_atoms("protein and backbone")
    alpha_carbons = mobile.select_atoms("protein and name CA")

    if len(backbone) == 0 or len(alpha_carbons) == 0:
        raise ValueError(
            "The trajectory must contain protein backbone and CA atoms."
        )

    print(f"Atoms: {len(protein)}")
    print(f"Residues: {len(protein.residues)}")
    print(f"Frames: {len(mobile.trajectory)}")
    print("Aligning trajectory to the reference structure...")

    # Align coordinates to remove overall translation and rotation.
    align.AlignTraj(
        mobile,
        reference,
        select="protein and backbone",
        in_memory=True,
    ).run()

    # Calculate backbone RMSD relative to reference frame zero.
    print("Calculating RMSD...")
    rmsd_analysis = rms.RMSD(
        mobile,
        reference,
        select="protein and backbone",
        ref_frame=0,
    ).run()

    rmsd_values = rmsd_analysis.results.rmsd

    # Calculate radius of gyration for each frame.
    print("Calculating radius of gyration...")
    frame_rows = []

    for ts, rmsd_row in zip(mobile.trajectory, rmsd_values):
        frame_rows.append(
            {
                "frame": int(ts.frame),
                "time_ps": float(ts.time),
                "rmsd_A": float(rmsd_row[2]),
                "rg_A": float(protein.radius_of_gyration()),
            }
        )

    frame_df = pd.DataFrame(frame_rows)

    # Calculate residue-level RMSF on aligned C-alpha coordinates.
    print("Calculating residue-level RMSF...")
    ca = mobile.select_atoms("protein and name CA")
    rmsf_analysis = rms.RMSF(ca).run()

    residue_df = pd.DataFrame(
        {
            "resid": ca.resids,
            "resname": ca.resnames,
            "rmsf_A": rmsf_analysis.results.rmsf,
        }
    )

    # Save reproducible, analysis-ready results.
    frame_path = OUTPUT_DIR / "structural_frame_features.csv"
    residue_path = OUTPUT_DIR / "residue_rmsf.csv"

    frame_df.to_csv(frame_path, index=False)
    residue_df.to_csv(residue_path, index=False)

    print("\nFrame-level feature summary:")
    print(frame_df[["rmsd_A", "rg_A"]].describe().round(4))

    print("\nMost flexible residues (top 10 RMSF):")
    print(
        residue_df.sort_values("rmsf_A", ascending=False)
        .head(10)
        .to_string(index=False)
    )

    print(f"\nSaved: {frame_path}")
    print(f"Saved: {residue_path}")

    return frame_df, residue_df


if __name__ == "__main__":
    extract_structural_features()
