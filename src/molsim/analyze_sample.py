
from pathlib import Path
import hashlib
import json

import duckdb
import MDAnalysis as mda
import pandas as pd
from MDAnalysis.analysis.rms import RMSD
from MDAnalysisTests.datafiles import DCD, PSF

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

CACHE = PROCESSED / "sample_metrics.parquet"
CSV = PROCESSED / "sample_metrics.csv"
MANIFEST = PROCESSED / "sample_manifest.json"
DATABASE = OUTPUTS / "molsim.duckdb"

VERSION = "1.0"


def fingerprint():
    digest = hashlib.sha256()

    for filename in (PSF, DCD):
        path = Path(filename)
        digest.update(str(path.resolve()).encode())
        digest.update(str(path.stat().st_size).encode())
        digest.update(str(path.stat().st_mtime_ns).encode())

    digest.update(VERSION.encode())
    return digest.hexdigest()


def analyze():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    key = fingerprint()

    # Reuse results if the input data has not changed.
    if CACHE.exists() and MANIFEST.exists():
        metadata = json.loads(
            MANIFEST.read_text(encoding="utf-8")
        )

        if metadata.get("fingerprint") == key:
            print("Using saved results. No recalculation needed.")
            return pd.read_parquet(CACHE)

    print("Loading public molecular dynamics dataset...")
    universe = mda.Universe(PSF, DCD)
    protein = universe.select_atoms("protein")

    if len(protein) == 0:
        raise ValueError("No protein atoms found.")

    print(f"Trajectory frames: {len(universe.trajectory)}")
    print("Calculating backbone RMSD...")

    rmsd = RMSD(
        universe,
        select="backbone",
        ref_frame=0,
    ).run()

    rmsd_values = rmsd.results.rmsd[:, 2]

    print("Calculating radius of gyration...")
    times = []
    rg_values = []

    for ts in universe.trajectory:
        times.append(float(ts.time))
        rg_values.append(float(protein.radius_of_gyration()))

    df = pd.DataFrame({
        "frame": range(len(times)),
        "time_ps": times,
        "rmsd_A": rmsd_values,
        "rg_A": rg_values,
    })

    df.to_parquet(CACHE, index=False)
    df.to_csv(CSV, index=False)

    MANIFEST.write_text(
        json.dumps({
            "fingerprint": key,
            "analysis_version": VERSION,
            "frames": len(df),
            "metrics": ["backbone RMSD", "radius of gyration"],
        }, indent=2),
        encoding="utf-8",
    )

    with duckdb.connect(str(DATABASE)) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS sample_metrics (
                frame INTEGER,
                time_ps DOUBLE,
                rmsd_A DOUBLE,
                rg_A DOUBLE
            )
        """)
        con.execute("DELETE FROM sample_metrics")
        con.execute(
            "INSERT INTO sample_metrics "
            "SELECT * FROM read_parquet(?)",
            [str(CACHE)],
        )

    print("Analysis results saved successfully.")
    return df


if __name__ == "__main__":
    results = analyze()

    print("\nFirst five frames:")
    print(results.head().to_string(index=False))

    print("\nSummary statistics:")
    print(results[["rmsd_A", "rg_A"]].describe().round(3))

    print("\nSaved files:")
    print(CSV)
    print(CACHE)
    print(DATABASE)
