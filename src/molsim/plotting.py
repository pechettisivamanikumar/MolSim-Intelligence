"""
plotting.py – Publication-quality reusable plotting functions.

All functions return Plotly figures or save Matplotlib figures to disk,
depending on the context (dashboard vs. report).

Supported plots:
  - RMSD / RMSF / Rg time series
  - RMSD vs Rg scatter
  - RMSD distribution
  - Contact maps
  - Hydrogen bond counts
  - SASA time series
  - Energy and thermodynamic properties
  - PCA / TICA scatter and free-energy surfaces
  - Cluster populations and transition matrices
  - Implied timescale plots
  - RDF and MSD
  - Replica comparison overlays

All plots use only actual analysis output (no fabricated data).
Figures are saved in PNG and SVG formats when a path is provided.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "figures"


def _save(fig: "go.Figure", name: str, out_dir: Optional[Path] = None) -> None:
    """Save a Plotly figure as PNG and SVG if kaleido is available."""
    d = out_dir or OUTPUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    try:
        fig.write_image(str(d / f"{name}.png"), width=1200, height=600)
        fig.write_image(str(d / f"{name}.svg"), width=1200, height=600)
        logger.info("Saved figure: %s/{.png,.svg}", d / name)
    except Exception as exc:
        logger.debug("Could not save figure '%s': %s", name, exc)


# ---------------------------------------------------------------------------
# Time-series plots
# ---------------------------------------------------------------------------

def plot_rmsd(
    time_ps: Sequence[float],
    rmsd_A: Sequence[float],
    label: str = "RMSD",
    title: str = "Backbone RMSD over time",
    save_name: Optional[str] = None,
) -> go.Figure:
    """Line plot of RMSD vs time."""
    fig = px.line(
        x=list(time_ps),
        y=list(rmsd_A),
        labels={"x": "Time (ps)", "y": "RMSD (Å)"},
        title=title,
    )
    fig.data[0].name = label
    fig.update_layout(hovermode="x unified", template="plotly_dark")
    if save_name:
        _save(fig, save_name)
    return fig


def plot_rg(
    time_ps: Sequence[float],
    rg_A: Sequence[float],
    label: str = "Rg",
    title: str = "Radius of gyration over time",
    save_name: Optional[str] = None,
) -> go.Figure:
    """Line plot of radius of gyration vs time."""
    fig = px.line(
        x=list(time_ps),
        y=list(rg_A),
        labels={"x": "Time (ps)", "y": "Rg (Å)"},
        title=title,
        color_discrete_sequence=["#f97316"],
    )
    fig.data[0].name = label
    fig.update_layout(hovermode="x unified", template="plotly_dark")
    if save_name:
        _save(fig, save_name)
    return fig


def plot_rmsf(
    resids: Sequence[int],
    rmsf_A: Sequence[float],
    resnames: Optional[Sequence[str]] = None,
    title: str = "Residue RMSF",
    save_name: Optional[str] = None,
) -> go.Figure:
    """Bar chart of per-residue RMSF."""
    hover = [f"{r} {n}" for r, n in zip(resids, resnames)] if resnames else list(resids)
    fig = px.bar(
        x=list(resids),
        y=list(rmsf_A),
        labels={"x": "Residue ID", "y": "RMSF (Å)"},
        title=title,
        color=list(rmsf_A),
        color_continuous_scale="Viridis",
    )
    fig.update_layout(template="plotly_dark", coloraxis_showscale=True)
    if save_name:
        _save(fig, save_name)
    return fig


def plot_rmsd_rg_scatter(
    rmsd_A: Sequence[float],
    rg_A: Sequence[float],
    color: Optional[Sequence] = None,
    color_label: str = "Cluster",
    title: str = "RMSD vs Radius of gyration",
    save_name: Optional[str] = None,
) -> go.Figure:
    """Scatter plot of RMSD vs Rg, optionally coloured by cluster or time."""
    fig = px.scatter(
        x=list(rmsd_A),
        y=list(rg_A),
        color=list(color) if color is not None else None,
        labels={"x": "RMSD (Å)", "y": "Rg (Å)", "color": color_label},
        title=title,
        color_continuous_scale="Plasma",
    )
    fig.update_traces(marker_size=4, marker_opacity=0.7)
    fig.update_layout(template="plotly_dark")
    if save_name:
        _save(fig, save_name)
    return fig


def plot_rmsd_distribution(
    rmsd_A: Sequence[float],
    n_bins: int = 30,
    title: str = "RMSD distribution",
    save_name: Optional[str] = None,
) -> go.Figure:
    """Histogram of RMSD values."""
    fig = px.histogram(
        x=list(rmsd_A),
        nbins=n_bins,
        labels={"x": "RMSD (Å)", "y": "Count"},
        title=title,
        color_discrete_sequence=["#6366f1"],
    )
    fig.update_layout(template="plotly_dark")
    if save_name:
        _save(fig, save_name)
    return fig


# ---------------------------------------------------------------------------
# Contact maps
# ---------------------------------------------------------------------------

def plot_contact_map(
    contact_matrix: np.ndarray,
    residue_ids: Optional[Sequence[int]] = None,
    title: str = "Contact map",
    save_name: Optional[str] = None,
) -> go.Figure:
    """Heatmap of a contact or distance matrix."""
    labels = list(residue_ids) if residue_ids is not None else list(range(contact_matrix.shape[0]))
    fig = px.imshow(
        contact_matrix,
        x=labels,
        y=labels,
        color_continuous_scale="Blues",
        title=title,
        aspect="auto",
    )
    fig.update_layout(template="plotly_dark")
    if save_name:
        _save(fig, save_name)
    return fig


# ---------------------------------------------------------------------------
# Hydrogen bonds and SASA
# ---------------------------------------------------------------------------

def plot_hbond_counts(
    frames: Sequence[int],
    counts: Sequence[int],
    title: str = "Hydrogen bond count per frame",
    save_name: Optional[str] = None,
) -> go.Figure:
    """Line plot of hydrogen bond counts."""
    fig = px.line(
        x=list(frames),
        y=list(counts),
        labels={"x": "Frame", "y": "H-bond count"},
        title=title,
        color_discrete_sequence=["#22d3ee"],
    )
    fig.update_layout(hovermode="x unified", template="plotly_dark")
    if save_name:
        _save(fig, save_name)
    return fig


def plot_sasa(
    frames: Sequence[int],
    sasa_A2: Sequence[float],
    title: str = "Solvent-accessible surface area",
    save_name: Optional[str] = None,
) -> go.Figure:
    """Line plot of SASA per frame."""
    fig = px.line(
        x=list(frames),
        y=list(sasa_A2),
        labels={"x": "Frame", "y": "SASA (Å²)"},
        title=title,
        color_discrete_sequence=["#34d399"],
    )
    fig.update_layout(hovermode="x unified", template="plotly_dark")
    if save_name:
        _save(fig, save_name)
    return fig


# ---------------------------------------------------------------------------
# Energy / thermodynamic properties
# ---------------------------------------------------------------------------

def plot_energy_term(
    time_ps: Sequence[float],
    values: Sequence[float],
    term_name: str = "Potential Energy",
    unit: str = "kJ/mol",
    title: Optional[str] = None,
    save_name: Optional[str] = None,
) -> go.Figure:
    """Line plot of an energy or thermodynamic property vs time."""
    t = title or f"{term_name} over time"
    fig = px.line(
        x=list(time_ps),
        y=list(values),
        labels={"x": "Time (ps)", "y": f"{term_name} ({unit})"},
        title=t,
        color_discrete_sequence=["#fb923c"],
    )
    fig.update_layout(hovermode="x unified", template="plotly_dark")
    if save_name:
        _save(fig, save_name)
    return fig


# ---------------------------------------------------------------------------
# PCA / TICA / FES
# ---------------------------------------------------------------------------

def plot_pca_scatter(
    scores: np.ndarray,
    color: Optional[Sequence] = None,
    color_label: str = "Time (ps)",
    pc_x: int = 0,
    pc_y: int = 1,
    evr: Optional[Sequence[float]] = None,
    title: str = "PCA projection",
    save_name: Optional[str] = None,
) -> go.Figure:
    """2-D scatter of PCA or TICA scores, optionally coloured by time/cluster."""
    xlabel = f"PC{pc_x + 1}" + (f" ({evr[pc_x]:.1%})" if evr else "")
    ylabel = f"PC{pc_y + 1}" + (f" ({evr[pc_y]:.1%})" if evr else "")
    fig = px.scatter(
        x=scores[:, pc_x],
        y=scores[:, pc_y],
        color=list(color) if color is not None else None,
        labels={"x": xlabel, "y": ylabel, "color": color_label},
        title=title,
        color_continuous_scale="Viridis",
        opacity=0.7,
    )
    fig.update_traces(marker_size=3)
    fig.update_layout(template="plotly_dark")
    if save_name:
        _save(fig, save_name)
    return fig


def plot_free_energy_surface_2d(
    fes_dict: Dict,
    title: str = "Free-energy surface",
    save_name: Optional[str] = None,
) -> go.Figure:
    """2-D contour plot of a free-energy surface (from dimensionality_reduction.free_energy_surface)."""
    if fes_dict.get("dimensions") != 2:
        raise ValueError("Expected 2-D FES dict.")
    x = fes_dict["x_centers"]
    y = fes_dict["y_centers"]
    z = np.array(fes_dict["fes_kcal_mol"])
    fig = go.Figure(
        go.Contour(
            x=x,
            y=y,
            z=z.T,
            colorscale="RdBu_r",
            colorbar_title="ΔF (kcal/mol)",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="x",
        yaxis_title="y",
        template="plotly_dark",
    )
    if save_name:
        _save(fig, save_name)
    return fig


# ---------------------------------------------------------------------------
# Kinetics plots
# ---------------------------------------------------------------------------

def plot_implied_timescales(
    its_dict: Dict,
    title: str = "Implied timescales",
    save_name: Optional[str] = None,
) -> go.Figure:
    """
    Plot implied timescales vs lag time.

    Parameters
    ----------
    its_dict:
        Output of :func:`kinetics.implied_timescales`.
    """
    lags = its_dict["lag_times_ps"]
    its = np.array(its_dict["its_ps"])  # shape (n_lags, n_its)
    n_its = its.shape[1] if its.ndim == 2 else 1

    fig = go.Figure()
    colors = px.colors.qualitative.Plotly
    for i in range(n_its):
        col = its[:, i] if its.ndim == 2 else its
        fig.add_trace(
            go.Scatter(
                x=lags,
                y=col,
                mode="lines+markers",
                name=f"ITS {i + 1}",
                line_color=colors[i % len(colors)],
            )
        )
    # Diagonal reference line
    fig.add_trace(
        go.Scatter(
            x=lags,
            y=lags,
            mode="lines",
            name="lag = ITS (reference)",
            line=dict(dash="dash", color="white"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Lag time (ps)",
        yaxis_title="Implied timescale (ps)",
        template="plotly_dark",
        hovermode="x unified",
    )
    if save_name:
        _save(fig, save_name)
    return fig


def plot_transition_matrix(
    T: np.ndarray,
    title: str = "Transition probability matrix",
    save_name: Optional[str] = None,
) -> go.Figure:
    """Heatmap of a transition probability matrix."""
    n = T.shape[0]
    fig = px.imshow(
        T,
        x=list(range(n)),
        y=list(range(n)),
        color_continuous_scale="Blues",
        title=title,
        text_auto=".3f",
    )
    fig.update_layout(template="plotly_dark")
    if save_name:
        _save(fig, save_name)
    return fig


# ---------------------------------------------------------------------------
# RDF and MSD
# ---------------------------------------------------------------------------

def plot_rdf(
    bins_A: Sequence[float],
    rdf: Sequence[float],
    title: str = "Radial distribution function",
    save_name: Optional[str] = None,
) -> go.Figure:
    """Line plot of g(r) vs r."""
    fig = px.line(
        x=list(bins_A),
        y=list(rdf),
        labels={"x": "r (Å)", "y": "g(r)"},
        title=title,
        color_discrete_sequence=["#a78bfa"],
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="white", annotation_text="g(r)=1")
    fig.update_layout(template="plotly_dark")
    if save_name:
        _save(fig, save_name)
    return fig


def plot_msd(
    lagtimes_ps: Sequence[float],
    msd_A2: Sequence[float],
    title: str = "Mean-squared displacement",
    save_name: Optional[str] = None,
) -> go.Figure:
    """Log-log plot of MSD vs lag time."""
    lt = np.array(lagtimes_ps)
    msd = np.array(msd_A2)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=lt.tolist(), y=msd.tolist(),
            mode="lines",
            name="MSD",
            line_color="#34d399",
        )
    )
    fig.update_layout(
        title=title,
        xaxis=dict(title="Lag time (ps)", type="log"),
        yaxis=dict(title="MSD (Å²)", type="log"),
        template="plotly_dark",
    )
    if save_name:
        _save(fig, save_name)
    return fig


# ---------------------------------------------------------------------------
# Replica comparison
# ---------------------------------------------------------------------------

def plot_replica_rmsd_overlay(
    replicas: List[Dict],
    title: str = "RMSD comparison across replicas",
    save_name: Optional[str] = None,
) -> go.Figure:
    """
    Overlay RMSD traces for multiple replicas.

    Parameters
    ----------
    replicas:
        List of dicts, each with ``time_ps``, ``rmsd_A``, ``label`` keys.
    """
    fig = go.Figure()
    colors = px.colors.qualitative.Set2
    for i, r in enumerate(replicas):
        fig.add_trace(
            go.Scatter(
                x=r["time_ps"],
                y=r["rmsd_A"],
                mode="lines",
                name=r.get("label", f"Replica {i}"),
                line_color=colors[i % len(colors)],
                opacity=0.8,
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Time (ps)",
        yaxis_title="RMSD (Å)",
        template="plotly_dark",
        hovermode="x unified",
    )
    if save_name:
        _save(fig, save_name)
    return fig
