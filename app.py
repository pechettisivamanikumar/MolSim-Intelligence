"""
app.py – MolSim Intelligence Streamlit Dashboard (v2.0)

Upgraded multi-page dashboard with:
  - Overview / Sample metrics (existing functionality preserved)
  - Structural analysis
  - Thermodynamics / Energy
  - Dimensionality reduction / Clustering
  - Kinetics (ITS, CK, MFPT)
  - AI Scientific Investigator
  - LLM Configuration & Status
  - Quality control & metadata

Caches expensive computations; never reruns analysis on every Streamlit rerun.
"""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# -- Project root --
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "processed" / "sample_metrics.parquet"
DB_FILE = ROOT / "outputs" / "molsim.duckdb"

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="MolSim Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stMetric { background: #1e293b; border-radius: 12px; padding: 1rem; }
    .stMetric label { color: #94a3b8 !important; }
    .status-ok { color: #22d3ee; font-weight: 600; }
    .status-err { color: #f87171; font-weight: 600; }
    .badge { padding: .2em .6em; border-radius: 9999px; font-size: .8em; font-weight: 600; }
    .badge-green { background: #064e3b; color: #34d399; }
    .badge-red { background: #450a0a; color: #f87171; }
    .badge-yellow { background: #422006; color: #fbbf24; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1d/Double_Helix_artistic.jpg/120px-Double_Helix_artistic.jpg",
    width=60,
)
st.sidebar.title("🧬 MolSim Intelligence")
st.sidebar.caption("v2.0 · Molecular Dynamics Analysis Platform")
st.sidebar.divider()

PAGE = st.sidebar.radio(
    "Navigation",
    [
        "📊 Overview",
        "🔬 Structural Analysis",
        "⚡ Thermodynamics",
        "🌀 Dimensionality Reduction",
        "⏱ Kinetics",
        "🤖 AI Investigator",
        "⚙️ LLM Configuration",
        "📋 Quality Control",
    ],
    label_visibility="collapsed",
)

st.sidebar.divider()

# ---------------------------------------------------------------------------
# Data loading (shared, cached)
# ---------------------------------------------------------------------------

@st.cache_data
def _load_parquet(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_sample_data() -> pd.DataFrame | None:
    if not DATA_FILE.exists():
        return None
    return _load_parquet(str(DATA_FILE), DATA_FILE.stat().st_mtime)


@st.cache_data
def run_sample_analysis():
    """Run or reuse the sample analysis pipeline."""
    try:
        from src.molsim.analyze_sample import analyze
        return analyze()
    except Exception as exc:
        return None, str(exc)


# ---------------------------------------------------------------------------
# Lazy analysis helpers (cached to avoid recomputation)
# ---------------------------------------------------------------------------

@st.cache_data
def _conformational_states():
    try:
        from src.molsim.conformational_states import discover_conformational_states
        return discover_conformational_states(), None
    except Exception as exc:
        return None, str(exc)


@st.cache_data
def _sample_trajectory_features():
    try:
        from src.molsim.structural_features import extract_structural_features
        return extract_structural_features()
    except Exception as exc:
        return None, None, str(exc)


# ---------------------------------------------------------------------------
# Tool results helpers
# ---------------------------------------------------------------------------

def _try_tool(name: str, **kwargs):
    try:
        from src.molsim import tools
        fn = getattr(tools, name)
        return fn(**kwargs), None
    except Exception as exc:
        return None, str(exc)


# ============================================================================
# Pages
# ============================================================================

# ---------------------------------------------------------------------------
# 1. OVERVIEW
# ---------------------------------------------------------------------------

if PAGE == "📊 Overview":
    st.title("🧬 MolSim Intelligence")
    st.caption(
        "Molecular Dynamics Analytics · Trajectory diagnostics and scientific data exploration"
    )

    # Ensure sample data exists
    df = load_sample_data()
    if df is None:
        with st.spinner("Running initial sample analysis…"):
            result = run_sample_analysis()
        df = load_sample_data()

    if df is None:
        st.error(
            "Sample analysis results not found. "
            "Run: `python -m src.molsim.analyze_sample` first."
        )
        st.stop()

    required = {"frame", "time_ps", "rmsd_A", "rg_A"}
    if not required.issubset(df.columns):
        st.error("The saved dataset is missing required columns.")
        st.stop()

    # Sidebar controls
    st.sidebar.header("Frame controls")
    min_frame = int(df["frame"].min())
    max_frame = int(df["frame"].max())
    frame_range = st.sidebar.slider(
        "Frame range",
        min_value=min_frame,
        max_value=max_frame,
        value=(min_frame, max_frame),
    )

    view = df[df["frame"].between(frame_range[0], frame_range[1])].copy()

    if view.empty:
        st.warning("No frames in the selected range.")
        st.stop()

    st.sidebar.write(f"Frames: {len(view):,}")

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frames", f"{len(view):,}")
    c2.metric("Mean RMSD", f"{view['rmsd_A'].mean():.3f} Å")
    c3.metric("Mean Rg", f"{view['rg_A'].mean():.3f} Å")
    c4.metric("RMSD std", f"{view['rmsd_A'].std():.3f} Å")

    st.divider()

    # Charts
    left, right = st.columns(2)
    with left:
        st.subheader("Backbone RMSD")
        fig = px.line(view, x="time_ps", y="rmsd_A",
                      labels={"time_ps": "Time (ps)", "rmsd_A": "RMSD (Å)"},
                      title="Structural deviation from reference frame 0")
        fig.update_layout(hovermode="x unified", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Radius of gyration")
        fig = px.line(view, x="time_ps", y="rg_A",
                      labels={"time_ps": "Time (ps)", "rg_A": "Rg (Å)"},
                      title="Protein compactness",
                      color_discrete_sequence=["#f97316"])
        fig.update_layout(hovermode="x unified", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    left2, right2 = st.columns(2)
    with left2:
        st.subheader("RMSD distribution")
        fig = px.histogram(view, x="rmsd_A", nbins=25,
                           labels={"rmsd_A": "RMSD (Å)"},
                           color_discrete_sequence=["#6366f1"])
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with right2:
        st.subheader("RMSD vs Rg")
        fig = px.scatter(view, x="rmsd_A", y="rg_A",
                         color="time_ps",
                         hover_data=["frame"],
                         labels={"rmsd_A": "RMSD (Å)", "rg_A": "Rg (Å)", "time_ps": "Time (ps)"},
                         color_continuous_scale="Plasma")
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Descriptive statistics")
    st.dataframe(view[["rmsd_A", "rg_A"]].describe().round(4), use_container_width=True)

    st.subheader("Frame-level data")
    st.dataframe(view, use_container_width=True)

    st.download_button(
        "⬇ Download CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="molsim_metrics.csv",
        mime="text/csv",
    )

    with st.expander("🗄 Database information"):
        if DB_FILE.exists():
            with duckdb.connect(str(DB_FILE), read_only=True) as con:
                count = con.execute("SELECT COUNT(*) FROM sample_metrics").fetchone()[0]
            st.write(f"DuckDB records: {count:,}")
            st.write(f"Location: `{DB_FILE}`")
        else:
            st.info("DuckDB database not found. Run the analysis first.")


# ---------------------------------------------------------------------------
# 2. STRUCTURAL ANALYSIS
# ---------------------------------------------------------------------------

elif PAGE == "🔬 Structural Analysis":
    st.title("🔬 Structural Analysis")
    st.caption(
        "RMSD · RMSF · Conformational clustering · Anomaly detection · Flexible residues"
    )

    tab1, tab2, tab3 = st.tabs(["Summary statistics", "Conformational clusters", "Flexible residues"])

    with tab1:
        result, err = _try_tool("get_simulation_summary")
        if err:
            st.error(f"Summary failed: {err}")
        else:
            cols = st.columns(4)
            cols[0].metric("Frames", result["n_frames"])
            cols[1].metric("Mean RMSD", f"{result['mean_rmsd_A']:.3f} Å")
            cols[2].metric("Mean Rg", f"{result['mean_rg_A']:.3f} Å")
            cols[3].metric("RMSD std", f"{result['sd_rmsd_A']:.3f} Å")

            corr, _ = _try_tool("get_rmsd_rg_correlation")
            if corr:
                r = corr["pearson_correlation"]
                st.info(
                    f"**RMSD–Rg Pearson correlation:** {r:.4f}  "
                    f"(correlation ≠ causation)"
                )

        anom_thresh = st.slider("Anomaly z-score threshold", 1.0, 5.0, 2.0, 0.1)
        anom, aerr = _try_tool("detect_structural_anomalies", threshold=anom_thresh)
        if aerr:
            st.warning(f"Anomaly detection: {aerr}")
        elif anom:
            st.metric("Flagged frames", anom["n_flagged_frames"])
            if anom["flagged_frames"]:
                st.dataframe(pd.DataFrame(anom["flagged_frames"]), use_container_width=True)
            else:
                st.success("No frames exceeded the threshold.")

    with tab2:
        if st.button("Run conformational clustering", key="btn_cluster"):
            with st.spinner("Clustering…"):
                _conformational_states.clear()
                state_df, clerr = _conformational_states()
        else:
            state_df, clerr = _conformational_states()

        if clerr:
            st.warning(f"Clustering: {clerr}")
        elif state_df is not None:
            summary, _ = _try_tool("get_conformational_state_summary")
            if summary:
                st.metric("Clusters found", summary["n_clusters"])
                pop_df = pd.DataFrame(summary["clusters"])
                st.dataframe(pop_df, use_container_width=True)

            if {"PC1", "PC2", "cluster"}.issubset(state_df.columns):
                fig = px.scatter(
                    state_df, x="PC1", y="PC2",
                    color=state_df["cluster"].astype(str),
                    title="PCA projection coloured by cluster",
                    labels={"color": "Cluster"},
                    template="plotly_dark",
                )
                st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "⚠ Clusters are exploratory in feature space and do not automatically "
                "represent validated physical states."
            )
        else:
            st.info("Click **Run conformational clustering** to start.")

    with tab3:
        n_flex = st.slider("Top N residues by RMSF", 5, 50, 10)
        flex, ferr = _try_tool("get_most_flexible_residues", top_n=n_flex)
        if ferr:
            st.warning(f"Flexible residues: {ferr}")
        elif flex:
            res_df = pd.DataFrame(flex["residues"])
            fig = px.bar(
                res_df, x="resid", y="rmsf_A",
                color="rmsf_A", color_continuous_scale="Viridis",
                labels={"resid": "Residue ID", "rmsf_A": "RMSF (Å)"},
                title=f"Top {n_flex} flexible residues",
                template="plotly_dark",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(res_df, use_container_width=True)


# ---------------------------------------------------------------------------
# 3. THERMODYNAMICS
# ---------------------------------------------------------------------------

elif PAGE == "⚡ Thermodynamics":
    st.title("⚡ Thermodynamics & Energy")
    st.caption(
        "Energy files (.edr) · Block averages · Autocorrelation · Equilibration"
    )

    edr_path = st.text_input(
        "GROMACS .edr energy file (optional)",
        placeholder="e.g. /path/to/simulation.edr",
    )

    if edr_path.strip():
        from src.molsim.thermodynamics import read_energy_file, analyze_energy_terms
        df_edr, msg = read_energy_file(edr_path.strip())
        if df_edr is None:
            st.error(msg)
        else:
            st.success(msg)
            terms = st.multiselect(
                "Select energy terms to analyse",
                options=[c for c in df_edr.columns if c.lower() != "time"],
                default=[c for c in ["Potential", "Kinetic En.", "Total Energy", "Temperature"]
                         if c in df_edr.columns],
            )
            if terms:
                n_blocks = st.slider("Block averaging: number of blocks", 3, 20, 5)
                with st.spinner("Computing statistics…"):
                    stats_result = analyze_energy_terms(df_edr, terms, n_blocks=n_blocks)
                for term, stats in stats_result.items():
                    with st.expander(f"📈 {term}"):
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Mean", f"{stats['mean']:.4g}")
                        c2.metric("Std", f"{stats['std']:.4g}" if stats["std"] else "N/A")
                        c3.metric("Min", f"{stats['min']:.4g}")
                        c4.metric("Max", f"{stats['max']:.4g}")
                        if "Time" in df_edr.columns:
                            fig = px.line(df_edr, x="Time", y=term,
                                          labels={"Time": "Time (ps)"},
                                          template="plotly_dark")
                            st.plotly_chart(fig, use_container_width=True)
                        ba = stats.get("block_average", {})
                        st.write(f"Block SEM: {ba.get('sem', 'N/A')}")
    else:
        st.info(
            "No .edr file provided. Provide a GROMACS .edr file path above to "
            "analyse energy, temperature, pressure, density, and other properties.\n\n"
            "**Note:** Energy data cannot be extracted from coordinate-only trajectories "
            "(.xtc, .dcd). You must use the corresponding .edr output file."
        )
        st.subheader("Sample autocorrelation demo (RMSD data)")
        df = load_sample_data()
        if df is not None:
            from src.molsim.thermodynamics import autocorrelation, equilibration_fraction
            acf = autocorrelation(df["rmsd_A"].values, max_lag=min(50, len(df) // 2))
            import plotly.graph_objects as go
            fig = go.Figure(go.Scatter(x=list(range(len(acf))), y=acf.tolist(),
                                       mode="lines", line_color="#a78bfa"))
            fig.update_layout(
                title="Autocorrelation of RMSD (sample data)",
                xaxis_title="Lag (frames)",
                yaxis_title="Autocorrelation",
                template="plotly_dark",
            )
            st.plotly_chart(fig, use_container_width=True)

            eq = equilibration_fraction(df["rmsd_A"].values)
            st.info(
                f"**Equilibration estimate (RMSD heuristic):** "
                f"frame {eq['equilibration_frame']} "
                f"({eq['equilibration_fraction']:.1%} of trajectory)\n\n"
                f"_{eq['note']}_"
            )


# ---------------------------------------------------------------------------
# 4. DIMENSIONALITY REDUCTION
# ---------------------------------------------------------------------------

elif PAGE == "🌀 Dimensionality Reduction":
    st.title("🌀 Dimensionality Reduction & Conformational Dynamics")
    st.caption("PCA · TICA · Clustering · Free-energy surfaces")

    tab_pca, tab_fes, tab_tica = st.tabs(["PCA", "Free-energy surface", "TICA"])

    with tab_pca:
        if st.button("Run PCA on sample trajectory"):
            with st.spinner("Loading and aligning trajectory…"):
                frame_df, resid_df, err = _sample_trajectory_features()
                if err:
                    st.error(f"Feature extraction: {err}")
                else:
                    from src.molsim.trajectory import load_sample_trajectory
                    from src.molsim.dimensionality_reduction import extract_ca_coordinates, compute_pca, cluster_frames
                    try:
                        loaded = load_sample_trajectory()
                        X, times = extract_ca_coordinates(loaded.universe, align_first=True)
                        pca_result = compute_pca(X)
                        st.session_state["pca_scores"] = pca_result["scores"]
                        st.session_state["pca_evr"] = pca_result["explained_variance_ratio"]
                        st.session_state["pca_times"] = times
                        st.success(
                            f"PCA complete: {pca_result['n_components']} components, "
                            f"{pca_result['total_variance_explained']:.1%} variance explained."
                        )
                    except Exception as exc:
                        st.error(f"PCA failed: {exc}")

        if "pca_scores" in st.session_state:
            scores = st.session_state["pca_scores"]
            evr = st.session_state["pca_evr"]
            times = st.session_state["pca_times"]

            evr_bar = px.bar(
                x=[f"PC{i+1}" for i in range(len(evr))],
                y=evr,
                labels={"x": "Principal component", "y": "Explained variance ratio"},
                title="PCA explained variance",
                color=evr, color_continuous_scale="Viridis",
                template="plotly_dark",
            )
            st.plotly_chart(evr_bar, use_container_width=True)

            pc_x = st.selectbox("PC (x-axis)", list(range(scores.shape[1])), format_func=lambda i: f"PC{i+1}")
            pc_y = st.selectbox("PC (y-axis)", list(range(scores.shape[1])), index=1, format_func=lambda i: f"PC{i+1}")

            fig = px.scatter(
                x=scores[:, pc_x],
                y=scores[:, pc_y],
                color=times,
                labels={"x": f"PC{pc_x+1} ({evr[pc_x]:.1%})",
                        "y": f"PC{pc_y+1} ({evr[pc_y]:.1%})",
                        "color": "Time (ps)"},
                title="PCA projection",
                color_continuous_scale="Viridis",
                template="plotly_dark",
            )
            fig.update_traces(marker_size=4, marker_opacity=0.7)
            st.plotly_chart(fig, use_container_width=True)

    with tab_fes:
        if "pca_scores" in st.session_state:
            scores = st.session_state["pca_scores"]
            from src.molsim.dimensionality_reduction import free_energy_surface
            temp = st.number_input("Temperature (K)", value=300.0, min_value=1.0)
            n_bins = st.slider("Number of bins", 20, 100, 50)
            fes = free_energy_surface(scores[:, 0], scores[:, 1], temperature_K=temp, n_bins=n_bins)
            import plotly.graph_objects as go
            fig = go.Figure(go.Contour(
                x=fes["x_centers"], y=fes["y_centers"],
                z=np.array(fes["fes_kcal_mol"]).T,
                colorscale="RdBu_r",
                colorbar_title="ΔF (kcal/mol)",
            ))
            fig.update_layout(
                title=f"Free-energy surface (T={temp} K)",
                xaxis_title="PC1",
                yaxis_title="PC2",
                template="plotly_dark",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run PCA first (PCA tab).")

    with tab_tica:
        if "pca_scores" not in st.session_state:
            st.info("Run PCA first to compute features.")
        else:
            lag = st.slider("TICA lag time (frames)", 1, 20, 5)
            if st.button("Run TICA"):
                from src.molsim.trajectory import load_sample_trajectory
                from src.molsim.dimensionality_reduction import extract_ca_coordinates, compute_tica
                try:
                    loaded = load_sample_trajectory()
                    X, times = extract_ca_coordinates(loaded.universe, align_first=True)
                    tica_result = compute_tica(X, lag=lag)
                    if tica_result["available"]:
                        st.success(f"TICA ({tica_result['method']}): {tica_result['n_components']} components")
                        tica_sc = np.array(tica_result["scores"])
                        fig = px.scatter(
                            x=tica_sc[:, 0],
                            y=tica_sc[:, 1] if tica_sc.shape[1] > 1 else tica_sc[:, 0],
                            color=times,
                            labels={"x": "tIC1", "y": "tIC2", "color": "Time (ps)"},
                            title=f"TICA (lag={lag} frames)",
                            color_continuous_scale="Plasma",
                            template="plotly_dark",
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        st.write("**Timescales (frames):**", tica_result["timescales_frames"])
                    else:
                        st.warning(tica_result["message"])
                except Exception as exc:
                    st.error(f"TICA failed: {exc}")


# ---------------------------------------------------------------------------
# 5. KINETICS
# ---------------------------------------------------------------------------

elif PAGE == "⏱ Kinetics":
    st.title("⏱ Kinetics & Markov Models")
    st.caption("Implied timescales · CK test · MFPT · VAMP scoring")

    if "pca_scores" not in st.session_state:
        st.warning(
            "Run PCA on the Dimensionality Reduction page first to provide "
            "reduced coordinates for kinetic analyses."
        )
        st.stop()

    scores = np.array(st.session_state["pca_scores"])

    n_states = st.slider("Number of discrete states", 2, 10, 4)
    lag = st.slider("Base lag time (frames)", 1, 20, 5)
    dt_ps = st.number_input("Time per frame (ps)", value=1.0, min_value=0.001)

    if st.button("Run kinetic analysis"):
        from src.molsim.kinetics import (
            discretize, implied_timescales, ck_test, mean_first_passage_times,
            vamp_score, row_normalise, transition_counts,
        )
        import plotly.graph_objects as go

        with st.spinner("Discretizing trajectory…"):
            dtrajs, dinfo = discretize(scores, n_states)
            segments = [dtrajs]  # single trajectory; no artificial cross-segment transitions

        st.success(f"Discretized into {n_states} states.")

        tab_its, tab_ck, tab_mfpt, tab_vamp = st.tabs(["ITS", "CK test", "MFPT", "VAMP"])

        with tab_its:
            st.subheader("Implied timescales")
            with st.spinner("Computing ITS…"):
                its_result = implied_timescales(
                    segments, n_states,
                    lag_times=list(range(1, min(lag * 3 + 1, len(dtrajs) // 4))),
                    dt_ps=dt_ps,
                )
            lags_ps = its_result["lag_times_ps"]
            its_arr = np.array(its_result["its_ps"])
            fig = go.Figure()
            colors = px.colors.qualitative.Plotly
            for i in range(its_arr.shape[1]):
                fig.add_trace(go.Scatter(x=lags_ps, y=its_arr[:, i],
                                         mode="lines+markers",
                                         name=f"ITS {i+1}",
                                         line_color=colors[i % len(colors)]))
            fig.add_trace(go.Scatter(x=lags_ps, y=lags_ps, mode="lines",
                                      name="lag=ITS", line=dict(dash="dash", color="white")))
            fig.update_layout(
                title="Implied timescales vs lag time",
                xaxis_title="Lag time (ps)", yaxis_title="Implied timescale (ps)",
                template="plotly_dark", hovermode="x unified",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.info(its_result["interpretation"])

        with tab_ck:
            st.subheader("Chapman–Kolmogorov test")
            with st.spinner("Running CK test…"):
                ck = ck_test(segments, n_states, lag, dt_ps=dt_ps)
            st.write(f"**Assessment:** {ck['assessment']}")
            ck_df = pd.DataFrame(ck["multiples_tested"])
            st.dataframe(ck_df, use_container_width=True)
            st.caption(ck["interpretation"])

        with tab_mfpt:
            st.subheader("Mean first-passage times")
            C = transition_counts(segments, n_states, lag)
            T = row_normalise(C)
            mfpt_result = mean_first_passage_times(T)
            if mfpt_result["available"]:
                mfpt_arr = np.array(mfpt_result["mfpt_frames"]) * dt_ps
                fig = px.imshow(
                    mfpt_arr,
                    title="MFPT matrix (ps)",
                    color_continuous_scale="Viridis",
                    template="plotly_dark",
                    text_auto=".0f",
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption(mfpt_result["note"])
            else:
                st.warning(mfpt_result["message"])

        with tab_vamp:
            st.subheader("VAMP scoring")
            vamp_r = st.slider("VAMP-r order", 1, 4, 2)
            v = vamp_score(segments, n_states, lag, r=vamp_r)
            st.metric(f"VAMP-{vamp_r} score", f"{v['vamp_score']:.4f}")
            st.caption(v["interpretation"])


# ---------------------------------------------------------------------------
# 6. AI INVESTIGATOR
# ---------------------------------------------------------------------------

elif PAGE == "🤖 AI Investigator":
    st.title("🤖 AI Scientific Investigator")
    st.caption(
        "Ask questions about your simulation data. "
        "Numerical analysis is performed by Python tools; "
        "the LLM interprets the measured evidence."
    )

    from src.molsim.llm_provider import ProviderConfig
    cfg = ProviderConfig()

    # Status banner
    if cfg.is_configured:
        st.markdown(
            f'<span class="badge badge-green">● {cfg.provider.title()} · {cfg.model}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="badge badge-yellow">● Local mode (no LLM configured)</span>',
            unsafe_allow_html=True,
        )

    st.divider()

    # Chat history
    if "molsim_chat_history" not in st.session_state:
        st.session_state.molsim_chat_history = []

    for message in st.session_state.molsim_chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask about your simulation…")

    if question:
        st.session_state.molsim_chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Analysing…"):
                if cfg.is_configured:
                    from src.molsim.agent import ask_molsim_safe
                    answer = ask_molsim_safe(question)
                else:
                    from src.molsim.agent import ask_molsim_local
                    result = ask_molsim_local(question)
                    if result.get("tool"):
                        answer = (
                            f"**Local mode** — Tool: `{result['tool']}`\n\n"
                            f"```json\n{json.dumps(result['result'], indent=2, default=str)}\n```\n\n"
                            "_Configure an LLM for a natural-language interpretation._"
                        )
                    else:
                        answer = result.get("message", "No local tool matched this question.")
            st.markdown(answer)

        st.session_state.molsim_chat_history.append({"role": "assistant", "content": answer})

    # Suggested questions
    with st.expander("💡 Suggested questions"):
        suggestions = [
            "What are the key structural statistics for this simulation?",
            "Which residues are the most flexible?",
            "Are there any anomalous frames?",
            "Describe the conformational clusters and their populations.",
            "What is the RMSD–Rg correlation and what might it indicate?",
            "Where do cluster transitions occur in the trajectory?",
            "Compare the structural properties of different clusters.",
        ]
        for s in suggestions:
            if st.button(s, key=f"suggest_{s[:20]}"):
                st.session_state.molsim_chat_history.append({"role": "user", "content": s})
                st.rerun()

    if st.session_state.molsim_chat_history:
        if st.button("🗑 Clear chat"):
            st.session_state.molsim_chat_history = []
            st.rerun()

    # Generate investigator report
    st.divider()
    st.subheader("📋 Auto-generate structured report")
    if st.button("Generate investigation report"):
        with st.spinner("Running all analysis tools…"):
            try:
                from src.molsim.investigator import investigate_structural_changes
                report = investigate_structural_changes()
                st.json(report)
            except Exception as exc:
                st.error(f"Report generation failed: {exc}")


# ---------------------------------------------------------------------------
# 7. LLM CONFIGURATION
# ---------------------------------------------------------------------------

elif PAGE == "⚙️ LLM Configuration":
    st.title("⚙️ LLM Configuration")
    st.caption(
        "Configure the AI provider. API keys are read from your `.env` file—"
        "they are never displayed here."
    )

    from src.molsim.llm_provider import ProviderConfig, test_connection

    cfg = ProviderConfig()
    status = cfg.status_summary()

    st.subheader("Current configuration")
    col1, col2 = st.columns(2)
    with col1:
        st.text_input("Provider", value=status["provider"], disabled=True)
        st.text_input("Model", value=status["model"] or "(auto)", disabled=True)
    with col2:
        key_status = "✅ Present" if status["api_key_present"] else "❌ Not set"
        st.text_input("API key", value=key_status, disabled=True)
        if status["base_url"]:
            st.text_input("Base URL", value=status["base_url"], disabled=True)

    st.divider()

    st.subheader("How to configure")
    st.markdown(
        """
Add these variables to your **`.env`** file (never commit this file):

```
# Choose one provider:
MOLSIM_LLM_PROVIDER=gemini          # or: openai, openrouter
MOLSIM_LLM_MODEL=gemini-2.0-flash   # or: gpt-4o-mini, etc.
MOLSIM_LLM_API_KEY=your_key_here

# For OpenAI-compatible providers:
# MOLSIM_LLM_BASE_URL=https://openrouter.ai/api/v1

# Legacy (still supported):
# GEMINI_API_KEY=your_key_here
```

The `.env` file is excluded from version control by `.gitignore`.
        """
    )

    st.divider()
    st.subheader("Connection test")
    st.caption("Sends a single minimal request to verify your key and model.")

    if st.button("🔗 Test connection", disabled=not status["api_key_present"]):
        with st.spinner("Testing…"):
            result = test_connection(cfg)
        if result["success"]:
            st.success(f"✅ {result['message']}")
        else:
            st.error(f"❌ {result['message']}")

    if not status["api_key_present"]:
        st.warning(
            "No API key detected. The AI Investigator will run in **local mode** "
            "(deterministic tool routing without an LLM)."
        )

    st.divider()
    st.subheader("Local mode")
    st.markdown(
        """
**Local mode** uses deterministic keyword routing to call analysis tools
without any LLM API call.  It is automatically activated when no API key
is present.

To force local mode explicitly:
```
MOLSIM_LLM_PROVIDER=local
```

Or from the CLI:
```powershell
python -m src.molsim.agent "What are the most flexible residues?" --local
```
        """
    )


# ---------------------------------------------------------------------------
# 8. QUALITY CONTROL
# ---------------------------------------------------------------------------

elif PAGE == "📋 Quality Control":
    st.title("📋 Quality Control & Metadata")
    st.caption("Input validation · Analysis provenance · Software versions")

    from src.molsim.reporting import _software_versions

    tab_meta, tab_report = st.tabs(["Simulation metadata", "Generate report"])

    with tab_meta:
        manifest_path = ROOT / "data" / "processed" / "sample_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            st.subheader("Analysis manifest")
            st.json(manifest)
        else:
            st.info("No analysis manifest found. Run the sample analysis first.")

        st.subheader("Software versions")
        versions = _software_versions()
        vers_df = pd.DataFrame(
            [{"Package": k, "Version": v} for k, v in versions.items()]
        )
        st.dataframe(vers_df, use_container_width=True)

        st.subheader("Validate trajectory input")
        topo_input = st.text_input("Topology file path (for validation)")
        traj_input = st.text_input("Trajectory file path (optional)")
        sel_input = st.text_input("Atom selection", value="protein")

        if st.button("Validate"):
            if not topo_input.strip():
                st.warning("Enter a topology file path.")
            else:
                from src.molsim.trajectory import TrajectoryConfig, load_trajectory
                cfg_t = TrajectoryConfig(
                    topology=topo_input.strip(),
                    trajectory=traj_input.strip() or None,
                    atom_selection=sel_input.strip() or "protein",
                )
                try:
                    loaded = load_trajectory(cfg_t)
                    st.success("✅ Trajectory loaded successfully.")
                    st.json(loaded.metadata)
                except (FileNotFoundError, ValueError) as exc:
                    st.error(f"❌ Validation failed: {exc}")

    with tab_report:
        st.subheader("Generate structural analysis report")
        if st.button("Generate Markdown report"):
            with st.spinner("Running analyses and writing report…"):
                try:
                    from src.molsim.reporting import generate_structural_report
                    from src.molsim.tools import (
                        get_simulation_summary, get_rmsd_rg_correlation,
                        detect_structural_anomalies, get_conformational_state_summary,
                        get_most_flexible_residues,
                    )
                    summary = get_simulation_summary()
                    corr = get_rmsd_rg_correlation()
                    anom = detect_structural_anomalies()
                    try:
                        conf = get_conformational_state_summary()
                    except Exception:
                        conf = None
                    try:
                        flex = get_most_flexible_residues(10)
                    except Exception:
                        flex = None

                    report_path = generate_structural_report(
                        summary, corr, anom,
                        conformational=conf,
                        flexible_residues=flex,
                    )
                    st.success(f"✅ Report saved: `{report_path}`")
                    report_text = report_path.read_text(encoding="utf-8")
                    st.download_button(
                        "⬇ Download report (Markdown)",
                        data=report_text.encode("utf-8"),
                        file_name=report_path.name,
                        mime="text/markdown",
                    )
                    with st.expander("Preview report"):
                        st.markdown(report_text)
                except Exception as exc:
                    st.error(f"Report generation failed: {exc}")
