"""Streamlit interface for SMART-HEAT."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from .config import (COMPOSITION_COLS, LOCAL_FILENAME, PROPERTY_TARGETS,
                     SPECIFIC_HEAT, set_random_seeds)
from .data import load_dataset, prepare_dataset
from .modeling import predict_phases, predict_properties, train_models
from .optimization import OptimizationInputs, optimize_schedule
from .simulation import build_timeline, compute_stage_times, next_sample_temperature

PAGE_STYLE = """
<style>
:root { --bcast-navy: #073b5c; --bcast-blue: #0b638a; --accent: #00a6a6; }
.stApp { background: #f5f7fa; color: #17212b; font-family: "Segoe UI", sans-serif; }
.block-container { max-width: 1380px; padding-top: 2rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #ffffff 0%, #edf3f6 100%); border-right: 1px solid #d8e2e8; }
h1, h2, h3 { color: var(--bcast-navy); letter-spacing: -.02em; }
h1 { font-weight: 750; }
[data-testid="stMetric"] { background: white; border: 1px solid #dce5ea; border-radius: 12px;
  padding: 1rem 1.15rem; box-shadow: 0 3px 14px rgba(7,59,92,.06); }
[data-testid="stMetricLabel"] { color: #587080; }
.stMetricValue, .stMetricDelta { color: var(--bcast-navy); font-weight: 700; }
.stButton > button { border-radius: 8px; min-height: 2.8rem; font-weight: 650; transition: .18s ease; }
.stButton > button[kind="primary"] { color: white; background: var(--bcast-navy); border-color: var(--bcast-navy); }
.stButton > button:hover { color: white; background: var(--bcast-blue); border-color: var(--bcast-blue); transform: translateY(-1px); }
.stProgress > div > div > div > div { background-color: var(--accent); }
[data-testid="stDataFrame"] { border: 1px solid #dce5ea; border-radius: 10px; overflow: hidden; }
.hero-kicker { color: var(--bcast-blue); font-size: .78rem; font-weight: 750; letter-spacing: .13em; text-transform: uppercase; }
.hero-copy { color: #526674; font-size: 1.04rem; max-width: 760px; margin-top: -.5rem; }
.section-note { color: #657985; margin-top: -.7rem; margin-bottom: 1.1rem; }
.status-pill { display: inline-block; padding: .35rem .72rem; border-radius: 999px; background: #e2f5f3;
  color: #08766f; font-size: .82rem; font-weight: 700; }
.furnace-switch { margin: 1.2rem 0; padding: .85rem 1rem; border-left: 4px solid var(--accent);
  border-radius: 6px; background: #eaf5f6; color: var(--bcast-navy); font-weight: 700; text-align: center; }
div[data-testid="stExpander"] { background: white; border-color: #dce5ea; border-radius: 10px; }
</style>
"""

LOGO_PATH = Path(__file__).resolve().parent.parent / "data" / "SmartHeatProLogo.jpg"


def render_header():
    text_col, logo_col = st.columns([4, 1.2], vertical_alignment="center")
    with text_col:
        st.markdown('<div class="hero-kicker">BCAST · SMART-HEAT PLATFORM</div>', unsafe_allow_html=True)
        st.title("Heat Treatment Optimizer")
        st.markdown(
            '<p class="hero-copy">Model-assisted schedule optimization and live process monitoring '
            'for aluminium heat treatment.</p>',
            unsafe_allow_html=True,
        )
    with logo_col:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width="stretch")
    st.divider()


@st.cache_data(show_spinner=False)
def cached_local_dataset(local_filename):
    return load_dataset(None, local_filename)


def dataset_controls():
    if LOGO_PATH.exists():
        st.sidebar.image(str(LOGO_PATH), width="stretch")
    st.sidebar.markdown("### Control panel")
    with st.sidebar.expander("Dataset configuration", expanded=False):
        uploaded = st.file_uploader("Upload dataset CSV", type=["csv"], help="CSV data used to train the prediction models.")
        use_local = st.checkbox(f"Use local {LOCAL_FILENAME} if present", value=True)
    if uploaded is not None:
        frame, source = load_dataset(uploaded, None)
    else:
        frame, source = cached_local_dataset(LOCAL_FILENAME if use_local else None)
    if source == "synthetic fallback dataset":
        st.sidebar.warning(f"Using {source}")
    else:
        st.sidebar.success(f"Loaded {source}")
    return prepare_dataset(frame)


def threshold_controls() -> tuple[float, float, float]:
    st.sidebar.markdown("#### Quality thresholds")
    st.sidebar.caption("Minimum acceptable predicted properties")
    return (
        float(st.sidebar.number_input("Yield Strength threshold [MPa]", value=250.0)),
        float(st.sidebar.number_input("Hardness threshold [HV]", value=113.0)),
        float(st.sidebar.number_input("Toughness threshold [J]", value=32.0)),
    )


def sample_controls(frame: pd.DataFrame):
    st.subheader("1. Sample configuration")
    st.markdown('<p class="section-note">Select a known sample or adjust its physical and chemical inputs.</p>', unsafe_allow_html=True)
    left, right = st.columns([2, 1])
    sample_id = left.selectbox("Sample ID", frame["Sample_ID"].unique())
    override = right.checkbox("Override composition", value=False)
    row = frame[frame["Sample_ID"] == sample_id].iloc[0]
    composition = [float(row.get(column, 0.0)) for column in COMPOSITION_COLS]
    mass = float(row.get("Mass_g", 100.0))
    dimensions = [float(row.get(column, 2.0)) for column in ("L_cm", "B_cm", "H_cm")]
    if override:
        st.markdown("##### Alloy composition (%)")
        composition_cols = st.columns(3)
        composition = [
            float(composition_cols[index % 3].number_input(column.replace("_pct", " (%)"), value=value))
            for index, (column, value) in enumerate(zip(COMPOSITION_COLS, composition))
        ]
        labels = ("Mass_g", "L_cm", "B_cm", "H_cm")
    else:
        labels = ("Mass_g (from sample or override)", "L_cm (from sample or override)",
                  "B_cm (from sample or override)", "H_cm (from sample or override)")
    st.markdown("##### Geometry")
    geometry_cols = st.columns(4)
    mass = float(geometry_cols[0].number_input(labels[0], value=mass))
    dimensions = [
        float(column.number_input(label, value=value))
        for column, label, value in zip(geometry_cols[1:], labels[1:], dimensions)
    ]
    geometry = dict(zip(("L_cm", "B_cm", "H_cm"), dimensions))
    return composition, mass, geometry


def initialize_state():
    defaults = {"optimized_schedule": None, "stage_times_full": None, "sim_running": False,
                "sim_paused": False, "sim_index": 0, "sim_schedule": None}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_schedule(stage_times: list[dict]):
    st.subheader("Optimized schedule")
    total_hours = stage_times[-1]["hold_end_min"] / 60
    st.metric("Total process time", f"{total_hours:.2f} h")

    def furnace_table(furnace: int) -> pd.DataFrame:
        return pd.DataFrame([{
            "Stage": f"{stage['name'].replace('_', ' ').title()} ({stage['stage']})",
            "Target temperature (°C)": round(stage["temp"], 1),
            "Hold time (h)": round(stage["hold_h"], 2),
        } for stage in stage_times if stage["furnace"] == furnace])

    st.markdown("##### Furnace 1 stages")
    st.dataframe(furnace_table(1), hide_index=True, width="stretch")
    st.markdown(
        '<div class="furnace-switch">Change Furnace → Furnace 2</div>',
        unsafe_allow_html=True,
    )
    st.markdown("##### Furnace 2 stages")
    st.dataframe(furnace_table(2), hide_index=True, width="stretch")


def optimizer_section(bundle, composition, mass, geometry, thresholds):
    st.subheader("2. Schedule optimization")
    st.markdown('<p class="section-note">Search for a low-energy schedule that meets the configured quality thresholds.</p>', unsafe_allow_html=True)
    if st.button("Run optimization", type="primary", width="stretch"):
        inputs = OptimizationInputs(mass, composition, geometry, thresholds)
        progress = st.progress(0, text="Preparing optimization...")

        def update_progress(completed, total, message):
            progress.progress(min(completed / max(total, 1), 1.0), text=message)

        try:
            schedule = optimize_schedule(bundle, inputs, progress_callback=update_progress)
            progress.progress(1.0, text="Optimization complete")
            st.session_state.optimized_schedule = schedule
            st.session_state.stage_times_full = compute_stage_times(schedule)
            st.success("Optimization finished!")
        except Exception as error:
            progress.empty()
            st.error(f"Optimization failed: {error}")
            return
    if st.session_state.stage_times_full:
        render_schedule(st.session_state.stage_times_full)


def simulation_controls():
    st.divider()
    st.subheader("3. Live process simulation")
    st.markdown('<p class="section-note">Monitor temperature, predicted properties, energy and quality status.</p>', unsafe_allow_html=True)
    use_real_tc = st.checkbox("Use Real Thermocouple Feed (requires hardware)", value=False)
    start_col, resume_col, stop_col = st.columns(3)
    if start_col.button("Start simulation", type="primary", width="stretch"):
        if not st.session_state.optimized_schedule:
            st.error("Run optimizer first to generate an optimized schedule.")
        else:
            st.session_state.update(sim_running=True, sim_paused=False, sim_index=0,
                                    sim_schedule=st.session_state.optimized_schedule.copy())
    if resume_col.button("Resume", width="stretch") and st.session_state.sim_paused:
        st.session_state.sim_paused = False
    if stop_col.button("Pause", width="stretch") and st.session_state.sim_running:
        st.session_state.sim_paused = True
        st.warning("Simulation paused.")
    return use_real_tc


def run_simulation(bundle, composition, mass, geometry, thresholds, use_real_tc):
    if not (st.session_state.sim_running and not st.session_state.sim_paused and st.session_state.sim_schedule):
        return
    furnace_seq, stage_seq, furnace_seq_ids = build_timeline(st.session_state.sim_schedule)
    stage_times = st.session_state.stage_times_full
    simulation_progress = st.progress(
        st.session_state.sim_index / max(len(furnace_seq), 1),
        text="Preparing live simulation...",
    )
    status_box = st.empty()
    metric_left, metric_middle, metric_right = st.columns(3)
    energy_box = metric_left.empty()
    scrap_box = metric_middle.empty()
    stage_metric = metric_right.empty()
    chart_left, chart_right = st.columns([1.15, 1])
    with chart_left:
        st.markdown("##### Thermal profile")
        temp_chart = st.empty()
    with chart_right:
        st.markdown("##### Predicted mechanical properties")
        prop_chart = st.empty()
    st.markdown("##### Predicted phase fractions")
    phase_chart = st.empty()
    history = {"Furnace_Temp_C": [], "Sample_Temp_C": [], **{target: [] for target in PROPERTY_TARGETS}}
    history.update({phase: [] for phase in bundle.phase_cols})
    cumulative_energy, previous_temp = 0.0, 25.0
    last_furnace = furnace_seq_ids[st.session_state.sim_index] if furnace_seq_ids else 1

    for index in range(st.session_state.sim_index, len(furnace_seq)):
        if st.session_state.sim_paused:
            break
        furnace = furnace_seq[index] if use_real_tc else furnace_seq[index] + np.random.normal(0, 0.5)
        stage, furnace_id = stage_seq[index], furnace_seq_ids[index]
        if furnace_id != last_furnace:
            st.info(f"🔄 Change Furnace → Furnace {furnace_id}")
            last_furnace = furnace_id
        sample_temp = next_sample_temperature(previous_temp, furnace, mass)
        volume = geometry["L_cm"] * geometry["B_cm"] * geometry["H_cm"]
        cumulative_energy += max(sample_temp - previous_temp, 0) * SPECIFIC_HEAT * (mass / 1000.0) * volume / 1000.0
        previous_temp = sample_temp
        row = {column: composition[i] for i, column in enumerate(COMPOSITION_COLS)}
        row.update({phase: 0.0 for phase in bundle.phase_cols})
        row.update({"Furnace_Temp_C": furnace, "Sample_Temp_C": sample_temp, "Stage_Label": stage,
                    "Elapsed_min": index, "Mass_g": mass})
        properties = predict_properties(bundle, row)
        phases = predict_phases(bundle, sample_temp, composition)
        history["Furnace_Temp_C"].append(furnace)
        history["Sample_Temp_C"].append(sample_temp)
        for key, value in {**properties, **phases}.items():
            history[key].append(value)
        live = pd.DataFrame(history)
        temp_chart.line_chart(live[["Furnace_Temp_C", "Sample_Temp_C"]])
        prop_chart.line_chart(live[PROPERTY_TARGETS])
        if bundle.phase_cols:
            phase_chart.line_chart(live[bundle.phase_cols])
        scrap = int(any(properties[target] < threshold for target, threshold in zip(PROPERTY_TARGETS, thresholds)))
        energy_box.metric("Cumulative Energy [kJ]", f"{cumulative_energy:.2f}")
        scrap_box.metric("Quality status", "At risk" if scrap else "Within limits")
        info = next((item for item in stage_times if item["stage"] == stage), None)
        if info:
            elapsed = index - info["ramp_start_min"]
            remaining = max(0, info["ramp_min"] + info["hold_min"] - elapsed)
            stage_name = info["name"].replace("_", " ").title()
            stage_metric.metric("Active stage", stage_name, f"Furnace {furnace_id}")
            status_box.info(
                f"Furnace {furnace_id} · {stage_name} · {elapsed} min elapsed · approximately {remaining} min remaining"
            )
        st.session_state.sim_index = index + 1
        completed = index + 1
        remaining_steps = len(furnace_seq) - completed
        simulation_progress.progress(
            completed / max(len(furnace_seq), 1),
            text=f"Simulation minute {completed}/{len(furnace_seq)} · approximately {remaining_steps} demo seconds remaining",
        )
        time.sleep(0.01)
    if st.session_state.sim_index >= len(furnace_seq):
        st.session_state.sim_running = False
        simulation_progress.progress(1.0, text="Simulation complete")
        st.info("Simulation finished.")


def run_app():
    st.set_page_config(
        page_title="SMART-HEAT | BCAST",
        page_icon="🔥",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(PAGE_STYLE, unsafe_allow_html=True)
    set_random_seeds()
    frame, phase_cols = dataset_controls()
    thresholds = threshold_controls()
    render_header()
    composition, mass, geometry = sample_controls(frame)
    model_progress = st.progress(0, text="Preparing prediction models...")

    def update_model_progress(completed, total, message):
        model_progress.progress(min(completed / max(total, 1), 1.0), text=message)

    try:
        bundle = train_models(frame, phase_cols, progress_callback=update_model_progress)
        model_progress.progress(1.0, text="Prediction models ready")
        time.sleep(0.25)
        model_progress.empty()
    except Exception as error:
        model_progress.empty()
        st.error(f"Model preparation failed: {error}")
        st.stop()
    # Make the trained models and selected sample inputs available to the
    # Data Acquisition page in the same multipage Streamlit session.
    st.session_state.data_acquisition_simulation_context = {
        "bundle": bundle,
        "composition": list(composition),
        "mass": float(mass),
        "geometry": dict(geometry),
        "thresholds": tuple(thresholds),
    }
    initialize_state()
    optimizer_section(bundle, composition, mass, geometry, thresholds)
    use_real_tc = simulation_controls()
    run_simulation(bundle, composition, mass, geometry, thresholds, use_real_tc)
    st.divider()
    st.caption("Model-based decision support · Validate schedules on physical hardware before production use.")
