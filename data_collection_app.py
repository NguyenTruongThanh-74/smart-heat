"""BCAST-inspired Streamlit UI for SMART-HEAT hardware data collection.

Run separately from the modelling application:
    streamlit run data_collection_app.py
"""

from __future__ import annotations

import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from lib import CameraFrameCapture, NI9213Acquisition, S3FrameUploader
from lib.config import COMPOSITION_COLS, IDX_TO_STAGE_NAME, PROPERTY_TARGETS
from lib.modeling import predict_phases, predict_properties
from lib.simulation import build_timeline


st.set_page_config(
    page_title="SMART-HEAT | BCAST Data Acquisition",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CAMERA_OUTPUT = Path("real_camera_capture")
SENSOR_OUTPUT = Path("data") / "ni9213_acquisitions"

st.markdown(
    """
    <style>
    :root { --brunel:#071d49; --brunel-mid:#123a70; --cyan:#00b5e2; --ice:#f2f7fa; }
    .stApp { background: #f4f7f9; color: #17233c; }
    [data-testid="stSidebar"] { background: var(--brunel); }
    [data-testid="stSidebar"] * { color: white; }
    [data-testid="stSidebar"] input { color: #101828 !important; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.2); }
    .block-container { max-width: 1500px; padding-top: 1.4rem; padding-bottom: 3rem; }
    .hero {
        padding: 2.3rem 2.5rem; border-radius: 4px; margin-bottom: 1.25rem;
        color: white; background: linear-gradient(115deg,#071d49 0%,#123a70 72%,#007fa3 100%);
        border-left: 8px solid var(--cyan); box-shadow: 0 12px 32px rgba(7,29,73,.14);
    }
    .hero .eyebrow { color:#72d5ed; font-size:.78rem; font-weight:800; letter-spacing:.15em; }
    .hero h1 { color:white; margin:.35rem 0 .45rem; font-size:2.35rem; line-height:1.08; }
    .hero p { margin:0; max-width:800px; color:#eaf8fc; font-size:1.04rem; }
    .section-label { color:#007fa3; font-size:.76rem; font-weight:800; letter-spacing:.13em; }
    .status-card { background:white; border:1px solid #d9e4eb; border-top:4px solid #00b5e2;
        padding:1rem 1.2rem; border-radius:3px; margin-bottom:1rem; }
    .status-card strong { color:#071d49; font-size:1.05rem; }
    div.stButton > button { min-height:3rem; font-weight:800; border-radius:2px; letter-spacing:.02em; }
    div.stButton > button[kind="primary"] { background:#00a6ce; border-color:#00a6ce; color:white; }
    div.stButton > button[kind="primary"]:hover { background:#007fa3; border-color:#007fa3; }
    div[data-testid="stMetric"] { background:white; border:1px solid #d9e4eb; padding:1rem; border-radius:3px; }
    div[data-testid="stMetricValue"] { color:#071d49; }
    [data-testid="stDataFrame"], [data-testid="stImage"] { border:1px solid #d9e4eb; }
    h2, h3 { color:#071d49; }
    </style>
    """,
    unsafe_allow_html=True,
)


def new_state() -> dict[str, Any]:
    return {
        "running": False, "mode": None, "started": None, "finished": None,
        "camera": None, "sensor": None, "camera_df": pd.DataFrame(),
        "sensor_df": pd.DataFrame(), "latest_frame": None, "latest_row": None,
        "errors": [], "threads": [], "lock": threading.Lock(),
        "s3_enabled": False, "s3_bucket": "", "sensor_uploader": None,
        "sensor_s3_uri": "", "sensor_uploads": 0,
        "simulation_context": None, "simulation_predictions": [],
    }


if "acquisition" not in st.session_state:
    st.session_state.acquisition = new_state()
state = st.session_state.acquisition


def camera_worker(shared: dict[str, Any]) -> None:
    camera = shared["camera"]

    def on_frame(frame, _record):
        with shared["lock"]:
            shared["latest_frame"] = frame.copy()

    try:
        result = camera.run(on_frame=on_frame)
        with shared["lock"]:
            shared["camera_df"] = result
    except Exception as error:
        with shared["lock"]:
            shared["errors"].append(f"Camera: {error}")


def sensor_worker(shared: dict[str, Any]) -> None:
    sensor = shared["sensor"]
    uploader = shared.get("sensor_uploader")
    simulation_context = shared.get("simulation_context")

    def on_sample(row):
        with shared["lock"]:
            shared["latest_row"] = row
        if simulation_context is not None:
            bundle = simulation_context["bundle"]
            composition = simulation_context["composition"]
            tc_values = [
                float(value) for key, value in row.items() if key.startswith("TC")
            ]
            sample_temperature = sum(tc_values) / len(tc_values)
            model_row = {
                column: composition[index]
                for index, column in enumerate(COMPOSITION_COLS)
            }
            model_row.update({phase: 0.0 for phase in bundle.phase_cols})
            model_row.update({
                "Furnace_Temp_C": float(row["TC01"]),
                "Sample_Temp_C": sample_temperature,
                "Stage_Label": int(row["stage_id"]),
                "Elapsed_min": int(row["sample_id"]),
                "Mass_g": simulation_context["mass"],
            })
            properties = predict_properties(bundle, model_row)
            phases = predict_phases(bundle, sample_temperature, composition)
            with shared["lock"]:
                shared["simulation_predictions"].append({
                    "sample_id": int(row["sample_id"]),
                    "Furnace_Temp_C": float(row["TC01"]),
                    "Sample_Temp_C": sample_temperature,
                    **properties,
                    **phases,
                })
        if uploader is not None:
            uri = uploader.upload_file(
                sensor.csv_path,
                sensor.csv_path.name,
                content_type="text/csv",
            )
            with shared["lock"]:
                shared["sensor_s3_uri"] = uri
                shared["sensor_uploads"] += 1

    try:
        result = sensor.run(on_sample=on_sample)
        with shared["lock"]:
            shared["sensor_df"] = result
    except Exception as error:
        with shared["lock"]:
            shared["errors"].append(f"NI-9213: {error}")


def monitor_worker(shared: dict[str, Any]) -> None:
    workers = list(shared["threads"])
    for worker in workers:
        worker.join()
    with shared["lock"]:
        shared["running"] = False
        shared["finished"] = datetime.now()


def start_collection(mode: str, settings: dict[str, Any]) -> None:
    global state
    state = new_state()
    state["running"] = True
    state["mode"] = mode
    state["started"] = datetime.now()

    if mode in ("Camera", "Camera + sensors"):
        s3_uploader = None
        if settings["s3_enabled"]:
            s3_uploader = S3FrameUploader(
                bucket=settings["s3_bucket"],
                prefix=settings["s3_prefix"],
                region=settings["s3_region"],
            )
            state["s3_enabled"] = True
            state["s3_bucket"] = settings["s3_bucket"]
        state["camera"] = CameraFrameCapture(
            camera_index=settings["camera_index"], duration=settings["duration"],
            output_folder=CAMERA_OUTPUT, target_fps=settings["fps"],
            jpeg_quality=settings["quality"], show_preview=False,
            s3_uploader=s3_uploader,
        )
        state["threads"].append(
            threading.Thread(target=camera_worker, args=(state,), daemon=True)
        )
    if mode in ("Sensors", "Camera + sensors"):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        devices = [x.strip() for x in settings["devices"].split(",") if x.strip()] or None
        generated_timeline = build_timeline(settings["sensor_schedule"])
        state["simulation_context"] = settings["simulation_context"]
        state["sensor"] = NI9213Acquisition(
            sample_interval=settings["interval"], duration=None,
            csv_path=SENSOR_OUTPUT / f"temperatures_{stamp}.csv", device_names=devices,
            generated_timeline=generated_timeline,
        )
        if settings["s3_enabled"]:
            state["sensor_uploader"] = S3FrameUploader(
                bucket=settings["s3_bucket"],
                prefix=settings["sensor_s3_prefix"],
                region=settings["s3_region"],
            )
            state["s3_enabled"] = True
            state["s3_bucket"] = settings["s3_bucket"]
        state["threads"].append(
            threading.Thread(target=sensor_worker, args=(state,), daemon=True)
        )
    st.session_state.acquisition = state
    for worker in state["threads"]:
        worker.start()
    threading.Thread(target=monitor_worker, args=(state,), daemon=True).start()


def stop_collection() -> None:
    if state.get("camera") is not None:
        state["camera"].stop()
    if state.get("sensor") is not None:
        state["sensor"].stop()


def frame_dataframe(
    shared: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Any, Any, list]:
    with shared["lock"]:
        camera = shared["camera"]
        sensor = shared["sensor"]
        # The acquisition workers append to ``records`` concurrently.  Give
        # pandas a stable snapshot; otherwise its separate column/index passes
        # can observe different list lengths and raise a length-mismatch error.
        camera_records = list(camera.records) if camera else None
        sensor_records = list(sensor.records) if sensor else None
        camera_df = (
            pd.DataFrame(camera_records, columns=camera.METADATA_FIELDS)
            if camera_records is not None
            else shared["camera_df"].copy()
        )
        sensor_df = (
            pd.DataFrame(sensor_records)
            if sensor_records is not None
            else shared["sensor_df"].copy()
        )
        prediction_df = pd.DataFrame(list(shared["simulation_predictions"]))
        frame = shared["latest_frame"].copy() if shared["latest_frame"] is not None else None
        row = dict(shared["latest_row"]) if shared["latest_row"] else None
        errors = list(shared["errors"])
    return camera_df, sensor_df, prediction_df, frame, row, errors


st.markdown(
    """<div class="hero"><div class="eyebrow">BCAST · SMART-HEAT RESEARCH PLATFORM</div>
    <h1>Live data acquisition</h1><p>Synchronised visual and thermocouple evidence for advanced
    solidification and heat-treatment experiments.</p></div>""", unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### SMART-HEAT")
    st.caption("DATA ACQUISITION CONSOLE")
    mode = st.radio("Collection mode", ["Camera", "Sensors", "Camera + sensors"],
                    index=2, disabled=state["running"])
    st.divider()
    duration = st.number_input("Run duration (seconds)", 1.0, 86400.0, 20.0, 1.0,
                               disabled=state["running"])
    if mode in ("Camera", "Camera + sensors"):
        st.markdown("#### Camera")
        camera_index = st.number_input("Camera index", 0, 20, 0, 1, disabled=state["running"])
        fps = st.number_input("Capture rate (FPS)", .1, 120.0, 10.0, .5,
                              disabled=state["running"])
        quality = st.slider("JPEG quality", 1, 100, 95, disabled=state["running"])
    else:
        camera_index, fps, quality = 0, 10.0, 95
    if mode in ("Sensors", "Camera + sensors"):
        st.markdown("#### NI-9213")
        st.caption("Temporary mode: signals are generated from the optimized schedule.")
        interval = st.number_input("Seconds per timeline minute", .05, 60.0, .25, .05,
                                   disabled=state["running"])
        devices = st.text_input("NI MAX devices (temporarily disabled)", disabled=True,
                                placeholder="cDAQ1Mod1, cDAQ2Mod1")
    else:
        interval, devices = 1.0, ""

    st.markdown("#### Amazon S3")
    configured_bucket = os.getenv("AWS_S3_BUCKET", "")
    s3_enabled = st.checkbox(
        "Upload collected data to S3",
        value=bool(configured_bucket),
        disabled=state["running"],
    )
    s3_bucket = st.text_input(
        "S3 bucket",
        value=configured_bucket,
        placeholder="smart-camera-data",
        disabled=state["running"] or not s3_enabled,
    ).strip()
    s3_prefix = st.text_input(
        "Camera S3 prefix",
        value=os.getenv("AWS_S3_PREFIX", "camera"),
        disabled=state["running"] or not s3_enabled,
    ).strip("/ ")
    sensor_s3_prefix = st.text_input(
        "Sensor S3 prefix",
        value=os.getenv("AWS_S3_SENSOR_PREFIX", "sensor"),
        disabled=state["running"] or not s3_enabled,
    ).strip("/ ")
    s3_region = st.text_input(
        "AWS region",
        value=os.getenv("AWS_DEFAULT_REGION") or os.getenv("AWS_REGION", "us-east-1"),
        disabled=state["running"] or not s3_enabled,
    ).strip()
    if s3_enabled and s3_bucket:
        destinations = []
        if mode in ("Camera", "Camera + sensors"):
            destinations.append(f"s3://{s3_bucket}/{s3_prefix}/")
        if mode in ("Sensors", "Camera + sensors"):
            destinations.append(f"s3://{s3_bucket}/{sensor_s3_prefix}/")
        st.success("Cloud upload enabled: " + " and ".join(destinations))
    elif s3_enabled:
        st.error("Enter an S3 bucket name before starting.")

settings = {"duration": float(duration), "camera_index": int(camera_index),
            "fps": float(fps), "quality": int(quality), "interval": float(interval),
            "devices": devices, "s3_enabled": s3_enabled, "s3_bucket": s3_bucket,
            "s3_prefix": s3_prefix, "sensor_s3_prefix": sensor_s3_prefix,
            "s3_region": s3_region,
            "sensor_schedule": st.session_state.get("optimized_schedule"),
            "simulation_context": st.session_state.get(
                "data_acquisition_simulation_context"
            )}

s3_configuration_invalid = bool(s3_enabled and not s3_bucket)
sensor_schedule_invalid = bool(
    mode in ("Sensors", "Camera + sensors") and not settings["sensor_schedule"]
)
model_context_invalid = bool(mode == "Sensors" and not settings["simulation_context"])

control_left, control_right = st.columns([1, 3])
with control_left:
    if state["running"]:
        if st.button("■  Stop collection", type="primary", width="stretch"):
            stop_collection()
            st.rerun()
    elif st.button(
        "Start simulation" if mode == "Sensors" else "▶  Start collection",
        type="primary",
        width="stretch",
        disabled=(s3_configuration_invalid or sensor_schedule_invalid or model_context_invalid),
    ):
        start_collection(mode, settings)
        st.rerun()
with control_right:
    if state["running"]:
        st.markdown('<div class="status-card"><strong>🟢 ACQUIRING</strong><br>Data are being written to disk in real time.</div>', unsafe_allow_html=True)
    elif state["finished"]:
        st.markdown('<div class="status-card"><strong>✓ RUN COMPLETE</strong><br>The acquisition is ready to review and export.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-card"><strong>READY</strong><br>Configure hardware and start collection.</div>', unsafe_allow_html=True)

if sensor_schedule_invalid:
    st.warning(
        "Generate an optimized schedule on the Heat Treatment Optimizer page "
        "before starting schedule-based sensor collection."
    )
elif model_context_invalid:
    st.warning(
        "Open Heat Treatment Optimizer first so its trained prediction models "
        "and selected sample inputs are available to this simulation."
    )


@st.fragment(run_every=0.5)
def live_dashboard() -> None:
    camera_df, sensor_df, prediction_df, frame, row, errors = frame_dataframe(state)
    for error in errors:
        st.error(error)

    active_mode = state["mode"] or mode
    has_camera = active_mode in ("Camera", "Camera + sensors")
    has_sensor = active_mode in ("Sensors", "Camera + sensors")
    sensor_simulation_only = active_mode == "Sensors"
    if not sensor_simulation_only:
        st.markdown('<div class="section-label">LIVE EXPERIMENT VIEW</div>', unsafe_allow_html=True)
    if has_camera and has_sensor:
        camera_col, sensor_col = st.columns([1.15, 1], gap="large")
    elif has_camera:
        camera_col, sensor_col = st.container(), None
    else:
        camera_col, sensor_col = None, st.container()

    if camera_col is not None:
        with camera_col:
            st.subheader("Camera stream")
            if frame is not None:
                st.image(frame, channels="BGR", width="stretch")
            else:
                st.info("Camera preview will appear when the first frame arrives.")
            c1, c2 = st.columns(2)
            c1.metric("Frames", len(camera_df))
            if not camera_df.empty:
                c2.metric("Latest frame", f"#{int(camera_df.iloc[-1]['frame_id']):06d}")
            if state.get("s3_enabled"):
                uploaded = (
                    camera_df["s3_uri"].fillna("").astype(str).str.startswith("s3://").sum()
                    if "s3_uri" in camera_df else 0
                )
                st.metric("Frames uploaded to S3", f"{uploaded} / {len(camera_df)}")
                st.caption(f"Bucket: s3://{state['s3_bucket']}/")

    if sensor_col is not None:
        with sensor_col:
            st.subheader("Thermocouple stream")
            if state.get("sensor") is not None and state["sensor"].generated_timeline is not None:
                st.caption(
                    "TC01 is the exact build_timeline temperature; TC02–TC16 "
                    "contain small calibration, drift, wave, and noise variations."
                )
            temp_columns = [c for c in sensor_df.columns if str(c).startswith("TC")]
            if sensor_simulation_only:
                if temp_columns:
                    with st.expander(
                        "View all 16 generated thermocouple signals",
                        expanded=True,
                    ):
                        st.line_chart(
                            sensor_df.set_index("sample_id")[temp_columns],
                            x_label="Simulated minute",
                            y_label="Temperature (°C)",
                            height=430,
                        )
                else:
                    st.info("Temperature traces will appear when the first sample arrives.")

                if not sensor_df.empty:
                    st.divider()
                    st.markdown(
                        '<div class="section-label">DATA REVIEW & EXPORT</div>',
                        unsafe_allow_html=True,
                    )
                    sensor_filename = (
                        state["sensor"].csv_path.name
                        if state.get("sensor")
                        else "sensor_data.csv"
                    )
                    st.dataframe(sensor_df.tail(250), width="stretch", hide_index=True)
                    st.download_button(
                        "Download sensor CSV",
                        sensor_df.to_csv(index=False).encode("utf-8"),
                        sensor_filename,
                        "text/csv",
                        key="download_sensor_simulation",
                    )

                st.divider()
                st.subheader("3. Live process simulation")
                st.caption(
                    "Follow the optimized schedule through its generated NI-9213 "
                    "thermocouple signals. TC01 is the original build_timeline pattern."
                )
                if prediction_df.empty:
                    st.info(
                        "Thermal, property, and phase charts will appear when "
                        "the first simulated sensor sample arrives."
                    )
                else:
                    live_predictions = prediction_df.set_index("sample_id")
                    chart_left, chart_right = st.columns([1.15, 1], gap="large")
                    with chart_left:
                        st.markdown("##### Thermal profile")
                        st.line_chart(
                            live_predictions[["Furnace_Temp_C", "Sample_Temp_C"]],
                            x_label="Simulated minute",
                            y_label="Temperature (°C)",
                            height=390,
                        )
                    with chart_right:
                        st.markdown("##### Predicted mechanical properties")
                        property_columns = [
                            column for column in PROPERTY_TARGETS
                            if column in live_predictions.columns
                        ]
                        if property_columns:
                            st.line_chart(
                                live_predictions[property_columns],
                                x_label="Simulated minute",
                                height=390,
                            )

                    st.markdown("##### Predicted phase fractions")
                    context = state.get("simulation_context") or {}
                    bundle = context.get("bundle")
                    phase_columns = [
                        column for column in getattr(bundle, "phase_cols", [])
                        if column in live_predictions.columns
                    ]
                    if phase_columns:
                        st.line_chart(
                            live_predictions[phase_columns],
                            x_label="Simulated minute",
                            y_label="Phase fraction",
                            height=390,
                        )
                    else:
                        st.info("No phase-fraction outputs are available from the model.")
            elif temp_columns:
                st.line_chart(
                    sensor_df.set_index("sample_id")[temp_columns],
                    x_label="Sample",
                    y_label="Temperature (°C)",
                    height=390,
                )
            else:
                st.info("Temperature traces will appear when the first sample arrives.")
            s1, s2 = st.columns(2)
            s1.metric("Samples", len(sensor_df))
            if row:
                values = [v for k, v in row.items() if k.startswith("TC")]
                if values:
                    s2.metric("Latest mean", f"{sum(values)/len(values):.2f} °C")

            if sensor_simulation_only and row and "stage_id" in row:
                timeline = state["sensor"].generated_timeline if state.get("sensor") else None
                total_minutes = len(timeline[0]) if timeline else len(sensor_df)
                completed = min(int(row["sample_id"]) + 1, max(total_minutes, 1))
                stage_id = int(row["stage_id"])
                furnace_id = int(row["furnace_id"])
                stage_name = IDX_TO_STAGE_NAME.get(stage_id, f"Stage {stage_id}")
                st.progress(
                    completed / max(total_minutes, 1),
                    text=f"Simulated minute {completed} of {total_minutes}",
                )
                process_1, process_2, process_3 = st.columns(3)
                process_1.metric("Timeline setpoint", f"{float(row['TC01']):.1f} °C")
                process_2.metric("Active stage", stage_name.replace("_", " ").title())
                process_3.metric("Active furnace", furnace_id)

            if state.get("sensor_uploader") is not None:
                st.metric("Sensor CSV uploads", state.get("sensor_uploads", 0))
                if state.get("sensor_s3_uri"):
                    st.caption(f"Cloud CSV: {state['sensor_s3_uri']}")

    if (not camera_df.empty or not sensor_df.empty) and not sensor_simulation_only:
        st.divider()
        st.markdown('<div class="section-label">DATA REVIEW & EXPORT</div>', unsafe_allow_html=True)
        tab_names, frames = [], []
        if not camera_df.empty:
            tab_names.append("Camera metadata")
            frames.append((camera_df, "camera_metadata.csv"))
        if not sensor_df.empty:
            tab_names.append("Sensor readings")
            filename = state["sensor"].csv_path.name if state.get("sensor") else "sensor_data.csv"
            frames.append((sensor_df, filename))
        tabs = st.tabs(tab_names)
        for index, (tab, (data, filename)) in enumerate(zip(tabs, frames)):
            with tab:
                st.dataframe(data.tail(250), width="stretch", hide_index=True)
                st.download_button("Download CSV", data.to_csv(index=False).encode("utf-8"),
                                   filename, "text/csv", key=f"download_{index}")


live_dashboard()
st.caption("BCAST-inspired research interface · SMART-HEAT · Data are retained even when a run is stopped early.")
