"""BCAST-inspired Streamlit UI for SMART-HEAT hardware data collection.

Run separately from the modelling application:
    streamlit run data_collection_app.py
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from lib import CameraFrameCapture, NI9213Acquisition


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

    def on_sample(row):
        with shared["lock"]:
            shared["latest_row"] = row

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
        state["camera"] = CameraFrameCapture(
            camera_index=settings["camera_index"], duration=settings["duration"],
            output_folder=CAMERA_OUTPUT, target_fps=settings["fps"],
            jpeg_quality=settings["quality"], show_preview=False,
        )
        state["threads"].append(
            threading.Thread(target=camera_worker, args=(state,), daemon=True)
        )
    if mode in ("Sensors", "Camera + sensors"):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        devices = [x.strip() for x in settings["devices"].split(",") if x.strip()] or None
        state["sensor"] = NI9213Acquisition(
            sample_interval=settings["interval"], duration=settings["duration"],
            csv_path=SENSOR_OUTPUT / f"temperatures_{stamp}.csv", device_names=devices,
        )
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


def frame_dataframe(shared: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, Any, Any, list]:
    with shared["lock"]:
        camera = shared["camera"]
        sensor = shared["sensor"]
        camera_df = pd.DataFrame(camera.records).copy() if camera else shared["camera_df"].copy()
        sensor_df = pd.DataFrame(sensor.records).copy() if sensor else shared["sensor_df"].copy()
        frame = shared["latest_frame"].copy() if shared["latest_frame"] is not None else None
        row = dict(shared["latest_row"]) if shared["latest_row"] else None
        errors = list(shared["errors"])
    return camera_df, sensor_df, frame, row, errors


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
        interval = st.number_input("Sample interval (seconds)", .1, 3600.0, 1.0, .1,
                                   disabled=state["running"])
        devices = st.text_input("NI MAX devices (optional)", disabled=state["running"],
                                placeholder="cDAQ1Mod1, cDAQ2Mod1")
    else:
        interval, devices = 1.0, ""

settings = {"duration": float(duration), "camera_index": int(camera_index),
            "fps": float(fps), "quality": int(quality), "interval": float(interval),
            "devices": devices}

control_left, control_right = st.columns([1, 3])
with control_left:
    if state["running"]:
        if st.button("■  Stop collection", type="primary", use_container_width=True):
            stop_collection()
            st.rerun()
    elif st.button("▶  Start collection", type="primary", use_container_width=True):
        start_collection(mode, settings)
        st.rerun()
with control_right:
    if state["running"]:
        st.markdown('<div class="status-card"><strong>🟢 ACQUIRING</strong><br>Data are being written to disk in real time.</div>', unsafe_allow_html=True)
    elif state["finished"]:
        st.markdown('<div class="status-card"><strong>✓ RUN COMPLETE</strong><br>The acquisition is ready to review and export.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-card"><strong>READY</strong><br>Configure hardware and start collection.</div>', unsafe_allow_html=True)


@st.fragment(run_every=0.5)
def live_dashboard() -> None:
    camera_df, sensor_df, frame, row, errors = frame_dataframe(state)
    for error in errors:
        st.error(error)

    active_mode = state["mode"] or mode
    has_camera = active_mode in ("Camera", "Camera + sensors")
    has_sensor = active_mode in ("Sensors", "Camera + sensors")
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
                st.image(frame, channels="BGR", use_container_width=True)
            else:
                st.info("Camera preview will appear when the first frame arrives.")
            c1, c2 = st.columns(2)
            c1.metric("Frames", len(camera_df))
            if not camera_df.empty:
                c2.metric("Latest frame", f"#{int(camera_df.iloc[-1]['frame_id']):06d}")

    if sensor_col is not None:
        with sensor_col:
            st.subheader("Thermocouple stream")
            temp_columns = [c for c in sensor_df.columns if str(c).startswith("TC")]
            if temp_columns:
                st.line_chart(sensor_df.set_index("sample_id")[temp_columns],
                              x_label="Sample", y_label="Temperature (°C)", height=390)
            else:
                st.info("Temperature traces will appear when the first sample arrives.")
            s1, s2 = st.columns(2)
            s1.metric("Samples", len(sensor_df))
            if row:
                values = [v for k, v in row.items() if k.startswith("TC")]
                if values:
                    s2.metric("Latest mean", f"{sum(values)/len(values):.2f} °C")

    if not camera_df.empty or not sensor_df.empty:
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
                st.dataframe(data.tail(250), use_container_width=True, hide_index=True)
                st.download_button("Download CSV", data.to_csv(index=False).encode("utf-8"),
                                   filename, "text/csv", key=f"download_{index}")


live_dashboard()
st.caption("BCAST-inspired research interface · SMART-HEAT · Data are retained even when a run is stopped early.")
