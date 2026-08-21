r"""Near-real-time SMART-HEAT camera viewer backed by Amazon S3.

Run from the repository root with:
    .\.venv\Scripts\streamlit.exe run client_server\app.py
"""

from __future__ import annotations

import os
from collections import deque
from datetime import datetime, timezone
from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="SMART-HEAT | Cloud Camera Viewer",
    page_icon="📷",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1450px; padding-top: 1.4rem; }
    [data-testid="stMetric"] { border: 1px solid #d9e4eb; padding: 1rem; border-radius: 6px; }
    [data-testid="stImage"] { border: 1px solid #d9e4eb; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def make_s3_client(region: str):
    """Create one reusable S3 client using boto3's normal credential chain."""
    try:
        import boto3
    except ImportError as error:
        raise RuntimeError(
            "boto3 is not installed. Run "
            "'.\\.venv\\Scripts\\python.exe -m pip install -r "
            "client_server\\requirements.txt'."
        ) from error
    return boto3.client("s3", region_name=region or None)


def latest_capture_prefix(client: Any, bucket: str, root_prefix: str) -> str | None:
    """Return the capture folder containing the most recently uploaded image.

    S3 folders are only key prefixes and do not have reliable modification
    times of their own.  Inspecting the images prevents an old folder from
    being selected because of folder-name ordering or a capture-machine clock
    that was changed.
    """
    root = root_prefix.strip("/ ")
    root = f"{root}/" if root else ""
    paginator = client.get_paginator("list_objects_v2")
    prefixes: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=root, Delimiter="/"):
        prefixes.extend(item["Prefix"] for item in page.get("CommonPrefixes", []))
    captures = [prefix for prefix in prefixes if prefix.rstrip("/").split("/")[-1].startswith("capture_")]
    newest_capture = None
    newest_modified = None
    for capture in captures:
        frames_prefix = f"{capture}frames/"
        for page in paginator.paginate(Bucket=bucket, Prefix=frames_prefix):
            for item in page.get("Contents", []):
                if not item["Key"].lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                if newest_modified is None or item["LastModified"] > newest_modified:
                    newest_capture = capture
                    newest_modified = item["LastModified"]
    return newest_capture


def list_new_frames(
    client: Any,
    bucket: str,
    frames_prefix: str,
    start_after: str = "",
) -> list[dict]:
    """List JPEG objects created after the last key seen by this browser session."""
    paginator = client.get_paginator("list_objects_v2")
    request: dict[str, Any] = {"Bucket": bucket, "Prefix": frames_prefix}
    if start_after:
        request["StartAfter"] = start_after
    objects: list[dict] = []
    for page in paginator.paginate(**request):
        objects.extend(
            item for item in page.get("Contents", [])
            if item["Key"].lower().endswith((".jpg", ".jpeg", ".png"))
        )
    return objects


def read_frame(client: Any, bucket: str, key: str) -> bytes:
    """Download one private S3 image into memory."""
    response = client.get_object(Bucket=bucket, Key=key)
    return response["Body"].read()


def latest_sensor_object(client: Any, bucket: str, sensor_prefix: str) -> dict | None:
    """Find the most recently modified CSV anywhere below the sensor prefix."""
    prefix = sensor_prefix.strip("/ ")
    prefix = f"{prefix}/" if prefix else ""
    paginator = client.get_paginator("list_objects_v2")
    latest = None
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            if not item["Key"].lower().endswith(".csv"):
                continue
            if latest is None or item["LastModified"] > latest["LastModified"]:
                latest = item
    return latest


def read_sensor_csv(client: Any, bucket: str, key: str) -> pd.DataFrame:
    """Download a private sensor CSV from S3 into a dataframe."""
    response = client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(BytesIO(response["Body"].read()))


def reset_viewer_state() -> None:
    st.session_state.viewer_capture = None
    st.session_state.viewer_last_key = ""
    st.session_state.viewer_frames = deque(maxlen=24)
    st.session_state.viewer_sensor_identity = None
    st.session_state.viewer_sensor_df = pd.DataFrame()


if "viewer_frames" not in st.session_state:
    reset_viewer_state()
if "viewer_sensor_identity" not in st.session_state:
    st.session_state.viewer_sensor_identity = None
if "viewer_sensor_df" not in st.session_state:
    st.session_state.viewer_sensor_df = pd.DataFrame()

st.title("SMART-HEAT cloud camera")
st.caption("Near-real-time private S3 viewer · the page checks for a new frame every second")

with st.sidebar:
    st.header("S3 connection")
    bucket = st.text_input("Bucket", value=os.getenv("AWS_S3_BUCKET", "smart-camera-data")).strip()
    root_prefix = st.text_input("Root prefix", value=os.getenv("AWS_S3_PREFIX", "camera")).strip("/ ")
    sensor_prefix = st.text_input(
        "Sensor prefix",
        value=os.getenv("AWS_S3_SENSOR_PREFIX", "sensor"),
    ).strip("/ ")
    region = st.text_input(
        "AWS region",
        value=os.getenv("AWS_DEFAULT_REGION") or os.getenv("AWS_REGION", "us-east-1"),
    ).strip()
    gallery_size = st.slider("Recent frames", min_value=1, max_value=12, value=4)
    if st.button("Reconnect", width="stretch"):
        make_s3_client.clear()
        reset_viewer_state()
        st.rerun()
    st.info("S3 objects remain private. This viewer uses your configured AWS credentials.")


@st.fragment(run_every=1.0)
def live_cloud_view() -> None:
    if not bucket:
        st.warning("Enter an S3 bucket name in the sidebar.")
        return

    try:
        client = make_s3_client(region)
        capture_prefix = latest_capture_prefix(client, bucket, root_prefix)
        if capture_prefix is None:
            st.info(f"Waiting for captures under s3://{bucket}/{root_prefix}/")
            return

        if capture_prefix != st.session_state.viewer_capture:
            st.session_state.viewer_capture = capture_prefix
            st.session_state.viewer_last_key = ""
            st.session_state.viewer_frames = deque(maxlen=24)

        frames_prefix = f"{capture_prefix}frames/"
        new_frames = list_new_frames(
            client,
            bucket,
            frames_prefix,
            st.session_state.viewer_last_key,
        )
        for frame in new_frames:
            st.session_state.viewer_frames.append(frame)
        if new_frames:
            st.session_state.viewer_last_key = max(frame["Key"] for frame in new_frames)

        frames = list(st.session_state.viewer_frames)
        if not frames:
            st.info(f"Waiting for frames under s3://{bucket}/{frames_prefix}")
            return

        latest = max(frames, key=lambda item: item["LastModified"])
        now = datetime.now(timezone.utc)
        lag = max((now - latest["LastModified"]).total_seconds(), 0.0)

        metric_1, metric_2, metric_3 = st.columns(3)
        metric_1.metric("Latest frame", latest["Key"].split("/")[-1])
        metric_2.metric("S3 delay", f"{lag:.1f} s")
        metric_3.metric("Current capture", capture_prefix.rstrip("/").split("/")[-1])

        st.image(
            read_frame(client, bucket, latest["Key"]),
            caption=f"s3://{bucket}/{latest['Key']}",
            width="stretch",
        )

        recent = list(reversed(frames))[:gallery_size]
        if len(recent) > 1:
            st.subheader("Recent frames")
            columns = st.columns(min(4, len(recent)))
            for index, frame in enumerate(recent):
                columns[index % len(columns)].image(
                    read_frame(client, bucket, frame["Key"]),
                    caption=frame["Key"].split("/")[-1],
                    width="stretch",
                )
    except Exception as error:
        st.error(f"Cannot read S3 camera frames: {error}")


live_cloud_view()


@st.fragment(run_every=1.0)
def live_sensor_view() -> None:
    st.divider()
    st.subheader("Sensor data")
    if not bucket:
        st.warning("Enter an S3 bucket name in the sidebar.")
        return

    try:
        client = make_s3_client(region)
        sensor_object = latest_sensor_object(client, bucket, sensor_prefix)
        if sensor_object is None:
            st.info(f"Waiting for a sensor CSV under s3://{bucket}/{sensor_prefix}/")
            return

        identity = (sensor_object["Key"], sensor_object.get("ETag"))
        if identity != st.session_state.viewer_sensor_identity:
            st.session_state.viewer_sensor_df = read_sensor_csv(
                client, bucket, sensor_object["Key"]
            )
            st.session_state.viewer_sensor_identity = identity

        sensor_df = st.session_state.viewer_sensor_df
        lag = max(
            (datetime.now(timezone.utc) - sensor_object["LastModified"]).total_seconds(),
            0.0,
        )
        metric_1, metric_2, metric_3 = st.columns(3)
        metric_1.metric("Samples", len(sensor_df))
        metric_2.metric("S3 delay", f"{lag:.1f} s")
        metric_3.metric("Sensor file", sensor_object["Key"].split("/")[-1])

        temperature_columns = [
            column for column in sensor_df.columns
            if str(column).upper().startswith("TC")
        ]
        if temperature_columns:
            chart_data = sensor_df[temperature_columns]
            if "sample_id" in sensor_df.columns:
                chart_data = sensor_df.set_index("sample_id")[temperature_columns]
            st.line_chart(chart_data, x_label="Sample", y_label="Temperature (°C)")

        st.dataframe(sensor_df.tail(250), width="stretch", hide_index=True)
        st.caption(f"Source: s3://{bucket}/{sensor_object['Key']}")
    except Exception as error:
        st.error(f"Cannot read S3 sensor data: {error}")


live_sensor_view()
