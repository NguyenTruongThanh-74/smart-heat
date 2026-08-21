"""Smooth AJAX client for near-real-time SMART-HEAT S3 data."""

from __future__ import annotations

import os
import threading
import time
from io import BytesIO
from typing import Any

import boto3
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request


BUCKET = os.getenv("AWS_S3_BUCKET", "smart-camera-data")
CAMERA_PREFIX = os.getenv("AWS_S3_PREFIX", "camera").strip("/ ")
SENSOR_PREFIX = os.getenv("AWS_S3_SENSOR_PREFIX", "sensor").strip("/ ")
REGION = os.getenv("AWS_DEFAULT_REGION") or os.getenv("AWS_REGION", "us-east-1")
POLL_CACHE_SECONDS = float(os.getenv("S3_POLL_CACHE_SECONDS", "0.75"))

app = Flask(__name__)
s3 = boto3.client("s3", region_name=REGION)
cache_lock = threading.Lock()
cache: dict[str, Any] = {
    "checked_at": 0.0,
    "camera": None,
    "sensor": None,
    "sensor_rows": [],
    "sensor_columns": [],
    "sensor_identity": None,
}


def newest_object(prefix: str, suffixes: tuple[str, ...]) -> dict | None:
    """Return the newest matching S3 object under a prefix."""
    paginator = s3.get_paginator("list_objects_v2")
    latest = None
    for page in paginator.paginate(Bucket=BUCKET, Prefix=f"{prefix}/"):
        for item in page.get("Contents", []):
            if not item["Key"].lower().endswith(suffixes):
                continue
            if latest is None or item["LastModified"] > latest["LastModified"]:
                latest = item
    return latest


def json_value(value: Any) -> Any:
    """Convert pandas/numpy values into JSON-safe values."""
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def refresh_state() -> dict[str, Any]:
    """Refresh S3 state at most once per cache interval for all browsers."""
    with cache_lock:
        now = time.monotonic()
        if now - cache["checked_at"] < POLL_CACHE_SECONDS:
            return cache

        camera = newest_object(CAMERA_PREFIX, (".jpg", ".jpeg", ".png"))
        sensor = newest_object(SENSOR_PREFIX, (".csv",))
        cache["camera"] = camera
        cache["sensor"] = sensor

        sensor_identity = (sensor["Key"], sensor.get("ETag")) if sensor else None
        if sensor_identity != cache["sensor_identity"]:
            if sensor:
                body = s3.get_object(Bucket=BUCKET, Key=sensor["Key"])["Body"].read()
                frame = pd.read_csv(BytesIO(body)).tail(250)
                cache["sensor_columns"] = [str(column) for column in frame.columns]
                cache["sensor_rows"] = [
                    {str(column): json_value(value) for column, value in row.items()}
                    for row in frame.to_dict(orient="records")
                ]
            else:
                cache["sensor_columns"] = []
                cache["sensor_rows"] = []
            cache["sensor_identity"] = sensor_identity

        cache["checked_at"] = now
        return cache


def object_payload(item: dict | None) -> dict | None:
    if item is None:
        return None
    return {
        "key": item["Key"],
        "etag": item.get("ETag", "").strip('"'),
        "modified": item["LastModified"].isoformat(),
        "size": item["Size"],
    }


@app.get("/")
def index():
    return render_template("index.html", bucket=BUCKET)


@app.get("/api/state")
def api_state():
    try:
        state = refresh_state()
        return jsonify({
            "camera": object_payload(state["camera"]),
            "sensor": object_payload(state["sensor"]),
            "sensor_columns": state["sensor_columns"],
            "sensor_rows": state["sensor_rows"],
        })
    except Exception as error:
        return jsonify({"error": str(error)}), 500


@app.get("/api/frame")
def api_frame():
    key = request.args.get("key", "")
    allowed_prefix = f"{CAMERA_PREFIX}/"
    if not key.startswith(allowed_prefix) or not key.lower().endswith((".jpg", ".jpeg", ".png")):
        return jsonify({"error": "Invalid camera object key"}), 400
    try:
        result = s3.get_object(Bucket=BUCKET, Key=key)
        return Response(
            result["Body"].read(),
            mimetype=result.get("ContentType", "image/jpeg"),
            headers={"Cache-Control": "private, max-age=31536000, immutable"},
        )
    except Exception as error:
        return jsonify({"error": str(error)}), 502


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8502")), debug=False)
