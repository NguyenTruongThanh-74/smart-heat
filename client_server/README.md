# SMART-HEAT S3 client viewer

This is a read-only Streamlit website that polls the newest camera capture in
Amazon S3 every second. It chooses the capture folder containing the image with
the newest S3 `LastModified` timestamp, then reads frames from that folder. The
bucket stays private and authentication comes from
the standard AWS credential chain (for example, credentials created by
`aws configure`).

## Run

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r client_server\requirements.txt
$env:AWS_S3_BUCKET = "smart-camera-data"
$env:AWS_S3_PREFIX = "camera"
$env:AWS_S3_SENSOR_PREFIX = "sensor"
$env:AWS_DEFAULT_REGION = "us-east-1"
.\.venv\Scripts\streamlit.exe run client_server\app.py
```

The IAM identity used by the viewer requires these read-only actions:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:ListBucket"],
      "Resource": "arn:aws:s3:::smart-camera-data",
      "Condition": {
        "StringLike": {"s3:prefix": ["camera", "camera/*", "sensor", "sensor/*"]}
      }
    },
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject"],
      "Resource": [
        "arn:aws:s3:::smart-camera-data/camera/*",
        "arn:aws:s3:::smart-camera-data/sensor/*"
      ]
    }
  ]
}
```

Uploads and this viewer are decoupled. Keep `data_collection_app.py` running on
the capture computer and open this client website from any computer that has
the required AWS credentials and network access.

The sensor viewer searches recursively below `sensor/` for the CSV with the
newest S3 modification time. It supports keys such as `sensor/readings.csv` or
`sensor/run_20260819/readings.csv`. If the same CSV key is overwritten with new
samples, its S3 ETag changes and the table and chart refresh automatically.

## Smooth AJAX website (recommended)

For a stable page that updates only changed content instead of rerunning
Streamlit widgets, run:

```powershell
.\.venv\Scripts\python.exe client_server\web_app.py
```

Open `http://localhost:8502`. The browser polls `/api/state`, keeps the current
image visible while the next image downloads, and rebuilds the table only when
the sensor CSV ETag changes. The Flask server keeps AWS credentials private;
the browser never receives them.
