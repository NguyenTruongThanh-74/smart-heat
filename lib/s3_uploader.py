"""Small Amazon S3 upload helper for SMART-HEAT acquisition files."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from typing import Any, Optional


class S3FrameUploader:
    """Upload acquisition files to one S3 bucket using boto3 credentials."""

    def __init__(
        self,
        bucket: str,
        prefix: str = "camera",
        region: Optional[str] = None,
        client: Any = None,
    ) -> None:
        if not bucket.strip():
            raise ValueError("S3 bucket name cannot be empty.")

        self.bucket = bucket.strip()
        self.prefix = prefix.strip("/ ")
        self.region = region or None
        self._client = client

    @classmethod
    def from_environment(cls) -> Optional["S3FrameUploader"]:
        """Create an uploader when ``AWS_S3_BUCKET`` is configured."""
        bucket = os.getenv("AWS_S3_BUCKET", "").strip()
        if not bucket:
            return None
        return cls(
            bucket=bucket,
            prefix=os.getenv("AWS_S3_PREFIX", "camera"),
            region=os.getenv("AWS_DEFAULT_REGION") or os.getenv("AWS_REGION"),
        )

    @property
    def client(self):
        """Build the boto3 client lazily so local-only capture needs no boto3."""
        if self._client is None:
            try:
                import boto3
            except ImportError as error:
                raise RuntimeError(
                    "S3 upload is enabled but boto3 is not installed. "
                    "Run 'python -m pip install boto3'."
                ) from error
            self._client = boto3.client("s3", region_name=self.region)
        return self._client

    def upload_frame(self, filepath: str | Path, object_name: str) -> str:
        """Upload one JPEG and return its stable ``s3://`` URI."""
        return self.upload_file(filepath, object_name, content_type="image/jpeg")

    def upload_file(
        self,
        filepath: str | Path,
        object_name: str,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Upload a local file below this uploader's prefix and return its URI."""
        local_path = Path(filepath)
        key_parts = [part for part in (self.prefix, object_name) if part]
        key = str(PurePosixPath(*key_parts))
        self.client.upload_file(
            str(local_path),
            self.bucket,
            key,
            ExtraArgs={"ContentType": content_type},
        )
        print(f"Uploaded file to s3://{self.bucket}/{key}")
        return f"s3://{self.bucket}/{key}"
