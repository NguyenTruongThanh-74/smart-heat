"""Real-time OpenCV camera capture with frame and metadata storage."""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

import pandas as pd

if TYPE_CHECKING:
    from .s3_uploader import S3FrameUploader


class CameraFrameCapture:
    """Connect to a camera and acquire timestamped frames.

    Frames are written as JPEG files and metadata is appended to CSV after each
    successful frame. This means an interrupted acquisition retains everything
    captured before it stopped.

    Parameters
    ----------
    camera_index:
        OpenCV camera index. Usually 0 for the first camera.
    duration:
        Capture duration in seconds. Use ``None`` to run until Ctrl+C, ``q`` in
        the preview window, or a call to :meth:`stop` from a callback.
    output_folder:
        Parent output directory. Each run receives its own timestamped folder.
    target_fps:
        Optional maximum storage rate. ``None`` stores frames as fast as the
        camera supplies them.
    show_preview:
        Display a live OpenCV preview. Press ``q`` to stop it.
    s3_uploader:
        Optional :class:`S3FrameUploader`. When supplied, every locally saved
        JPEG is also uploaded to S3 before its metadata row is committed.
    """

    METADATA_FIELDS = [
        "frame_id",
        "timestamp",
        "elapsed_seconds",
        "camera_index",
        "width",
        "height",
        "filename",
        "filepath",
        "s3_uri",
    ]

    def __init__(
        self,
        camera_index: int = 0,
        duration: Optional[float] = 20.0,
        output_folder: str | Path = "real_camera_capture",
        target_fps: Optional[float] = None,
        show_preview: bool = False,
        jpeg_quality: int = 95,
        width: Optional[int] = None,
        height: Optional[int] = None,
        s3_uploader: Optional["S3FrameUploader"] = None,
    ) -> None:
        if camera_index < 0:
            raise ValueError("camera_index must be zero or greater.")
        if duration is not None and duration <= 0:
            raise ValueError("duration must be greater than zero or None.")
        if target_fps is not None and target_fps <= 0:
            raise ValueError("target_fps must be greater than zero or None.")
        if not 0 <= jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be between 0 and 100.")

        run_name = datetime.now().strftime("capture_%Y%m%d_%H%M%S")
        self.camera_index = int(camera_index)
        self.duration = float(duration) if duration is not None else None
        self.output_folder = Path(output_folder) / run_name
        self.frame_folder = self.output_folder / "frames"
        self.metadata_path = self.output_folder / "frame_metadata.csv"
        self.target_fps = float(target_fps) if target_fps is not None else None
        self.show_preview = show_preview
        self.jpeg_quality = int(jpeg_quality)
        self.requested_width = width
        self.requested_height = height
        self.s3_uploader = s3_uploader

        self.capture = None
        self.records: list[dict] = []
        self.latest_frame = None
        self.latest_record: Optional[dict] = None
        self.running = False

    @staticmethod
    def _cv2():
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError(
                "OpenCV is not installed. Run 'pip install opencv-python' in "
                "this project's environment."
            ) from error
        return cv2

    @property
    def is_connected(self) -> bool:
        return bool(self.capture is not None and self.capture.isOpened())

    def connect(self) -> "CameraFrameCapture":
        """Open the configured physical camera."""
        if self.is_connected:
            return self

        cv2 = self._cv2()
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
        capture = cv2.VideoCapture(self.camera_index, backend)
        if not capture.isOpened() and backend != cv2.CAP_ANY:
            capture.release()
            capture = cv2.VideoCapture(self.camera_index, cv2.CAP_ANY)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Cannot open camera index {self.camera_index}. Check the camera "
                "connection, privacy permission, and whether another program is using it."
            )

        if self.requested_width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
        if self.requested_height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)
        self.capture = capture
        return self

    def disconnect(self) -> None:
        """Release the camera and close preview windows."""
        self.running = False
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        if self.show_preview:
            self._cv2().destroyAllWindows()

    def stop(self) -> None:
        """Request the active capture loop to stop after its current frame."""
        self.running = False

    def camera_information(self) -> dict:
        """Return properties reported by the connected camera."""
        if not self.is_connected:
            self.connect()
        cv2 = self._cv2()
        return {
            "camera_index": self.camera_index,
            "width": int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "reported_fps": float(self.capture.get(cv2.CAP_PROP_FPS)),
        }

    def read_frame(self):
        """Read and return one frame from the camera."""
        if not self.is_connected:
            self.connect()
        success, frame = self.capture.read()
        if not success or frame is None:
            raise RuntimeError(f"Failed to read a frame from camera {self.camera_index}.")
        self.latest_frame = frame
        return frame

    def _print_configuration(self) -> None:
        information = self.camera_information()
        print("\nCamera connected successfully")
        print("-" * 60)
        print(f"Camera index: {information['camera_index']}")
        print(f"Resolution: {information['width']} x {information['height']}")
        print(f"Reported FPS: {information['reported_fps']:.2f}")
        print(f"Frames: {self.frame_folder.resolve()}")
        print(f"Metadata: {self.metadata_path.resolve()}")
        print("-" * 60)

    def run(
        self,
        on_frame: Optional[Callable[[object, dict], None]] = None,
    ) -> pd.DataFrame:
        """Capture frames, save them in real time, and return their metadata.

        The optional callback receives ``(frame, metadata)`` after each frame is
        saved. It can perform computer vision, update an interface, or call
        :meth:`stop` when an application-specific condition is met.
        """
        cv2 = self._cv2()
        self.connect()
        self.frame_folder.mkdir(parents=True, exist_ok=True)
        self.records = []
        self.latest_record = None
        self.running = True
        self._print_configuration()
        print("Starting capture. Press Ctrl+C or q in the preview to stop.\n")

        start_time = time.perf_counter()
        next_frame_time = start_time
        frame_id = 0

        try:
            with self.metadata_path.open("w", newline="", encoding="utf-8") as metadata_file:
                writer = csv.DictWriter(metadata_file, fieldnames=self.METADATA_FIELDS)
                writer.writeheader()
                metadata_file.flush()

                while self.running:
                    now = time.perf_counter()
                    elapsed = now - start_time
                    if self.duration is not None and elapsed >= self.duration:
                        break
                    if self.target_fps is not None and now < next_frame_time:
                        time.sleep(next_frame_time - now)
                        elapsed = time.perf_counter() - start_time

                    frame = self.read_frame()
                    timestamp = datetime.now()
                    filename = f"frame_{frame_id:06d}.jpg"
                    filepath = self.frame_folder / filename
                    saved = cv2.imwrite(
                        str(filepath),
                        frame,
                        [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
                    )
                    if not saved:
                        raise RuntimeError(f"Could not save frame {frame_id} to {filepath}.")

                    s3_uri = ""
                    if self.s3_uploader is not None:
                        object_name = (
                            f"{self.output_folder.name}/frames/{filename}"
                        )
                        s3_uri = self.s3_uploader.upload_frame(filepath, object_name)

                    height, width = frame.shape[:2]
                    record = {
                        "frame_id": frame_id,
                        "timestamp": timestamp.isoformat(timespec="milliseconds"),
                        "elapsed_seconds": round(elapsed, 6),
                        "camera_index": self.camera_index,
                        "width": width,
                        "height": height,
                        "filename": filename,
                        "filepath": str(filepath),
                        "s3_uri": s3_uri,
                    }
                    writer.writerow(record)
                    metadata_file.flush()
                    self.records.append(record)
                    self.latest_frame = frame
                    self.latest_record = record.copy()

                    if frame_id % 30 == 0:
                        print(
                            f"Frame {frame_id:06d} | {record['timestamp']} | "
                            f"{width} x {height}"
                        )
                    if on_frame is not None:
                        on_frame(frame, record.copy())
                    if self.show_preview:
                        cv2.imshow("SMART-HEAT camera", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                    frame_id += 1
                    if self.target_fps is not None:
                        next_frame_time += 1.0 / self.target_fps
        except KeyboardInterrupt:
            print("\nCapture stopped by operator.")
        finally:
            self.disconnect()

        dataframe = pd.DataFrame(self.records, columns=self.METADATA_FIELDS)
        print(f"Capture finished. {len(dataframe)} frames saved to {self.frame_folder}.")
        if len(dataframe) > 1:
            acquisition_time = (
                pd.to_datetime(dataframe["timestamp"].iloc[-1])
                - pd.to_datetime(dataframe["timestamp"].iloc[0])
            ).total_seconds()
            if acquisition_time > 0:
                print(f"Actual stored FPS: {(len(dataframe) - 1) / acquisition_time:.2f}")
        return dataframe

    def __enter__(self) -> "CameraFrameCapture":
        return self.connect()

    def __exit__(self, exception_type, exception, traceback) -> None:
        self.disconnect()


if __name__ == "__main__":
    camera = CameraFrameCapture(
        camera_index=0,
        duration=20.0,
        output_folder="real_camera_capture",
        show_preview=True,
    )
    frame_metadata = camera.run()
    print(frame_metadata.head())
