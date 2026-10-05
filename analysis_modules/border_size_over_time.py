from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def frame_number(path: Path) -> int:
    """Use the final number (the frame), not the exponent in names such as 1e-4."""
    numbers = re.findall(r"\d+", path.stem)
    return int(numbers[-1]) if numbers else -1


def sorted_image_files(image_dir: Path) -> list[Path]:
    files = [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files, key=lambda p: (frame_number(p), p.name.lower()))


def short_time_label(path: Path | str) -> str:
    path = Path(path)
    number = frame_number(path)
    return f"{number:04d}" if number >= 0 else path.stem[:12]


def detect_specimen(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Segment the bright centre-crossing specimen and return its mask and box."""
    if image is None or image.size == 0:
        raise ValueError("Cannot analyse an empty image")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    height, width = gray.shape
    centre_labels = labels[:, max(0, width // 2 - 2):min(width, width // 2 + 3)]
    candidates = [int(label) for label in np.unique(centre_labels)
                  if label and stats[label, cv2.CC_STAT_AREA] >= 0.01 * height * width]
    if not candidates:
        candidates = list(range(1, count))
    if not candidates:
        return np.zeros_like(gray), (0, 0, width, height)
    label = max(candidates, key=lambda item: int(stats[item, cv2.CC_STAT_AREA]))
    mask = np.where(labels == label, 255, 0).astype(np.uint8)
    x, y, box_width, box_height, _ = stats[label]
    return mask, (int(x), int(y), int(box_width), int(box_height))


def measure_image(path: Path) -> dict:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    mask, (x, y, width, height) = detect_specimen(image)
    row_widths = np.count_nonzero(mask, axis=1)
    occupied_widths = row_widths[row_widths > 0]
    gauge_width = float(np.median(occupied_widths)) if occupied_widths.size else 0.0
    return {"path": path, "frame_label": short_time_label(path),
            "frame_number": frame_number(path), "x_px": x, "y_px": y,
            "width_px": width, "gauge_width_px": gauge_width,
            "height_px": height, "area_px": int(np.count_nonzero(mask)), "mask": mask}


def save_annotated_frame(item: dict, output_path: Path) -> None:
    image = cv2.imread(str(item["path"]), cv2.IMREAD_COLOR)
    contours, _ = cv2.findContours(item["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, (0, 255, 255), 3, cv2.LINE_AA)
    text = (f"frame {item['frame_label']} | W {item['width_px']} px | "
            f"gauge W {item['gauge_width_px']:.1f} px | H {item['height_px']} px")
    cv2.putText(image, text, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, .65,
                (0, 255, 255), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Could not write annotated image: {output_path}")


def select_subset(items: list, maximum: int) -> list:
    if maximum <= 0 or len(items) <= maximum:
        return items
    return [items[i] for i in np.linspace(0, len(items) - 1, maximum, dtype=int)]


def build_montage(paths: list[Path], output_path: Path, max_images: int, scale: float) -> None:
    images = []
    for path in select_subset(paths, max_images):
        with Image.open(path) as source:
            image = source.convert("RGB")
            size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
            images.append(image.resize(size, Image.Resampling.LANCZOS))
    gap, columns = 10, min(6, len(images))
    rows = int(np.ceil(len(images) / columns))
    cell_width, cell_height = max(i.width for i in images), max(i.height for i in images)
    canvas = Image.new("RGB", (columns * cell_width + (columns + 1) * gap,
                               rows * cell_height + (rows + 1) * gap), (20, 20, 20))
    for index, image in enumerate(images):
        canvas.paste(image, (gap + index % columns * (cell_width + gap),
                             gap + index // columns * (cell_height + gap)))
    canvas.save(output_path)


def add_changes(items: list[dict], seconds_per_frame: float) -> None:
    first, previous = items[0], items[0]
    for index, item in enumerate(items):
        item["sequence_index"], item["time_s"] = index, index * seconds_per_frame
        for field in ("width_px", "gauge_width_px", "height_px"):
            item[f"delta_{field}"] = float(item[field] - previous[field])
            item[f"change_from_start_{field}"] = float(item[field] - first[field])
            item[f"change_from_start_{field}_pct"] = (100.0 * (item[field] - first[field]) /
                                                       first[field] if first[field] else 0.0)
        previous = item


def export_measurements(items: list[dict], csv_path: Path) -> None:
    fields = ["file_name", "frame_label", "frame_number", "sequence_index", "time_s",
              "x_px", "y_px", "width_px", "gauge_width_px", "height_px", "area_px",
              "delta_width_px", "delta_gauge_width_px", "delta_height_px",
              "change_from_start_width_px", "change_from_start_width_px_pct",
              "change_from_start_gauge_width_px", "change_from_start_gauge_width_px_pct",
              "change_from_start_height_px", "change_from_start_height_px_pct"]
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for item in items:
            row = {field: item.get(field) for field in fields}
            row["file_name"] = item["path"].name
            writer.writerow(row)


def plot_size_change(items: list[dict], output_path: Path) -> None:
    x = np.array([item["time_s"] for item in items])
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    axes[0].plot(x, [i["width_px"] for i in items], label="Bounding width", lw=1.4)
    axes[0].plot(x, [i["gauge_width_px"] for i in items], label="Median gauge width", lw=1.4)
    axes[0].set_ylabel("Width (pixels)")
    axes[0].legend()
    axes[1].plot(x, [i["height_px"] for i in items], color="tab:orange", lw=1.4)
    axes[1].set_ylabel("Height (pixels)")
    axes[1].set_xlabel("Elapsed time (s)")
    for axis in axes:
        axis.grid(True, alpha=.3)
    fig.suptitle("Specimen dimensions over the sorted image sequence")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def running_in_streamlit() -> bool:
    """Return True only when this file is being executed by Streamlit."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx(suppress_warning=True) is not None
    except ImportError:
        return False


def streamlit_app() -> None:
    """Interactive player: highlighted frame and dimensions advance together."""
    import pandas as pd
    import streamlit as st

    default_input = Path(r"C:\Users\nguye\Desktop\Brunel University\SMART-HEAT\Src\data\1e-4mac02\1e-4mac02")
    default_results = Path(__file__).resolve().parent / "border_analysis_1e-4mac02"
    st.set_page_config(page_title="Specimen border and size", layout="wide")
    st.title("Specimen border, width and height over time")
    st.caption("Play the sequence or pause it and drag the frame slider.")

    with st.sidebar:
        results_dir = Path(st.text_input("Results folder", str(default_results))).expanduser()
        input_dir = Path(st.text_input("Original image folder", str(default_input))).expanduser()
        fps = st.slider("Playback speed (frames/second)", 1, 20, 8)
        frame_step = st.slider("Frames advanced per update", 1, 20, 4)

    csv_path = results_dir / "size_measurements.csv"
    highlighted_dir = results_dir / "highlighted_borders"
    if not csv_path.is_file():
        st.error(f"Measurements were not found: {csv_path}\n\nRun the batch analysis first.")
        st.code(f'python "{Path(__file__).resolve()}" --input-dir "{input_dir}" --output-dir "{results_dir}"')
        st.stop()
    data = pd.read_csv(csv_path)
    if data.empty:
        st.error("The measurements CSV is empty.")
        st.stop()

    if "frame_index" not in st.session_state:
        st.session_state.frame_index = 0
    if "playing" not in st.session_state:
        st.session_state.playing = False

    control_left, control_middle, control_right = st.columns([1, 1, 5])
    if control_left.button("Pause" if st.session_state.playing else "Play", use_container_width=True):
        st.session_state.playing = not st.session_state.playing
    if control_middle.button("Restart", use_container_width=True):
        st.session_state.frame_index = 0
        st.session_state.playing = False
    selected = control_right.slider("Frame", 0, len(data) - 1,
                                    int(st.session_state.frame_index), key="frame_scrubber")
    if not st.session_state.playing:
        st.session_state.frame_index = selected

    refresh_seconds = max(0.05, frame_step / fps)

    @st.fragment(run_every=refresh_seconds)
    def player() -> None:
        if st.session_state.playing:
            next_index = st.session_state.frame_index + frame_step
            if next_index >= len(data):
                st.session_state.frame_index = len(data) - 1
                st.session_state.playing = False
            else:
                st.session_state.frame_index = next_index
        index = int(st.session_state.frame_index)
        row = data.iloc[index]

        image_column, graph_column = st.columns([1, 1.65])
        image_path = highlighted_dir / str(row["file_name"])
        with image_column:
            st.subheader(f"Highlighted border — frame {int(row['frame_number']):04d}")
            if image_path.is_file():
                st.image(str(image_path), use_container_width=True)
            else:
                st.warning(f"Highlighted image is missing: {image_path.name}")
        with graph_column:
            history = data.iloc[:index + 1].set_index("time_s")
            st.subheader("Width history")
            width_chart = history[["gauge_width_px", "width_px"]].rename(
                columns={"gauge_width_px": "Gauge width (px)",
                         "width_px": "Bounding width (px)"}
            )
            st.line_chart(width_chart, height=245,
                          x_label="Elapsed time (s)", y_label="Width (pixels)")

            st.subheader("Height history")
            height_chart = history[["height_px"]].rename(
                columns={"height_px": "Visible height (px)"}
            )
            st.line_chart(height_chart, height=245,
                          x_label="Elapsed time (s)", y_label="Height (pixels)")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Frame", f"{index + 1} / {len(data)}")
        m2.metric("Gauge width", f"{row['gauge_width_px']:.1f} px",
                  f"{row['change_from_start_gauge_width_px']:+.1f} px from start")
        m3.metric("Bounding width", f"{row['width_px']:.0f} px",
                  f"{row['change_from_start_width_px']:+.0f} px from start")
        m4.metric("Visible height", f"{row['height_px']:.0f} px",
                  f"{row['change_from_start_height_px']:+.0f} px from start")
        st.progress((index + 1) / len(data), text=f"Time: {row['time_s']:.1f} s")

    player()


def main() -> None:
    parser = argparse.ArgumentParser(description="Highlight specimen borders and measure size changes over time.")
    parser.add_argument("--input-dir", default=r"C:\Users\nguye\Desktop\Brunel University\SMART-HEAT\Src\data\1e-4mac02\1e-4mac02")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seconds-per-frame", type=float, default=1.0)
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument("--scale", type=float, default=.25)
    args = parser.parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = (Path(args.output_dir).expanduser().resolve() if args.output_dir else
                  Path(__file__).resolve().parent / "border_analysis_1e-4mac02")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if args.seconds_per_frame <= 0:
        raise ValueError("--seconds-per-frame must be greater than zero")
    image_files = sorted_image_files(input_dir)
    if not image_files:
        raise FileNotFoundError(f"No supported images found in: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "highlighted_borders"
    frames_dir.mkdir(exist_ok=True)
    measurements, annotated_paths = [], []
    for index, path in enumerate(image_files):
        item = measure_image(path)
        measurements.append(item)
        annotated_path = frames_dir / path.name
        save_annotated_frame(item, annotated_path)
        annotated_paths.append(annotated_path)
        if (index + 1) % 100 == 0 or index + 1 == len(image_files):
            print(f"Processed {index + 1}/{len(image_files)} images", flush=True)
    add_changes(measurements, args.seconds_per_frame)
    export_measurements(measurements, output_dir / "size_measurements.csv")
    plot_size_change(measurements, output_dir / "width_height_change_over_time.png")
    build_montage(annotated_paths, output_dir / "image_border_sequence.png", args.max_images, args.scale)
    first, last = measurements[0], measurements[-1]
    print(f"Completed {len(measurements)} sorted images. Results: {output_dir}")
    print(f"First -> last width: {first['width_px']} -> {last['width_px']} px")
    print(f"First -> last gauge width: {first['gauge_width_px']:.1f} -> {last['gauge_width_px']:.1f} px")
    print(f"First -> last height: {first['height_px']} -> {last['height_px']} px")


if __name__ == "__main__":
    if running_in_streamlit():
        streamlit_app()
    else:
        main()
