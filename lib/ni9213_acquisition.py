"""Real-time thermocouple acquisition from NI-9213 modules.

The class discovers NI-9213 channels configured in NI MAX, prints each sample,
and appends every sample to CSV immediately so an interrupted run still keeps
the data collected up to that point.
"""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import pandas as pd


class NI9213Acquisition:
    """Acquire temperature data from all detected NI-9213 channels.

    Parameters
    ----------
    sample_interval:
        Time in seconds between samples.
    duration:
        Total acquisition time in seconds. Use ``None`` to run until Ctrl+C.
    csv_path:
        Destination CSV file. If omitted, a timestamped file is created under
        ``data/ni9213_acquisitions``.
    min_temperature, max_temperature:
        Expected thermocouple measurement range in degrees Celsius.
    device_names:
        Optional NI MAX device-name allowlist, for example ``["cDAQ1Mod1"]``.
    """

    def __init__(
        self,
        sample_interval: float = 1.0,
        duration: Optional[float] = None,
        csv_path: Optional[str | Path] = None,
        min_temperature: float = -100.0,
        max_temperature: float = 1000.0,
        device_names: Optional[list[str]] = None,
    ) -> None:
        if sample_interval <= 0:
            raise ValueError("sample_interval must be greater than zero.")
        if duration is not None and duration <= 0:
            raise ValueError("duration must be greater than zero or None.")
        if min_temperature >= max_temperature:
            raise ValueError("min_temperature must be lower than max_temperature.")

        self.sample_interval = float(sample_interval)
        self.duration = float(duration) if duration is not None else None
        self.min_temperature = float(min_temperature)
        self.max_temperature = float(max_temperature)
        self.device_names = set(device_names) if device_names else None
        self.csv_path = Path(csv_path) if csv_path else self._default_csv_path()

        self.channels: list[str] = []
        self.channel_names: dict[str, str] = {}
        self.records: list[dict] = []
        self.latest_record: Optional[dict] = None
        self.running = False

    def stop(self) -> None:
        """Request the active acquisition loop to stop after its current sample."""
        self.running = False

    @staticmethod
    def _default_csv_path() -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return Path("data") / "ni9213_acquisitions" / f"temperatures_{timestamp}.csv"

    @staticmethod
    def _nidaqmx_components():
        """Import NI-DAQmx lazily so other project modules remain importable."""
        try:
            import nidaqmx
            from nidaqmx.constants import CJCSource, TemperatureUnits, ThermocoupleType
            from nidaqmx.system import System
        except ImportError as error:
            raise RuntimeError(
                "nidaqmx is not installed. Install NI-DAQmx and run "
                "'pip install nidaqmx' in this project's environment."
            ) from error
        return nidaqmx, System, CJCSource, TemperatureUnits, ThermocoupleType

    def discover_channels(self) -> list[str]:
        """Find all physical AI channels belonging to NI-9213 modules in NI MAX."""
        _, System, _, _, _ = self._nidaqmx_components()
        channels = []
        for device in System.local().devices:
            if self.device_names and device.name not in self.device_names:
                continue
            if str(device.product_type).strip().upper() != "NI 9213":
                continue
            channels.extend(channel.name for channel in device.ai_physical_chans)

        if not channels:
            device_hint = f" for devices {sorted(self.device_names)}" if self.device_names else ""
            raise RuntimeError(f"No NI-9213 channels were found in NI MAX{device_hint}.")

        self.channels = channels
        self.channel_names = {
            physical_channel: f"TC{index:02d}"
            for index, physical_channel in enumerate(channels, start=1)
        }
        return self.channels.copy()

    def _print_configuration(self) -> None:
        print("\nNI-9213 channel mapping")
        print("-" * 60)
        for physical_channel, friendly_name in self.channel_names.items():
            print(f"{physical_channel:30s} -> {friendly_name}")
        print(f"\nCSV output: {self.csv_path.resolve()}")
        print(f"Sample interval: {self.sample_interval:g} seconds")
        duration_text = f"{self.duration:g} seconds" if self.duration is not None else "until Ctrl+C"
        print(f"Duration: {duration_text}")
        print("-" * 60)

    def _create_row(self, sample_id: int, temperatures) -> dict:
        if not isinstance(temperatures, (list, tuple)):
            temperatures = [temperatures]
        if len(temperatures) != len(self.channels):
            raise RuntimeError(
                f"DAQ returned {len(temperatures)} values for {len(self.channels)} channels."
            )

        timestamp = datetime.now()
        row = {
            "sample_id": sample_id,
            "timestamp": timestamp.isoformat(timespec="milliseconds"),
        }
        for physical_channel, temperature in zip(self.channels, temperatures):
            row[self.channel_names[physical_channel]] = float(temperature)
        return row

    def _print_row(self, row: dict) -> None:
        print(f"{row['sample_id']:04d} | {row['timestamp']}")
        for friendly_name in self.channel_names.values():
            print(f"    {friendly_name}: {row[friendly_name]:.3f} °C")

    def run(
        self,
        on_sample: Optional[Callable[[dict], None]] = None,
    ) -> pd.DataFrame:
        """Start blocking acquisition and return all collected rows.

        ``on_sample`` is called after each CSV write and can be used to update a
        UI or forward the latest reading elsewhere. Press Ctrl+C to stop a
        continuous run cleanly.
        """
        nidaqmx, _, CJCSource, TemperatureUnits, ThermocoupleType = self._nidaqmx_components()
        if not self.channels:
            self.discover_channels()

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["sample_id", "timestamp", *self.channel_names.values()]
        max_samples = (
            max(1, int(self.duration / self.sample_interval))
            if self.duration is not None
            else None
        )
        self.records = []
        self.latest_record = None
        self.running = True
        self._print_configuration()
        print("\nStarting acquisition. Press Ctrl+C to stop.\n")

        try:
            with nidaqmx.Task() as task, self.csv_path.open(
                "w", newline="", encoding="utf-8"
            ) as csv_file:
                for physical_channel in self.channels:
                    task.ai_channels.add_ai_thrmcpl_chan(
                        physical_channel=physical_channel,
                        min_val=self.min_temperature,
                        max_val=self.max_temperature,
                        units=TemperatureUnits.DEG_C,
                        thermocouple_type=ThermocoupleType.K,
                        cjc_source=CJCSource.BUILT_IN,
                    )

                writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                writer.writeheader()
                csv_file.flush()
                sample_id = 0
                next_read_time = time.perf_counter()

                while self.running and (max_samples is None or sample_id < max_samples):
                    remaining = next_read_time - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)

                    row = self._create_row(sample_id, task.read())
                    writer.writerow(row)
                    csv_file.flush()
                    self.records.append(row)
                    self.latest_record = row.copy()
                    self._print_row(row)
                    if on_sample is not None:
                        on_sample(row.copy())

                    sample_id += 1
                    next_read_time += self.sample_interval
        except KeyboardInterrupt:
            print("\nAcquisition stopped by operator.")
        finally:
            self.running = False

        print(f"Acquisition finished. {len(self.records)} samples saved to {self.csv_path}.")
        return pd.DataFrame(self.records, columns=fieldnames)


if __name__ == "__main__":
    acquisition = NI9213Acquisition(
        sample_interval=1.0,
        duration=5.0,
        csv_path="data/ni9213_acquisitions/latest_run.csv",
    )
    dataframe = acquisition.run()
    print(dataframe)
