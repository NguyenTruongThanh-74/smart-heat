"""Dataset loading, fallback generation, and cleaning."""

import math
import os
from datetime import datetime
from typing import BinaryIO, Optional, Tuple

import numpy as np
import pandas as pd

from .config import COMPOSITION_COLS, LEGACY_STAGE_MAP, STAGE_NAME_TO_IDX


def safe_numeric(column: str, frame: pd.DataFrame, default: float = 0.0) -> None:
    if column not in frame.columns:
        frame[column] = default
    else:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(default)


def generate_synthetic_dataset(n_samples_per_stage: int = 60) -> pd.DataFrame:
    rows = []
    sample_ids = ["AlSi7Mg_10g_B001", "AlSi7Mg_50g_B001", "AlSi7Mg_200g_B001", "AlSi7Mg_1000g_B001"]
    start = datetime(2025, 1, 1, 8)
    for sample_id in sample_ids:
        mass = float(sample_id.split("_")[1].replace("g", ""))
        size_cm = max(1.0, (mass / 1000.0) ** (1 / 3) * 10.0)
        schedule = [
            ("ramp_to_solution", np.linspace(25, 380, n_samples_per_stage)),
            ("solutionize_hold", np.linspace(380, 520, int(n_samples_per_stage * 0.8))),
            ("solutionize_hold", np.full(int(n_samples_per_stage * 1.5), 520.0)),
            ("quench", np.linspace(520, 25, int(n_samples_per_stage * 0.2))),
            ("age_hold", np.linspace(60, 170, int(n_samples_per_stage * 0.8))),
        ]
        minute = 0
        for stage_name, temperatures in schedule:
            for furnace_temp in temperatures:
                lag = 0.6 + (mass / 1000.0) ** 0.3
                sample_temp = 25.0 + (furnace_temp - 25.0) * (1 - math.exp(-(minute + 1) / (5.0 * lag)))
                phases = [max(0.0, factor * sample_temp / 520.0) for factor in (0.2, 0.1, 0.05, 0.01)]
                rows.append({
                    "Timestamp": (start + pd.Timedelta(minutes=minute)).strftime("%Y-%m-%d %H:%M:%S"),
                    "Sample_ID": sample_id, "Mass_g": mass,
                    "L_cm": size_cm, "B_cm": size_cm, "H_cm": size_cm,
                    "Stage": stage_name, "Furnace_Temp_C": float(furnace_temp),
                    "Sample_Temp_C": float(sample_temp),
                    "YS_MPa": 150 + 0.5 * sample_temp + np.random.normal(0, 1),
                    "Hardness_HV": 50 + 0.2 * sample_temp + np.random.normal(0, 0.8),
                    "Modulus_of_Toughness": 10 + 0.05 * sample_temp + np.random.normal(0, 0.3),
                    "phase_AL15SI2M4_sample": phases[0], "phase_AL15SI2M4_sample_2": phases[1],
                    "phase_AL3TI_LT_sample": phases[2], "phase_AL9FE2SI2_sample": phases[3],
                    "phase_ALSI3TI2_sample": max(0.0, 1.0 - sum(phases)),
                    "Stage_Label": STAGE_NAME_TO_IDX[stage_name], "Elapsed_min": float(minute),
                })
                minute += 1
    return pd.DataFrame(rows)


def load_dataset(uploaded_file: Optional[BinaryIO], local_filename: Optional[str]) -> Tuple[pd.DataFrame, str]:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file), "uploaded"
    if local_filename and os.path.exists(local_filename):
        return pd.read_csv(local_filename), f"local dataset {local_filename}"
    return generate_synthetic_dataset(), "synthetic fallback dataset"


def prepare_dataset(frame: pd.DataFrame) -> Tuple[pd.DataFrame, list[str]]:
    df = frame.copy()
    required_numeric = COMPOSITION_COLS + [
        "Mass_g", "L_cm", "B_cm", "H_cm", "Furnace_Temp_C", "Sample_Temp_C",
        "YS_MPa", "Hardness_HV", "Modulus_of_Toughness",
    ]
    for column in required_numeric:
        safe_numeric(column, df)
    phase_cols = [column for column in df.columns if column.startswith("phase_")]
    for column in phase_cols:
        safe_numeric(column, df)
    if "Sample_ID" not in df:
        df["Sample_ID"] = "sample_1"
    if "Timestamp" in df:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    else:
        df["Timestamp"] = pd.NaT
    if not df["Timestamp"].isna().all():
        df["Elapsed_min"] = df.groupby("Sample_ID")["Timestamp"].transform(
            lambda values: (values - values.min()).dt.total_seconds() / 60.0
        )
    else:
        df["Elapsed_min"] = df.groupby("Sample_ID").cumcount().astype(float)
    if "Stage" in df:
        stages = df["Stage"].astype(str).str.strip().str.lower()
        df["Stage_Label"] = stages.map(
            lambda stage: STAGE_NAME_TO_IDX.get(stage, STAGE_NAME_TO_IDX.get(LEGACY_STAGE_MAP.get(stage, ""), 0))
        )
    else:
        safe_numeric("Stage_Label", df)
    return df.sort_values(["Sample_ID", "Elapsed_min"]).reset_index(drop=True), phase_cols
