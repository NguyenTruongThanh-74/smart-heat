"""Bayesian optimization of heat-treatment schedules."""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
from skopt import gp_minimize
from skopt.space import Real

from .config import (COMPOSITION_COLS, IDX_TO_STAGE_NAME, MAX_RAMP_C_PER_MIN,
                     N_CALLS_BO, SEED, SPECIFIC_HEAT)
from .modeling import ModelBundle
from .simulation import build_timeline, next_sample_temperature


@dataclass
class OptimizationInputs:
    mass_g: float
    composition: list[float]
    geometry: dict[str, float]
    thresholds: tuple[float, float, float]


def get_search_space(mass_g: float) -> list[Real]:
    epsilon = 0.01
    if mass_g <= 1000:
        ranges = [(500, 545, .25, 2.5), (540, 545, 5, 8), (25, 25 + epsilon, .02, .1),
                  (170, 175, .25, 1), (170, 175, 4, 5), (25, 60, .5, 1)]
    elif mass_g <= 5000:
        ranges = [(500, 545, .5, 4), (540, 545, 7, 8), (25, 25 + epsilon, .05, .15),
                  (170, 175, .5, 2), (170, 175, 4, 5), (25, 60, .5, 1)]
    else:
        ranges = [(500, 545, 1, 8), (540, 545, 8, 10), (25, 25 + epsilon, .1, .2),
                  (170, 175, 1, 3), (170, 175, 5, 6), (25, 60, .5, 1)]
    return [dimension for low_t, high_t, low_h, high_h in ranges
            for dimension in (Real(low_t, high_t), Real(low_h, high_h))]


def vector_to_schedule(values: list[float]) -> list[dict]:
    schedule = []
    stages = len(values) // 2
    for index in range(stages):
        temperature = float(values[index * 2])
        if index == 0 and stages > 1:
            temperature = float(values[2])
        if index == 3 and stages > 4:
            temperature = float(values[8])
        stage = index + 1
        schedule.append({"stage": stage, "name": IDX_TO_STAGE_NAME.get(stage, f"Stage{stage}"),
                         "temp": temperature, "hold_h": max(0.1, float(values[index * 2 + 1])),
                         "furnace": 1 if stage <= 3 else 2})
    return schedule


def optimize_schedule(
    bundle: ModelBundle,
    inputs: OptimizationInputs,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> list[dict]:
    completed_calls = 0

    def objective(values):
        nonlocal completed_calls
        schedule = vector_to_schedule(values)
        furnace, stages, _ = build_timeline(schedule, MAX_RAMP_C_PER_MIN)
        sample_temperatures, previous = [], 25.0
        for furnace_temp in furnace:
            previous = next_sample_temperature(previous, furnace_temp, inputs.mass_g)
            sample_temperatures.append(previous)
        rows = []
        for elapsed, (furnace_temp, sample_temp, stage) in enumerate(zip(furnace, sample_temperatures, stages)):
            row = {column: inputs.composition[i] for i, column in enumerate(COMPOSITION_COLS)}
            row.update({phase: 0.0 for phase in bundle.phase_cols})
            row.update({"Furnace_Temp_C": furnace_temp, "Sample_Temp_C": sample_temp,
                        "Stage_Label": stage, "Elapsed_min": float(elapsed), "Mass_g": inputs.mass_g})
            rows.append(row)
        model_inputs = pd.DataFrame(rows, columns=bundle.rf_features).fillna(0.0)
        failures = np.zeros(len(model_inputs))
        for target, threshold in zip(bundle.property_models, inputs.thresholds):
            failures += bundle.property_models[target].predict(model_inputs) < threshold
        scrap_probability = float(np.mean(failures > 0))
        volume = inputs.geometry["L_cm"] * inputs.geometry["B_cm"] * inputs.geometry["H_cm"]
        rises = np.maximum(np.diff([25.0] + sample_temperatures), 0.0)
        energy_kj = float(np.sum(rises) * SPECIFIC_HEAT * (inputs.mass_g / 1000.0) * volume / 1000.0)
        total_hold_hours = sum(item["hold_h"] for item in schedule)
        score = scrap_probability + 0.1 * energy_kj / 1000.0 + 0.05 * total_hold_hours / 12.0
        completed_calls += 1
        if progress_callback is not None:
            progress_callback(
                completed_calls,
                N_CALLS_BO,
                f"Testing schedule {completed_calls}/{N_CALLS_BO}",
            )
        return score

    result = gp_minimize(objective, get_search_space(inputs.mass_g), n_calls=N_CALLS_BO, random_state=SEED)
    return vector_to_schedule(result.x)
