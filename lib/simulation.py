"""Pure schedule and thermal-simulation helpers."""

import math

import numpy as np

from .config import IDX_TO_STAGE_NAME, MAX_RAMP_C_PER_MIN


def build_timeline(schedule: list[dict], max_ramp: float = MAX_RAMP_C_PER_MIN) -> tuple[list, list, list]:
    temperatures, stages, furnaces = [], [], []
    current_temp = 25.0
    for item in schedule:
        target = item["temp"]
        hold_minutes = max(1, int(round(item["hold_h"] * 60)))
        if item["stage"] == 3:
            ramp = [target]
        else:
            ramp_minutes = int(np.ceil(abs(target - current_temp) / max_ramp))
            ramp = np.linspace(current_temp, target, ramp_minutes + 1)[1:].tolist() if ramp_minutes else []
        segment = ramp + [target] * hold_minutes
        # print('GGGGGGGGGGGGGGGGG   ', segment)
        temperatures.extend(segment)
        stages.extend([item["stage"]] * len(segment))
        furnaces.extend([item.get("furnace", 1 if item["stage"] <= 3 else 2)] * len(segment))
        current_temp = target
    return temperatures, stages, furnaces


def compute_stage_times(schedule: list[dict], max_ramp: float = MAX_RAMP_C_PER_MIN) -> list[dict]:
    current_temp, elapsed = 25.0, 0
    result = []
    for item in schedule:
        ramp = 0 if item["stage"] == 3 else int(np.ceil(abs(item["temp"] - current_temp) / max_ramp))
        hold = max(1, int(round(item["hold_h"] * 60)))
        result.append({**item, "name": item.get("name", IDX_TO_STAGE_NAME.get(item["stage"], f"Stage{item['stage']}")),
                       "ramp_min": ramp, "hold_min": hold, "ramp_start_min": elapsed,
                       "ramp_end_min": elapsed + ramp, "hold_start_min": elapsed + ramp,
                       "hold_end_min": elapsed + ramp + hold,
                       "furnace": item.get("furnace", 1 if item["stage"] <= 3 else 2)})
        elapsed += ramp + hold
        current_temp = item["temp"]
    return result


def next_sample_temperature(previous: float, furnace: float, mass_g: float) -> float:
    lag = 0.6 + (mass_g / 1000.0) ** 0.3
    return previous + (furnace - previous) * (1 - math.exp(-1 / (5.0 * lag)))
