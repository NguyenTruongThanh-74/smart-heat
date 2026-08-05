"""Application-wide constants and reproducibility settings."""

import random

import numpy as np
import torch

LOCAL_FILENAME = "Al_features_top5_img.csv"
LSTM_EPOCHS = 6
LSTM_BATCH = 64
N_CALLS_BO = 30
MAX_RAMP_C_PER_MIN = 3.0
SPECIFIC_HEAT = 0.9  # kJ/(kg degrees C)
SEED = 42
SEQ_LEN = 12

COMPOSITION_COLS = ["Si_pct", "Mg_pct", "Cu_pct", "Fe_pct", "Mn_pct", "Ti_pct"]
PROPERTY_TARGETS = ["YS_MPa", "Hardness_HV", "Modulus_of_Toughness"]
STAGE_NAME_TO_IDX = {
    "ramp_to_solution": 1,
    "solutionize_hold": 2,
    "quench": 3,
    "ramp_to_age": 4,
    "age_hold": 5,
    "air_cool": 6,
}
IDX_TO_STAGE_NAME = {value: key for key, value in STAGE_NAME_TO_IDX.items()}
LEGACY_STAGE_MAP = {
    "anneal": "ramp_to_solution",
    "homogenize": "solutionize_hold",
    "quench": "quench",
    "aging": "age_hold",
    "air_cool": "air_cool",
}


def set_random_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
