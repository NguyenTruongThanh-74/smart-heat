"""Training and inference for temperature, property, and phase models."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import COMPOSITION_COLS, LSTM_BATCH, LSTM_EPOCHS, PROPERTY_TARGETS, SEED, SEQ_LEN


class SequenceDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, feature_cols: list[str], seq_len: int = SEQ_LEN):
        self.samples, self.targets = [], []
        for _, group in frame.groupby("Sample_ID"):
            features = group[feature_cols].values.astype(np.float32)
            targets = group["Sample_Temp_C"].values.astype(np.float32)
            for index in range(max(0, len(features) - seq_len)):
                self.samples.append(features[index:index + seq_len])
                self.targets.append(targets[index + seq_len])
        feature_count = len(feature_cols)
        self.samples = np.asarray(self.samples, dtype=np.float32).reshape(-1, seq_len, feature_count)
        self.targets = np.asarray(self.targets, dtype=np.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return torch.tensor(self.samples[index]), torch.tensor(self.targets[index])


class LSTMTemperaturePredictor(nn.Module):
    def __init__(self, input_size: int, hidden: int = 48, layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers, batch_first=True)
        self.output = nn.Linear(hidden, 1)

    def forward(self, values):
        sequence, _ = self.lstm(values)
        return self.output(sequence[:, -1, :])


@dataclass
class ModelBundle:
    lstm: LSTMTemperaturePredictor
    scaler_x: MinMaxScaler
    scaler_y: MinMaxScaler
    property_models: dict
    phase_models: dict
    lstm_features: list[str]
    rf_features: list[str]
    phase_cols: list[str]
    device: torch.device


ProgressCallback = Callable[[int, int, str], None]


def train_models(
    frame: pd.DataFrame,
    phase_cols: list[str],
    model_dir: str = "models",
    progress_callback: Optional[ProgressCallback] = None,
) -> ModelBundle:
    total_steps = LSTM_EPOCHS + len(PROPERTY_TARGETS) + len(phase_cols) + 2
    completed_steps = 0

    def report(message: str) -> None:
        if progress_callback is not None:
            progress_callback(completed_steps, total_steps, message)

    report("Preparing training data...")
    df = frame.copy()
    lstm_features = ["Furnace_Temp_C", "Stage_Label", "Elapsed_min", "Mass_g"] + COMPOSITION_COLS + phase_cols
    rf_features = COMPOSITION_COLS + phase_cols + [
        "Furnace_Temp_C", "Sample_Temp_C", "Stage_Label", "Elapsed_min", "Mass_g"
    ]
    for column in set(lstm_features + rf_features):
        if column not in df:
            df[column] = 0.0

    dataset = SequenceDataset(df, lstm_features)
    all_x = dataset.samples.reshape(-1, len(lstm_features)) if len(dataset) else np.zeros((2, len(lstm_features)))
    scaler_x = MinMaxScaler().fit(all_x)
    scaler_y = MinMaxScaler().fit(dataset.targets if len(dataset) else np.zeros((2, 1)))
    completed_steps += 1
    report("Training temperature model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lstm = LSTMTemperaturePredictor(len(lstm_features)).to(device)
    if len(dataset):
        loader = DataLoader(dataset, batch_size=LSTM_BATCH, shuffle=True)
        optimizer = torch.optim.Adam(lstm.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        for epoch in range(LSTM_EPOCHS):
            lstm.train()
            for batch_x, batch_y in loader:
                size = batch_x.shape[0]
                scaled_x = scaler_x.transform(batch_x.reshape(-1, batch_x.shape[-1]))
                tensor_x = torch.tensor(scaled_x.reshape(size, batch_x.shape[1], batch_x.shape[2]), dtype=torch.float32, device=device)
                tensor_y = torch.tensor(scaler_y.transform(batch_y.numpy()), dtype=torch.float32, device=device)
                optimizer.zero_grad()
                loss_fn(lstm(tensor_x), tensor_y).backward()
                optimizer.step()
            completed_steps += 1
            report(f"Training temperature model: epoch {epoch + 1}/{LSTM_EPOCHS}")
    else:
        completed_steps += LSTM_EPOCHS
        report("Temperature training skipped: no sequences available")

    property_models = {}
    for target in PROPERTY_TARGETS:
        training_rows = df[df[target].notna()]
        model = RandomForestRegressor(n_estimators=200, random_state=SEED)
        if training_rows.empty:
            raise ValueError(f"Dataset has no usable values for {target}.")
        model.fit(training_rows[rf_features], training_rows[target])
        property_models[target] = model
        completed_steps += 1
        report(f"Trained property model: {target}")

    phase_models = {}
    for phase in phase_cols:
        rows = df[df[phase].notna()]
        model = RandomForestRegressor(n_estimators=100, random_state=SEED) if len(rows) >= 10 else None
        if model is not None:
            model.fit(rows[["Sample_Temp_C"] + COMPOSITION_COLS], rows[phase])
        phase_models[phase] = model
        completed_steps += 1
        report(f"Prepared phase model: {phase}")

    output = Path(model_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(lstm.state_dict(), output / "lstm.pth")
    joblib.dump(scaler_x, output / "scaler_X_lstm.pkl")
    joblib.dump(scaler_y, output / "scaler_y_lstm.pkl")
    joblib.dump(property_models, output / "rfs_props.pkl")
    joblib.dump(phase_models, output / "phase_models.pkl")
    completed_steps += 1
    report("Prediction models are ready")
    return ModelBundle(lstm, scaler_x, scaler_y, property_models, phase_models, lstm_features, rf_features, phase_cols, device)


def predict_properties(bundle: ModelBundle, row: dict) -> dict[str, float]:
    inputs = pd.DataFrame([row], columns=bundle.rf_features).fillna(0.0)
    return {target: float(model.predict(inputs)[0]) for target, model in bundle.property_models.items()}


def predict_phases(bundle: ModelBundle, sample_temp: float, composition: list[float]) -> dict[str, float]:
    inputs = pd.DataFrame([[sample_temp] + composition], columns=["Sample_Temp_C"] + COMPOSITION_COLS)
    predictions = {}
    for phase, model in bundle.phase_models.items():
        predictions[phase] = float(model.predict(inputs)[0]) if model is not None else max(0.0, min(1.0, sample_temp / 600.0))
    return predictions
