from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "rfs_props.pkl"


def load_reference_dataframe():
    candidates = [
        ROOT / "Al_features_top5_img (2).csv",
        ROOT / "Al_features_top5_img.csv",
        ROOT / "Al_features_engineered.csv",
        ROOT / "Al_SH.csv",
    ]

    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            return df

    # Fallback: build a lightweight synthetic frame with the expected columns.
    df = pd.DataFrame(
        {
            "Si_pct": [7.0],
            "Mg_pct": [0.3],
            "Cu_pct": [0.0],
            "Fe_pct": [0.2],
            "Mn_pct": [0.0],
            "Ti_pct": [0.0],
            "Mass_g": [1000.0],
            "L_cm": [5.0],
            "B_cm": [5.0],
            "H_cm": [5.0],
            "Furnace_Temp_C": [300.0],
            "Sample_Temp_C": [280.0],
            "Stage_Label": [2],
            "Elapsed_min": [30.0],
            "phase_AL15SI2M4_sample": [0.0],
            "phase_AL15SI2M4_sample_2": [0.0],
            "phase_AL3TI_LT_sample": [0.0],
            "phase_AL9FE2SI2_sample": [0.0],
            "phase_ALSI3TI2_sample": [1.0],
        }
    )
    return df


def build_base_row(df: pd.DataFrame):
    composition_cols = ["Si_pct", "Mg_pct", "Cu_pct", "Fe_pct", "Mn_pct", "Ti_pct"]
    phase_cols = [c for c in df.columns if c.startswith("phase_")]

    def safe_numeric(series_name: str, default=0.0):
        if series_name not in df.columns:
            df[series_name] = default
        else:
            df[series_name] = pd.to_numeric(df[series_name], errors="coerce").fillna(default)
        return float(df[series_name].median())

    base = {}
    for c in composition_cols:
        base[c] = safe_numeric(c)
    for c in phase_cols:
        base[c] = safe_numeric(c)

    base["Furnace_Temp_C"] = safe_numeric("Furnace_Temp_C")
    base["Sample_Temp_C"] = safe_numeric("Sample_Temp_C")
    base["Stage_Label"] = int(safe_numeric("Stage_Label", 2))
    base["Elapsed_min"] = safe_numeric("Elapsed_min")
    base["Mass_g"] = safe_numeric("Mass_g")
    return base, composition_cols, phase_cols


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    models = joblib.load(MODEL_PATH)
    df = load_reference_dataframe()
    base_row, composition_cols, phase_cols = build_base_row(df)

    feature_cols = composition_cols + phase_cols + ["Furnace_Temp_C", "Sample_Temp_C", "Stage_Label", "Elapsed_min", "Mass_g"]
    feature_cols = [c for c in feature_cols if c in df.columns or c in base_row]

    if isinstance(models, dict):
        model_dict = models
    else:
        model_dict = {name: models[name] for name in getattr(models, "keys", lambda: [])()}

    furnace_temps = np.linspace(25, 550, 200)

    fig, axes = plt.subplots(len(model_dict), 1, figsize=(10, 3 * max(1, len(model_dict))), squeeze=False)
    axes = axes.flatten()

    for ax, (target_name, model) in zip(axes, model_dict.items()):
        preds = []
        for temp in furnace_temps:
            row = dict(base_row)
            row["Furnace_Temp_C"] = float(temp)
            row["Sample_Temp_C"] = float(temp * 0.9)
            row_df = pd.DataFrame([row], columns=feature_cols)
            pred = model.predict(row_df)[0]
            preds.append(float(pred))

        ax.plot(furnace_temps, preds, color="#007acc", linewidth=2)
        ax.set_title(f"{target_name} vs Furnace_Temp_C")
        ax.set_xlabel("Furnace_Temp_C")
        ax.set_ylabel(target_name)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = ROOT / "furnace_temp_relation.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved plot to: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
