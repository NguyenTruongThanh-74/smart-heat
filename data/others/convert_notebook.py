from pathlib import Path
import re

src_path = Path(r"c:\Users\nguye\Desktop\Brunel University\SMART-HEAT\Src\1. size_aware_complete_analysis_code (main file).py")
out_path = Path(r"c:\Users\nguye\Desktop\Brunel University\SMART-HEAT\Src\1. size_aware_complete_analysis_code (main file).ipynb")
text = src_path.read_text(encoding='utf-8')

# Keep the main workflow blocks and split them into readable notebook cells
segments = []

# Intro and setup
intro = """# Size-aware heat treatment analysis

This notebook mirrors the main Python workflow and keeps the code grouped into cells so the simulation, outputs, and plots are easier to inspect in Jupyter.
"""
segments.append(("markdown", intro))

setup_block = r'''import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from scipy.interpolate import interp1d
import os

np.random.seed(42)

# =====================================================
# 0) Global Settings
# =====================================================
interval_min = 1
dt_min_sec = interval_min * 60.0
DENSITY_AL = 2700.0  # kg/m³

# Physical parameter clipping
CP_MIN, CP_MAX = 500.0, 1200.0
K_MIN, K_MAX = 1e-3, 300.0
ALPHA_MIN, ALPHA_MAX = 1e-8, 1e-4
H_MIN, H_MAX = 5.0, 2000.0

# Numerical caps
MAX_SUBSTEPS = 1000

# =====================================================
# 1) Alloy Metadata
# =====================================================
alloy = {
    "Alloy_Code": "AlSi7Mg",
    "Si": 6.95,
    "Mg": 0.27,
    "Cu": 0.10,
    "Fe": 0.20,
    "Mn": 0.04,
    "Ti": 0.03,
    "L_um": 40,
    "Yield_target": (231, 280),
    "Hardness_target": (102, 114),
    "Aging_h": 4.0
}

# =====================================================
# 2) Thermodynamic Tables (CSV filenames)
# =====================================================
csv_map = {
    500: "data/500gm_mass.csv",
    800: "data/800gm_mass.csv",
    1000: "data/1000gm_mass.csv",
    1500: "data/1500gm_mass.csv",
    5000: "data/5000gm_mass.csv",
    7000: "data/7000gm_mass.csv",
    10000: "data/10000gm_mass.csv"
}

thermo_data_by_mass = {}
missing_files = []
for mass, fname in csv_map.items():
    if not os.path.exists(fname):
        missing_files.append((mass, fname))
        continue
    try:
        thermo_data_by_mass[mass] = pd.read_csv(fname)
    except UnicodeDecodeError:
        thermo_data_by_mass[mass] = pd.read_csv(fname, encoding="latin1")

if missing_files:
    msgs = [f"{m} g -> '{f}'" for m, f in missing_files]
    raise FileNotFoundError(
        "Missing thermo CSV files for the following masses. Place CSVs in the script directory or update csv_map accordingly:\n- "
        + "\n- ".join(msgs)
    )

required_cols = {
    "Temp_C", "k_W_mK", "Cp_J_kgK", "alpha_m2_s",
    "AL15SI2M4", "AL18FE2MG7SI10", "AL3TI_LT", "AL9FE2SI2",
    "ALSI3TI2", "DIAMOND_A4", "FCC_A1", "LIQUID"
}
for m, df in thermo_data_by_mass.items():
    missing = required_cols - set(df.columns)
    if missing:
        raise KeyError(f"Thermo CSV for {m} g missing required columns: {sorted(missing)}")
'''
segments.append(("code", setup_block))

functions_block = r'''# =====================================================
# 3) Industry T6 Process Parameters
# =====================================================
T_ROOM = 25.0
T_SOLUTION = 540.0
T_AGE = 175.0
T_QUENCH_TARGET = 60.0

RAMP_TO_SOLUTION_BASE_MIN = 60
RAMP_TO_AGE_MIN = 30
POST_AGE_AIR_COOL_MIN = 60

# =====================================================
# 3a) Solutionizing, aging, quench scaling functions
# =====================================================
def solution_hold_hours_from_thickness_mm(thickness_mm):
    """Solution hold scales with section thickness (industry practice)."""
    if thickness_mm <= 10:
        return 2.0
    if thickness_mm <= 20:
        return 4.0
    if thickness_mm <= 40:
        return 6.0
    if thickness_mm <= 80:
        return 8.0
    return 10.0

def aging_hold_hours_from_thickness_mm(thickness_mm):
    """Optional: slightly increase aging time for large parts."""
    base = alloy["Aging_h"]
    if thickness_mm <= 20:
        return base
    if thickness_mm <= 40:
        return base * 1.1
    if thickness_mm <= 80:
        return base * 1.2
    return base * 1.3

def quench_seconds_from_thickness_mm(thickness_mm):
    """Scale quench time with thickness (thin = fast, thick = longer)."""
    if thickness_mm <= 10:
        return 20
    if thickness_mm <= 20:
        return 30
    if thickness_mm <= 40:
        return 45
    if thickness_mm <= 80:
        return 60
    return 90

# =====================================================
# 4) Stage builder
# =====================================================
def build_industry_t6_stages(MASS_G, L_cm, B_cm, H_cm):
    thickness_cm = min(L_cm, B_cm, H_cm)
    thickness_mm = thickness_cm * 10.0
    sol_hold_min = int(round(solution_hold_hours_from_thickness_mm(thickness_mm) * 60.0))
    aging_hold_min = int(round(aging_hold_hours_from_thickness_mm(thickness_mm) * 60.0))
    quench_sec = quench_seconds_from_thickness_mm(thickness_mm)

    mass_factor = (MASS_G / 1000.0) ** (1.0/3.0)
    ramp_to_solution_min = max(30, int(round(RAMP_TO_SOLUTION_BASE_MIN * mass_factor)))
    ramp_to_age_min = max(15, int(round(RAMP_TO_AGE_MIN * mass_factor)))

    stages = [
        {"name": "ramp_to_solution", "target_T": T_SOLUTION, "duration_min": ramp_to_solution_min, "mode": "minutes"},
        {"name": "solutionize_hold", "target_T": T_SOLUTION, "duration_min": sol_hold_min, "mode": "minutes"},
        {"name": "quench", "target_T": T_QUENCH_TARGET, "duration_sec": quench_sec, "mode": "seconds"},
        {"name": "ramp_to_age", "target_T": T_AGE, "duration_min": ramp_to_age_min, "mode": "minutes"},
        {"name": "age_hold", "target_T": T_AGE, "duration_min": aging_hold_min, "mode": "minutes"},
        {"name": "air_cool", "target_T": T_ROOM, "duration_min": POST_AGE_AIR_COOL_MIN, "mode": "minutes"}
    ]
    return stages
'''
segments.append(("code", functions_block))

simulation_block = r'''# =====================================================
# 5) Simulation of one sample
# =====================================================
def simulate_sample_industry(MASS_G, thermo_df, current_time_start):
    MASS_KG = MASS_G / 1000.0
    volume_m3 = MASS_KG / DENSITY_AL

    # rectangular prism geometry
    aspect_L, aspect_B, aspect_H = 1.0, 0.6, 0.4
    base = (volume_m3 / (aspect_L * aspect_B * aspect_H)) ** (1.0 / 3.0)
    L_m, B_m, H_m = base * aspect_L, base * aspect_B, base * aspect_H

    # Convert to cm for reporting
    L_cm, B_cm, H_cm = round(L_m*100,2), round(B_m*100,2), round(H_m*100,2)
    size_edge_cm = round((volume_m3 ** (1/3.0))*100.0,2)
    area_m2 = 2*(L_m*B_m + L_m*H_m + B_m*H_m)

    # Interpolation
    T_list = thermo_df["Temp_C"].values
    Cp_interp = interp1d(T_list, thermo_df["Cp_J_kgK"].values, fill_value="extrapolate")
    k_interp = interp1d(T_list, thermo_df["k_W_mK"].values, fill_value="extrapolate")
    alpha_interp = interp1d(T_list, thermo_df["alpha_m2_s"].values, fill_value="extrapolate")

    phase_cols = ["AL15SI2M4","AL18FE2MG7SI10","AL3TI_LT","AL9FE2SI2","ALSI3TI2","DIAMOND_A4","FCC_A1","LIQUID"]
    phase_interps = {c: interp1d(T_list, thermo_df[c].values, fill_value="extrapolate") for c in phase_cols}
    phase_prev = {c: float(phase_interps[c](T_ROOM)) for c in phase_cols}

    stages = build_industry_t6_stages(MASS_G, L_cm, B_cm, H_cm)

    # dynamic h
    ref_vol = 1.0/DENSITY_AL
    base_ref = (ref_vol / (aspect_L*aspect_B*aspect_H)) ** (1/3.0)
    Lr, Br, Hr = base_ref*aspect_L, base_ref*aspect_B, base_ref*aspect_H
    Sref = 2*(Lr*Br + Lr*Hr + Br*Hr)
    Vref = ref_vol
    S_over_V_ref = Sref/Vref
    S_over_V = area_m2/volume_m3
    h0 = 50.0
    h_dynamic = float(np.clip(h0*(S_over_V/S_over_V_ref), H_MIN, H_MAX))

    rows=[]
    current_time = current_time_start
    T_sample = T_ROOM
    total_energy_kJ = 0.0

    for stage in stages:
        name, T_target, mode = stage["name"], stage["target_T"], stage["mode"]

        if mode=="minutes":
            duration_min=int(stage["duration_min"])
            for minute in range(duration_min):
                frac = (minute+1)/max(1,duration_min) if "ramp" in name else 1.0
                T_furnace = T_sample + (T_target - T_sample)*frac if "ramp" in name else T_target

                T_eval = np.clip(T_sample,T_list.min(),T_list.max())
                Cp_val = float(np.clip(Cp_interp(T_eval), CP_MIN, CP_MAX))
                k_val = float(np.clip(k_interp(T_eval), K_MIN, K_MAX))
                alpha_val = float(np.clip(alpha_interp(T_eval), ALPHA_MIN, ALPHA_MAX))
                h = float(np.clip(h_dynamic, H_MIN, H_MAX))
                tau = max(1.0, (MASS_KG*Cp_val)/(h*area_m2))
                n_substeps = min(MAX_SUBSTEPS, max(1,int(np.ceil(tau/dt_min_sec))))
                dt_eff = dt_min_sec / n_substeps

                D_phase = max(1e-6, 1.0*(1000/max(1.0,MASS_G))**(1/9.0))
                tau_p_sec = D_phase*10*60.0

                for _ in range(n_substeps):
                    T_sample = T_furnace + (T_sample - T_furnace)*np.exp(-dt_eff/tau)
                    for c in phase_cols:
                        target=float(phase_interps[c](T_sample))
                        relax_fac = 1-np.exp(-dt_eff/tau_p_sec)
                        phase_prev[c] += (target-phase_prev[c])*relax_fac
                        phase_prev[c] = float(np.clip(phase_prev[c],0,1))
                    ssum=sum(phase_prev.values())
                    if ssum>1 and ssum>0:
                        for c in phase_prev: phase_prev[c]/=ssum

                dT = T_sample - T_eval
                Q_dot = h*area_m2*abs(T_furnace-T_eval)
                Stage_Energy_kJ = Q_dot*dt_min_sec/1000.0
                total_energy_kJ += Stage_Energy_kJ
                Heat_rate = abs(max(dT,0.0))/interval_min
                Cool_rate = abs(max(-dT,0.0))/interval_min

                row = {
                    "Timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "Sample_ID": f"{alloy['Alloy_Code']}_{int(MASS_G)}g_B001",
                    "Mass_g": MASS_G,
                    "Volume_cm3": round(volume_m3*1e6,3),
                    "L_cm": L_cm,
                    "B_cm": B_cm,
                    "H_cm": H_cm,
                    "Size_edge_cm": size_edge_cm,
                    "Stage": name,
                    "Furnace_Temp_C": T_furnace,
                    "Sample_Temp_C": T_sample,
                    "Heating_Rate_C_per_min": Heat_rate,
                    "Cooling_Rate_C_per_min": Cool_rate,
                    "Stage_Energy_kJ": Stage_Energy_kJ,
                    "Total_Energy_kJ_input": total_energy_kJ,
                    "Cp_J_kgK": Cp_val,
                    "k_W_mK": k_val,
                    "alpha_m2_s": alpha_val,
                    "h_W_m2K": h,
                    "Liquid_frac_sample": phase_prev["LIQUID"],
                    "YS_MPa": 0.0,
                    "Hardness_HV": 0.0,
                    "UTS_MPa": 0.0,
                    "Elong_pct": 0.0,
                    "Scrap": 0.0
                }
                for c in phase_cols: row[f"phase_{c}_sample"]=phase_prev[c]
                rows.append(row)
                current_time+=timedelta(seconds=dt_min_sec)

        elif mode=="seconds":
            duration_sec=int(stage["duration_sec"])
            h_quench=float(np.clip(h_dynamic*100,H_MIN,H_MAX))
            for sec in range(duration_sec):
                T_furnace = T_target
                T_eval = np.clip(T_sample,T_list.min(),T_list.max())
                Cp_val = float(np.clip(Cp_interp(T_eval), CP_MIN, CP_MAX))
                k_val = float(np.clip(k_interp(T_eval), K_MIN, K_MAX))
                alpha_val = float(np.clip(alpha_interp(T_eval), ALPHA_MIN, ALPHA_MAX))
                tau = max(0.1,(MASS_KG*Cp_val)/(h_quench*area_m2))
                n_substeps = min(MAX_SUBSTEPS, max(1,int(np.ceil(tau/1.0))))
                dt_eff = 1.0/n_substeps

                D_phase = max(1e-6,1.0*(1000/max(1.0,MASS_G))**(1/9.0))
                tau_p_sec = D_phase*10*60.0

                for _ in range(n_substeps):
                    T_sample = T_furnace + (T_sample - T_furnace)*np.exp(-dt_eff/tau)
                    for c in phase_cols:
                        target=float(phase_interps[c](T_sample))
                        relax_fac = 1-np.exp(-dt_eff/tau_p_sec)
                        phase_prev[c]+=(target-phase_prev[c])*relax_fac
                        phase_prev[c]=float(np.clip(phase_prev[c],0,1))
                    ssum=sum(phase_prev.values())
                    if ssum>1 and ssum>0:
                        for c in phase_prev: phase_prev[c]/=ssum

                dT=T_sample-T_eval
                Q_dot=h_quench*area_m2*abs(T_furnace-T_eval)
                Stage_Energy_kJ = Q_dot*1.0/1000.0
                total_energy_kJ += Stage_Energy_kJ
                Heat_rate = abs(max(dT,0.0))*60.0
                Cool_rate = abs(max(-dT,0.0))*60.0

                row = {
                    "Timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "Sample_ID": f"{alloy['Alloy_Code']}_{int(MASS_G)}g_B001",
                    "Mass_g": MASS_G,
                    "Volume_cm3": round(volume_m3*1e6,3),
                    "L_cm": L_cm,
                    "B_cm": B_cm,
                    "H_cm": H_cm,
                    "Size_edge_cm": size_edge_cm,
                    "Stage": name,
                    "Furnace_Temp_C": T_furnace,
                    "Sample_Temp_C": T_sample,
                    "Heating_Rate_C_per_min": Heat_rate,
                    "Cooling_Rate_C_per_min": Cool_rate,
                    "Stage_Energy_kJ": Stage_Energy_kJ,
                    "Total_Energy_kJ_input": total_energy_kJ,
                    "Cp_J_kgK": Cp_val,
                    "k_W_mK": k_val,
                    "alpha_m2_s": alpha_val,
                    "h_W_m2K": h_quench,
                    "Liquid_frac_sample": phase_prev["LIQUID"],
                    "YS_MPa": 0.0,
                    "Hardness_HV": 0.0,
                    "UTS_MPa": 0.0,
                    "Elong_pct": 0.0,
                    "Scrap": 0.0
                }
                for c in phase_cols: row[f"phase_{c}_sample"]=phase_prev[c]
                rows.append(row)
                current_time+=timedelta(seconds=1)
        else:
            raise ValueError("Unknown stage mode")

    # finalize mechanical properties
    YS = np.random.uniform(*alloy["Yield_target"])
    Hard = np.random.uniform(*alloy["Hardness_target"])
    UTS = 1.2*YS
    Elong = np.random.uniform(10,15)
    Scrap = 0
    if rows:
        rows[-1]["YS_MPa"]=YS
        rows[-1]["Hardness_HV"]=Hard
        rows[-1]["UTS_MPa"]=UTS
        rows[-1]["Elong_pct"]=Elong
        rows[-1]["Scrap"]=Scrap

    return pd.DataFrame(rows), current_time
'''
segments.append(("code", simulation_block))

run_block = r'''# =====================================================
# 6) Run for all masses and save
# =====================================================
df_all = pd.DataFrame()
current_time_global = datetime(2025,1,1,8,0)

for mass in sorted(thermo_data_by_mass.keys()):
    df, current_time_global = simulate_sample_industry(mass, thermo_data_by_mass[mass], current_time_global)
    df_all = pd.concat([df_all, df], ignore_index=True)

out_fname = "Al_SH.csv"
df_all.to_csv(out_fname, index=False)
print(f"✅ Generated: {out_fname}")
print("Rows:", len(df_all))

# Load dataset
df = pd.read_csv("Al_SH.csv", parse_dates=["Timestamp"])
df = df.sort_values(["Sample_ID", "Timestamp"])

print("\\n📊 Stage durations per sample:\\n")
stage_durations = []

grouped = df.groupby(["Sample_ID", "Stage"])
for (sample_id, stage), g in grouped:
    start_time = g["Timestamp"].min()
    end_time = g["Timestamp"].max()
    duration = end_time - start_time
    stage_durations.append({
        "Sample_ID": sample_id,
        "Stage": stage,
        "Start": start_time,
        "End": end_time,
        "Duration": duration
    })
    print(f"{sample_id:25s} | Stage: {stage:15s} | Duration: {duration}")

pd.DataFrame(stage_durations).to_csv("Stage_Times_Summary.csv", index=False)
print("\\n✅ Saved summary as 'Stage_Times_Summary.csv'")
'''
segments.append(("code", run_block))

plot_block = r'''import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load data
df = pd.read_csv("Al_SH.csv")

if 'Elapsed_min' not in df.columns:
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df['Elapsed_min'] = (df['Timestamp'] - df['Timestamp'].min()).dt.total_seconds() / 60.0

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'figure.figsize': (16, 6),
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'lines.linewidth': 2.5,
    'legend.fontsize': 12
})

mass_unique = sorted(df['Mass_g'].unique())
stage_unique = df['Stage'].unique()
colors = sns.color_palette("tab10", n_colors=len(mass_unique))

plt.figure(figsize=(16, 6))
for i, mass in enumerate(mass_unique):
    df_mass = df[df['Mass_g'] == mass]
    for stage in stage_unique:
        df_stage = df_mass[df_mass['Stage'] == stage]
        if df_stage.empty:
            continue
        x_smooth = np.linspace(df_stage['Elapsed_min'].min(), df_stage['Elapsed_min'].max(), 200)
        y_smooth = np.interp(x_smooth, df_stage['Elapsed_min'], df_stage['Sample_Temp_C'])
        plt.plot(x_smooth, y_smooth,
                 label=f'{mass}g - {stage}',
                 color=colors[i],
                 linewidth=2.5,
                 alpha=0.85)

x_furn = np.linspace(df['Elapsed_min'].min(), df['Elapsed_min'].max(), 500)
y_furn = np.interp(x_furn, df['Elapsed_min'], df['Furnace_Temp_C'])
plt.plot(x_furn, y_furn, 'k--', label='Furnace Temp', linewidth=2.5)

plt.title("Sample Temperature vs Furnace Temperature by Mass & Stage", fontsize=18, fontweight='bold')
plt.xlabel("Elapsed Time (min)", fontsize=14)
plt.ylabel("Sample Temperature (°C)", fontsize=14)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)
plt.tight_layout()
plt.show()
'''
segments.append(("code", plot_block))

feature_block = r'''import pandas as pd
import numpy as np

# -------------------------------
# Feature engineering
# -------------------------------
df = pd.read_csv("Al_SH.csv")

def modulus_of_toughness(yield_mpa, uts_mpa, elong_percent):
    return 0.5 * (yield_mpa + uts_mpa) * elong_percent / 100

df["Modulus_of_Toughness"] = modulus_of_toughness(df["YS_MPa"], df["UTS_MPa"], df["Elong_pct"])

stage_map = {
    "ramp_to_solution": 1,
    "solutionize_hold": 2,
    "quench": 3,
    "ramp_to_age": 4,
    "age_hold": 5,
    "air_cool": 6
}
df['Stage_Label'] = df['Stage'].map(stage_map).fillna(0).astype(int)

if 'Elapsed_min' not in df.columns:
    df['Elapsed_min'] = df.groupby('Sample_ID').cumcount() + 1

columns_to_drop = ["Alloy_Code", "UTS_MPa", "Elong_pct", "Cp_J_kgK", "k_W_mK", "alpha_m2_s"]
cp_cols = [col for col in df.columns if col.upper().startswith("CP")]
columns_to_drop.extend(cp_cols)

df.drop(columns=columns_to_drop, inplace=True, errors="ignore")

df.to_csv("Al_features_engineered.csv", index=False)
print(f"✅ Feature-engineered dataset saved as 'Al_features_engineered.csv' with {len(df)} rows.")
df.head()
'''
segments.append(("code", feature_block))

content = []
for cell_type, body in segments:
    if cell_type == "markdown":
        content.append(f'<VSCode.Cell language="markdown">\n{body}\n</VSCode.Cell>')
    else:
        content.append(f'<VSCode.Cell language="python">\n{body}\n</VSCode.Cell>')

out_path.write_text('\n\n'.join(content), encoding='utf-8')
print(out_path)
print('Notebook written successfully with', len(segments), 'cells')
