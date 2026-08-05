# Real-Time Heat Treatment Optimizer

## 1. Overview

This project is a Streamlit-based application for simulating and optimizing a heat-treatment process for aluminum alloys, especially for a T6-style treatment workflow. The code is designed to help users:

- choose or override a sample composition and geometry,
- optimize a heat-treatment schedule,
- predict sample temperature during the process,
- estimate mechanical properties such as yield strength, hardness, and toughness,
- simulate the process in a live dashboard.

The app is intended as a decision-support and simulation tool. It is not a replacement for real industrial control or validation on physical hardware.

---

## 2. Purpose of the code

The script in this workspace combines several ideas:

1. Data-driven modeling of thermal behavior using a sequence model (LSTM).
2. Property prediction using Random Forest regressors.
3. Optimization of process temperature and hold times using Bayesian Optimization.
4. Visual simulation of a two-furnace heat-treatment process.

In simple terms, the app tries to answer:

- What temperature will the sample reach over time?
- What mechanical properties will the part likely have?
- What schedule should I use to improve the outcome?

---

## 3. What the app is trying to model

The workflow follows a typical heat-treatment cycle for an aluminum alloy such as AlSi7Mg (A356):

- ramp to solution temperature,
- solutionize hold,
- quench,
- ramp to aging temperature,
- age hold,
- air cooling.

The app uses a simplified surrogate model approach to estimate how the sample responds to the furnace schedule.

---

## 4. Main workflow of the code

The program runs in the following order:

1. Load a dataset
   - Uses an uploaded CSV file if provided.
   - Otherwise, tries to use a local CSV file.
   - If none is available, it generates a fallback synthetic dataset.

2. Prepare the data
   - Converts columns to numeric values.
   - Creates stage labels.
   - Builds timing features such as elapsed minutes.

3. Train a temperature prediction model
   - Builds an LSTM model to predict sample temperature from past furnace behavior.
   - Saves the trained model and scalers.

4. Train property prediction models
   - Trains Random Forest models for yield strength, hardness, and toughness.
   - Trains additional phase-fraction models for microstructural phases.

5. Optimize the heat-treatment schedule
   - Uses Bayesian Optimization with the Gaussian Process approach.
   - Searches for temperature/hold combinations that minimize a score based on:
     - scrap risk,
     - energy usage,
     - process time.

6. Display and simulate the optimized schedule
   - Shows the optimized plan stage by stage.
   - Runs a live-style simulation with charts for temperature, properties, energy, and phase evolution.

---

## 5. Step-by-step explanation of the code

### 5.1 Page setup and styling

The code starts by configuring the Streamlit page and applying a custom visual style. This is only for the user interface and does not affect the model logic.

### 5.2 Sidebar configuration

The app allows the user to:

- upload a CSV file,
- choose whether to use a local file,
- set thresholds for yield strength, hardness, and toughness,
- optionally override composition and size values.

These controls affect the optimization and the live simulation.

### 5.3 Fixed process parameters

The code defines several engineering constants such as:

- maximum ramp rate,
- specific heat value,
- sequence length used by the LSTM,
- stage mapping values.

These constants define the structure of the process model.

### 5.4 Data loading and cleanup

The function `load_dataset` reads the dataset. If no file is available, it generates a realistic synthetic dataset. The data is then cleaned so that the model can use it reliably.

Important features include:

- `Mass_g`
- `L_cm`, `B_cm`, `H_cm`
- `Furnace_Temp_C`
- `Sample_Temp_C`
- `YS_MPa`
- `Hardness_HV`
- `Modulus_of_Toughness`
- phase fraction columns
- stage labels and elapsed time

### 5.5 Synthetic fallback data generator

If no real dataset is found, the code creates a synthetic dataset that mimics a heat-treatment process. This is useful for testing the app when real experimental data is unavailable.

### 5.6 LSTM dataset construction

The code prepares time-series sequences from the data. Each sequence is built from a sliding window of past steps, and the model learns to predict the next sample temperature.

This is why the script uses a sequence length of 12 time steps.

### 5.7 LSTM temperature model

The LSTM model is used to predict the sample temperature during a process. It learns from past furnace temperatures and process context.

#### LSTM model inputs
The model receives a sequence of features such as:

- furnace temperature,
- stage label,
- elapsed time,
- mass,
- composition values,
- phase fraction features.

#### LSTM model output
The model outputs one value:

- predicted sample temperature.

This is the core thermal surrogate model for the app.

### 5.8 Random Forest property models

The app trains several Random Forest regressors to estimate mechanical properties.

These models predict:

- `YS_MPa` (yield strength),
- `Hardness_HV`,
- `Modulus_of_Toughness`.

The Random Forest models use features such as composition, temperature, stage, elapsed time, and mass.

### 5.9 Phase fraction models

Additional Random Forest models estimate phase fractions, which describe the changing microstructure of the alloy over the cycle.

These are used as supporting features for the simulation.

### 5.10 Prediction helpers

The code contains helper functions that build the correct input format for prediction. These functions are used in the optimization loop and the live simulation.

### 5.11 Bayesian Optimization

The script uses `gp_minimize` from the `skopt` library. This is a Gaussian-process-based Bayesian optimization method.

The optimization searches for a schedule that is likely to give a good result by minimizing a custom objective score. The score includes:

- scrap probability,
- energy consumption,
- total process time.

This makes the optimizer a practical trial-and-error search engine for the heat-treatment process.

### 5.12 UI for schedule optimization

When the user presses the optimizer button, the app:

- creates a search space based on the sample mass,
- evaluates many candidate schedules,
- selects the best one,
- displays the optimized furnace schedule.

### 5.13 Live simulation

After the schedule is optimized, the app simulates the process in real time.

The simulation:

- generates furnace temperature values,
- predicts sample temperature using the thermal model,
- predicts mechanical properties using Random Forest models,
- updates charts and metrics live.

This gives the user a visual idea of how the process behaves over time.

---

## 6. Models used and their input/output

| Model | Purpose | Input | Output |
|---|---|---|---|
| LSTM temperature predictor | Predict sample temperature over time | A sequence of thermal/process features including furnace temperature, stage, elapsed time, mass, composition, and phase features | Predicted sample temperature |
| Random Forest regressor for YS | Predict yield strength | Composition, phase features, furnace temperature, sample temperature, stage, elapsed time, mass | Yield strength in MPa |
| Random Forest regressor for hardness | Predict hardness | Same as above | Hardness in HV |
| Random Forest regressor for toughness | Predict toughness | Same as above | Modulus of toughness |
| Phase fraction models | Predict phase evolution | Sample temperature and alloy composition | Phase fraction values |
| Bayesian optimizer | Search for best heat-treatment schedule | Candidate schedule parameters (temperatures and hold times) | A scalar objective score used for ranking schedules |

---

## 7. Main inputs required by the app

The user or the dataset provides the following inputs:

- sample mass in grams,
- sample dimensions in cm,
- chemical composition values such as Si, Mg, Cu, Fe, Mn, Ti,
- optional process thresholds for mechanical properties,
- stage parameters like temperature and hold time.

The app can either use the dataset’s existing values or override them manually.

---

## 8. Main outputs produced by the app

The app produces or displays:

- optimized process schedule,
- predicted sample temperature curve,
- predicted properties over time,
- phase-fraction trends,
- cumulative energy usage,
- scrap indicator based on threshold violations.

---

## 9. How to run the application

Open the project folder and run:

```bash
streamlit run "2. Real time GUI code.py"
```

If you are using Windows PowerShell, the command is the same but with the correct path.

---

## 10. Important notes

- This program uses machine-learning surrogate models, not a fully detailed physics-based solver.
- The fallback synthetic data is helpful for testing, but real data is preferred.
- The app should be used as a support tool, not as a direct replacement for validated industrial control.
- Always validate the predicted schedule with real experiments or real hardware before deployment.

---

## 11. Summary

This code is a heat-treatment planning and simulation tool. It combines:

- time-series modeling for temperature prediction,
- machine-learning regression for material properties,
- Bayesian optimization for schedule search,
- an interactive dashboard for visualization.

The overall idea is to turn a heat-treatment process into a data-driven optimization problem that can be explored interactively.
