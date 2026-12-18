# Physics Informed Neural Network for pollutant-atmospheric modelling

This is our Master's project for understanding, modelling and predicting air pollution in Delhi using a Physics Informed Neural Network.
Baseline - LSTM, Transformer models

Current Status Update:
This is an ongoing project and as of 18/12, the following components are completed:
1. LSTM baseline
2. Transformer baseline
3. Basic PINN

## Setup

Use Python 3.10 or newer, then install the listed dependencies from the project root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

PyTorch can require a platform-specific install to enable GPU support; use the appropriate PyTorch installation for your system if needed.

## Data

Note: Currently not using DVC. Please email amodahegde@gmail.com or run the data retrieval script for the data.

The checked-in `data/` directory contains the inputs used during development. DVC-managed files may need to be fetched from the configured remote:

```bash
dvc pull
```

`src/data/get.py` retrieves hourly air-quality and archive weather observations for Delhi from Open-Meteo and writes a bronze CSV. The latitude, longitude, date range, and output path are defined in that script. `src/featengg/feature_engineering.py` reads the bronze PM2.5 CSV and writes the engineered silver dataset.

Those scripts currently contain absolute paths rooted at `D:/miniproject`; update those paths to your local project directory before running them elsewhere. Data collection also requires network access and availability of the Open-Meteo API.

## Running experiments

Run commands from the repository root because the model scripts load `params.yaml` and datasets using paths relative to the root.

```bash
python src/models/lstm.py
python src/models/transformer.py
python utils/tune_lstm.py --n-trials 30
```

The LSTM and Transformer log experiments to MLflow. Start the MLflow UI from the root to inspect local runs:

```bash
mlflow ui
```

The PINN's DVC stage is declared in `dvc.yaml`; run it with `dvc repro` after its input dataset is available. The model scripts and DVC stage may require configuration adjustments for a different machine or dataset layout.

## Configuration and outputs

Edit `params.yaml` to change data paths, lookback windows, model dimensions, training settings, and MLflow experiment names. Training scripts save model/scaler artifacts under `models/` as configured. EDA outputs are written to `results/`; MLflow tracking data is stored locally by default.

## Results

### LSTM
| Metric | Value | Models |
| :--- | :--- | :--- |
| mean_cv_loss | 0.001146 | model |
| mean_cv_rmse | 10.738961 | model |
| mean_cv_mae | 7.162524 | model |
| test_rmse | 10.669515 | model |
| test_mae | 6.950355 | model |
### Transformer
| Metric | Value | Models |
| :--- | :--- | :--- |
| train_loss | 0.001119 | model |
| test_rmse | 10.874194 | model |
| test_mae | 6.766656 | model
