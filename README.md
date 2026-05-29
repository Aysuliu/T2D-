# T2D Risk Predictor

> A Streamlit application and PyTorch training pipeline for multimodal Type 2 Diabetes risk prediction using tabular health datasets.

This project combines several structured health data sources, including EHR-style records, lifestyle measurements, clinical summaries, PIMA diabetes data, CDC health indicators, and hospital utilization data. The main model is a PyTorch neural network with separate branches for each data source, followed by a fusion layer that predicts a Type 2 Diabetes risk score.

The repository also includes dataset analysis scripts, a saved trained model, a Streamlit interface for manual patient-style input, a BMI what-if simulation, and experimental SHAP explanation support.

## Features

- Multimodal tabular ML pipeline using EHR, lifestyle, clinical, PIMA, CDC, and hospital datasets
- PyTorch neural network with one branch per data source and a shared fusion layer
- Streamlit app for entering health values and generating a diabetes risk score
- BMI what-if simulation to compare baseline and adjusted risk predictions
- Dataset profiling and visualization script for CSV inputs
- Experimental SHAP-based prediction explanation helper

## Project Structure

| Path | Description |
|------|-------------|
| `streamlit_app.py` | Main Streamlit user interface for risk prediction |
| `model.py` | Multimodal PyTorch model definition |
| `train.py` | Training and evaluation script |
| `data_preprocessing.py` | Loads, aligns, scales, and batches tabular datasets |
| `preprocess_clinical.py` | Builds clinical summary features |
| `whatif.py` | Runs baseline vs changed-input predictions |
| `simulate.py` | Simple script for testing model inference with dummy tensors |
| `shap_explainer.py` | Experimental SHAP explanation wrapper |
| `analyze_datasets.py` | Generates dataset summaries and plots |
| `datasets/` | Local datasets used for training and analysis |
| `dataset analysis/` | Generated dataset analysis images and summary files |
| `best_model.pt` | Saved trained model used by the Streamlit app |
| `reports/` | Graduation project reports and related materials |

## Tech Stack

| Layer | Technologies |
|-------|--------------|
| App UI | Streamlit |
| ML Model | PyTorch |
| Data Processing | Pandas, NumPy, scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Explainability | SHAP |

## Model

The model in `model.py` is `MultimodalT2DPredictor`. It accepts six tabular inputs:

| Input Branch | Feature Count | Example Source |
|--------------|---------------|----------------|
| EHR | 8 | `datasets/ehr/diabetes.csv` |
| Lifestyle | 4 | `datasets/lifestyle/diabetes-2.csv` |
| Clinical | 6 | Processed clinical tables |
| PIMA | 8 | `datasets/pima/diabetes-3.csv` |
| CDC | 10 | `datasets/cdc/diabetes_binary_5050split_health_indicators_BRFSS2015.csv` |
| Hospital | 10 | `datasets/hospital/diabetic_data.csv` |

Each branch uses linear layers, ReLU activation, and batch normalization. The branch outputs are concatenated and passed through a fusion network for binary diabetes risk prediction.

## Getting Started

Create and activate a Python virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install the required packages:

```bash
pip install streamlit torch pandas numpy scikit-learn matplotlib seaborn shap
```

Run the Streamlit app:

```bash
streamlit run streamlit_app.py
```

Train the model:

```bash
python train.py
```

Run dataset analysis:

```bash
python analyze_datasets.py
```

## Data Notes

The training pipeline expects local CSV files under `datasets/`, including:

- `datasets/ehr/diabetes.csv`
- `datasets/lifestyle/diabetes-2.csv`
- `datasets/pima/diabetes-3.csv`
- `datasets/cdc/diabetes_binary_5050split_health_indicators_BRFSS2015.csv`
- `datasets/hospital/diabetic_data.csv`
- clinical CSV files under `datasets/clinical/`

The preprocessing pipeline aligns the different datasets by trimming them to a shared minimum length. This makes the project useful as a multimodal modeling prototype, but the rows should not be interpreted as real linked patient records across all sources unless the datasets have been explicitly joined by patient identity.

## Current Limitations

- There is no FastAPI, Flask, React, or TypeScript frontend in the current repository.
- There is no medical image model or EfficientNet-based retinopathy classifier in the current code.
- There is no LSTM or wearable time-series disease progression model in the current code.
- The coaching guidance in the app is rule-based text around predicted risk categories, not an LLM assistant.
- A `requirements.txt` file is not currently included.

## Graduation Project

This project was developed as a graduation project at Pusan National University, Computer Science, 2026, focused on multimodal tabular health data integration for Type 2 Diabetes risk prediction.

## Author

**Aysuliu Bakhieva** - [GitHub](https://github.com/Aysuliu) - [Portfolio](https://portfolio-aysulu.my.canva.site/)
