# 🏠 Satellite Imagery-Based Property Valuation

A multimodal machine learning system that predicts house prices by fusing traditional tabular housing features with spatial features extracted from satellite imagery via the Google Maps Static API. The core hypothesis — and finding — is that environmental context (vegetation cover, road density, neighbourhood texture) meaningfully improves price prediction accuracy over tabular data alone.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Features](#features)
- [Models](#models)
- [Setup & Installation](#setup--installation)
- [Running the Pipeline](#running-the-pipeline)
- [Datasets](#datasets)
- [Outputs](#outputs)
- [Key Findings](#key-findings)
- [Requirements](#requirements)

---

## Overview

Traditional property valuation relies on structural attributes like bedroom count, square footage, and condition. This project augments that data with satellite-derived spatial signals — vegetation coverage, road density, and texture uniformity — fetched at three zoom levels (16, 17, 18) for every property's GPS coordinates.

The pipeline compares four ML models trained on (a) tabular features only, and (b) tabular + satellite image features, using RMSE and R² as evaluation metrics.

---

## Project Structure

```
Satellite-Imagery-based-Property-Valuation/
│
├── data set/
│   ├── tabular_data.xlsx              # Cleaned tabular-only training data
│   ├── tabular_image_data.xlsx        # Tabular + satellite features (training)
│   ├── prediction_data.xlsx           # Final test set with all features
│   ├── data_fetcher_prediction.xlsx   # Raw satellite features for test set
│   ├── houses_with_zoom_features.xlsx # Satellite features appended to train set
│   └── output.xlsx                    # Cleaned training data (pre-image enrichment)
│
├── data_fetcher.py                    # Satellite image download & feature extraction
├── Preprocessing .ipynb               # Data cleaning, EDA, feature engineering
├── model_training .ipynb              # Model training, evaluation & predictions
│
├── train(1)(train(1)).csv             # Raw training dataset (King County house sales)
├── test2.xlsx                         # Raw test dataset
├── final_pred.csv                     # Final XGBoost predictions on test set
│
├── Satellite Based Property Valuation_Report.pdf
├── requirements.txt
└── README.md
```

---

## How It Works

The pipeline runs in three sequential stages:

### Stage 1 — Preprocessing (`Preprocessing.ipynb`)
- Parses and cleans raw King County housing data
- Drops invalid records (0 bedrooms or bathrooms)
- Type-casts `floors` and `bathrooms` to integers
- Engineers features: `year`, `rooms_per_sqft`, `land_balance_score`, `accessibility_index`
- Produces `output.xlsx` (clean tabular data) and `tabular_data.xlsx`

### Stage 2 — Satellite Feature Extraction (`data_fetcher.py`)
For every property's `(lat, lon)`:
1. Fetches a 256×256 satellite image at each zoom level (16, 17, 18) via the Google Maps Static API
2. Super-resolves images using Stable Diffusion x4 Upscaler (GPU recommended)
3. Runs colour-space segmentation (HSV + LAB) to extract:
   - **Green mask** — vegetation pixels
   - **Road mask** — road/pavement pixels (morphologically cleaned)
4. Computes GLCM texture uniformity via `scikit-image`
5. Validates Grad-CAM attention maps against segmentation masks using an EfficientNetB0 backbone with four lightweight regression heads
6. Appends per-zoom features to the dataframe → `houses_with_zoom_features.xlsx`

### Stage 3 — Model Training (`model_training.ipynb`)
- Loads both `tabular_data.xlsx` and `tabular_image_data.xlsx`
- Log-transforms the target (`price`) to reduce skew
- Trains and evaluates four models on both feature sets
- Runs XGBoost predictions on the test set → `final_pred.csv`

---

## Features

### Tabular Features
| Feature | Description |
|---|---|
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms (cast to int) |
| `floors` | Number of floors (cast to int) |
| `sqft_living` | Interior living area (sq ft) |
| `sqft_lot` | Lot area (sq ft) |
| `sqft_above` | Above-ground area (sq ft) |
| `sqft_basement` | Basement area (sq ft) |
| `waterfront` | Waterfront property flag |
| `view` | View quality score |
| `condition` | Property condition rating |
| `grade` | Construction quality grade |
| `yr_built` | Year constructed |
| `yr_renovated` | Last renovation year |
| `lat`, `long` | GPS coordinates |
| `zipcode` | Location zip code |

### Satellite Image Features (per zoom level 16, 17, 18)
| Feature | Description |
|---|---|
| `green_z{16,17,18}` | Fraction of pixels classified as vegetation |
| `road_z{16,17,18}` | Fraction of pixels classified as road/pavement |
| `texture_z{16,17,18}` | GLCM homogeneity (neighbourhood uniformity) |

### Engineered Spatial Indices
| Feature | Formula | Meaning |
|---|---|---|
| `green_mean` | Mean of `green_z*` | Overall vegetation coverage |
| `road_mean` | Mean of `road_z*` | Overall road density |
| `texture_mean` | Mean of `texture_z*` | Neighbourhood uniformity |
| `land_balance_score` | `green_mean - road_mean` | Nature vs. infrastructure balance |
| `accessibility_index` | `road_mean / green_mean` | Urban accessibility relative to greenery |

---

## Models

Four regression models are trained and compared across both feature sets:

| Model | Notes |
|---|---|
| **Linear Regression** | Baseline; trained on StandardScaler-normalised features |
| **Decision Tree** | Unscaled; `random_state=42` |
| **Random Forest** | 200 estimators, `max_depth=15`, parallelised |
| **XGBoost** | 2000 estimators, `lr=0.03`, `max_depth=5`, `subsample=0.8`; used for final predictions |

Evaluation metrics: **RMSE** and **R²** on a held-out 20% test split. The final predictions are generated using the XGBoost model trained on the full tabular + image feature set.

---

## Setup & Installation

### Prerequisites
- Python 3.8+
- A [Google Maps Static API key](https://developers.google.com/maps/documentation/maps-static/get-api-key)
- GPU recommended for super-resolution (Stable Diffusion step); CPU works but is slow

### Clone & Install

```bash
git clone https://github.com/YourUsername/Satellite-Imagery-based-Property-Valuation.git
cd Satellite-Imagery-based-Property-Valuation

# (Optional but recommended) create a virtual environment
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### Configure API Key

Create a `.env` file in the project root:

```
GOOGLE_MAPS_API_KEY=your_api_key_here
```

Or export it directly:

```bash
export GOOGLE_MAPS_API_KEY="your_api_key_here"
```

---

## Running the Pipeline

Run the three stages in order:

### 1. Data Preprocessing

```bash
jupyter notebook "Preprocessing .ipynb"
```

Run all cells. Produces `output.xlsx` and `tabular_data.xlsx`.

### 2. Satellite Feature Extraction

```bash
python data_fetcher.py
```

This will:
- Read `output.xlsx`
- Fetch satellite images from Google Maps for every property (9 images/property × 3 zooms)
- Extract and append green, road, and texture features
- Save `houses_with_zoom_features.xlsx`

> **Cost note:** The Google Maps Static API charges per image request beyond the free tier. For large datasets, pre-check quota and billing.

### 3. Model Training & Prediction

```bash
jupyter notebook "model_training .ipynb"
```

Run all cells. Outputs a comparison table of model metrics and saves predictions to `final_pred.csv`.

---

## Datasets

The project uses the **King County House Sales** dataset (Washington State, USA), which contains ~21,000 residential property transactions with GPS coordinates. The coordinates are used to pull satellite imagery for each property.

| File | Description |
|---|---|
| `train(1)(train(1)).csv` | Raw training data (~21k rows) |
| `test2.xlsx` | Raw test data |
| `tabular_data.xlsx` | Cleaned training data (tabular only) |
| `tabular_image_data.xlsx` | Cleaned training data with satellite features |
| `prediction_data.xlsx` | Test set with all features, ready for inference |
| `final_pred.csv` | XGBoost price predictions on the test set |

---

## Outputs

| Output | Description |
|---|---|
| `final_pred.csv` | Predicted house prices (property `id` + `predicted_price`) |
| `data/original/` | Raw satellite images per property per zoom |
| `data/super_resolved/` | Upscaled versions (4× via Stable Diffusion) |
| `data/segmentation/` | Green + road segmentation mask overlays |
| `data/gradcam/` | Grad-CAM attention maps for all four feature heads |

---

## Key Findings

- **Living area** is the strongest predictor of price among tabular features
- **Waterfront**, **view**, and **grade** are highly influential structural attributes
- **Bathrooms** have a stronger impact on price than bedroom count
- **Extreme bedroom counts** (very low or very high) are associated with lower prices
- **Lot size alone** is weakly correlated with price
- Adding **satellite features** — particularly green coverage and road density — meaningfully improves model R² over tabular-only baselines
- **Texture uniformity** captures neighbourhood consistency and urban structure, adding a signal not available in tabular form
- **XGBoost** consistently outperforms Linear Regression and Decision Trees across both feature sets; `R² ≈ 0.897` was achieved after hyperparameter tuning

---

## Requirements

```
numpy
pandas
matplotlib
seaborn
opencv-python
scikit-image
scikit-learn
xgboost
requests
tqdm
openpyxl
jupyter
python-dotenv
Pillow
torch
diffusers
tensorflow
```

Install all with:

```bash
pip install -r requirements.txt
```

> **Note:** `torch` and `diffusers` are only required for the super-resolution step in `data_fetcher.py`. If you skip super-resolution and use original-resolution images only, these can be omitted.

---

## License

See `LICENSE` for details.
