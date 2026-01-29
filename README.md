# Prediction of Molecular Toxicity

A machine learning-powered web application for predicting cardiotoxicity risk of molecules and exploring their chemical space.

## Features

-   **Cardiotoxicity Prediction**: Uses an XGBoost model to predict the risk of cardiotoxicity based on molecular fingerprints.
-   **Chemical Space Visualization**: Interactive 3D and 2D UMAP projections to visualize how your molecule compares to a known dataset.
-   **Molecule Editor**: Built-in chemical structure editor (Ketcher) for easy input.
-   **Structural Alerts**: Automatically highlights potential structural warnings (e.g., hERG blockers, high LogP).
-   **3D Molecule View**: Interactive 3D structure visualization.

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd <repository-folder>
    ```

2.  **Create a virtual environment** (Recommended Python 3.10+):
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

**Run the Streamlit application:**

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

## Training

To retrain the UMAP feature extraction and dimensionality reduction models:

1.  Place your training data in `data/training_data.csv` (Expected column: `smiles`, `ACTIVITY`).
2.  Run the training script:
    ```bash
    python train_umap.py
    ```

This will generate new artifacts in the `data/` directory (`umap_model.joblib`, `umap_scaler.joblib`, etc.).

## Dependencies

-   `streamlit`
-   `rdkit`
-   `scikit-learn`
-   `umap-learn`
-   `plotly`
-   `xgboost` (implied by usage, though ensure it's in requirements)
