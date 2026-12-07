# House Price Prediction — End-to-End ML Engineering Project

[![ML CI Pipeline](https://github.com/MiloszZ2222/ml-production-project/actions/workflows/ci.yml/badge.svg)](https://github.com/MiloszZ2222/ml-production-project/actions/workflows/ci.yml)

An end-to-end machine learning project for predicting residential property sale prices using the **Ames Housing / Kaggle House Prices** dataset. The project goes beyond model training: it includes exploratory data analysis, feature engineering, hyperparameter optimization, experiment tracking, a validated inference API, a Streamlit interface, containerization, and continuous integration.

**Try it locally:** clone the repository, run `docker compose up --build`, and open **http://localhost:8501**. Docker Desktop (or Docker Engine with Compose) is required; you do not need to install Python or configure AWS credentials for inference.

> **Scope:** This is a technical demonstration using historical housing data from Ames, Iowa. Predictions are expressed in USD and are not current real-estate appraisals. The model requires a publicly accessible artifact hosted in Amazon S3 during startup.

## Demo

**Streamlit UI** — http://localhost:8501  
**FastAPI interactive documentation** — http://localhost:8000/docs

<!-- TODO: Add a screenshot after capturing the running Streamlit app. -->
<!-- Example: ![Streamlit prediction demo](docs/images/streamlit-demo.png) -->

The UI starts from a complete example property and lets users modify selected features. Streamlit sends the full **79-feature** request to the existing `POST /predict` endpoint; the model is served only by FastAPI.

## Architecture

```mermaid
flowchart TD
    A[User / recruiter] --> B[Streamlit UI :8501]
    B -->|HTTP POST /predict| C[FastAPI :8000]
    C --> D[Pydantic input validation]
    D --> E[scikit-learn Pipeline]
    E --> F[Preprocessing / feature engineering]
    F --> G[XGBoost regressor]
    G --> C
    C -->|Predicted price JSON| B
    S[(Amazon S3: model.zip)] -->|HTTPS download at API startup| H[SHA-256 verification + MLflow model loading]
    H --> E
    subgraph Docker Compose
      B
      C
      D
      E
      F
      G
      H
    end
```

- **FastAPI**: input validation, model loading, and inference.
- **Streamlit**: user-friendly input and result display; communicates with FastAPI over HTTP.
- **Docker Compose**: runs two containers on a shared network from the same application image.
- **Amazon S3**: hosts the approved model artifact. Its integrity is checked against the configured SHA-256 checksum.
- **GitHub Actions**: runs pytest and builds the Docker image on pull requests and pushes to `main`. The CI workflow does **not** deploy an always-on public website.

## Model development

The project uses the **Ames Housing** data from the Kaggle _House Prices: Advanced Regression Techniques_ competition. The original prediction input contains 79 explanatory features; `SalePrice` is the target.

The development process includes:

1. Exploratory analysis of missing values, numeric distributions, categorical variables, and relationships with `SalePrice`.
2. A reusable preprocessing pipeline with missing-value handling, feature transformations, ordinal and one-hot encoding, and engineered features for building age, area, and bathrooms.
3. An XGBoost baseline and **5-fold cross-validation**.
4. **Optuna** hyperparameter optimization and alternative feature-selection experiments.
5. Selection of the tuned **full-feature XGBoost pipeline**, balancing validation performance against operational simplicity.
6. Final evaluation on a held-out test partition (20%, reserved before optimization).

### Results

The following results are reported in `notebooks/03_model_training.ipynb`:

| Model / strategy                                                        | 5-fold CV validation RMSLE |
| ----------------------------------------------------------------------- | -------------------------: |
| Baseline XGBoost                                                        |                     0.1206 |
| Tuned XGBoost, all features **(selected)**                              |                 **0.1175** |
| Tune, then feature selection (87 encoded features)                      |                     0.1184 |
| Feature selection, then tune (87 encoded features)                      |                     0.1193 |
| Joint optimization of feature selection and model (75 encoded features) |                     0.1169 |

Although joint optimization had the lowest observed CV RMSLE, the gain over the full-feature model was small (approximately 0.0006), and it introduced an extra model-based selection step. The simpler tuned XGBoost pipeline was selected for serving.

**Final holdout evaluation of the selected model:**

| Metric |          Value |
| ------ | -------------: |
| RMSLE  |     **0.1618** |
| RMSE   | **$49,764.42** |
| MAE    | **$17,433.75** |

Holdout RMSLE was higher than CV RMSLE. An error analysis found that two unusual properties accounted for **52.51%** of total squared logarithmic error. Excluding them in a _diagnostic sensitivity analysis only_ reduced RMSLE to 0.1119; **the official holdout RMSLE remains 0.1618**. Results for atypical properties can therefore be less reliable.

> **Note:** Notebook metrics describe the evaluated candidate. The deployed model is loaded from the approved, versioned S3 artifact; this README does not claim that a fresh deployment was independently benchmarked against the notebook holdout split.

## Quick start (local demo)

### Prerequisites

- Git
- Docker Desktop (Windows/macOS), or Docker Engine + Docker Compose plugin (Linux)
- Internet access for the first image build **and each API startup**, because FastAPI downloads the approved model from the public S3 URL

### Run

```bash
git clone https://github.com/MiloszZ2222/ml-production-project.git
cd ml-production-project
docker compose up --build
```

Wait for the API container to become **healthy** and for the Streamlit container to start. Then open:

- **Web app:** http://localhost:8501
- **API docs:** http://localhost:8000/docs
- **Model status:** http://localhost:8000/model-info

To run in the background:

```bash
docker compose up -d --build
docker compose ps
```

To stop and remove the containers and Compose network (while keeping the built image):

```bash
docker compose down
```

The application binds ports `8000` and `8501` to **127.0.0.1** on the host. This is intentionally a **local demo**, not a public 24/7 service.

### Test the API directly

The repository includes `example_house.json`, which matches the required request schema:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary "@example_house.json"
```

Example response (for the currently configured model):

```json
{ "predicted_price": 206048.015625 }
```

The API also returns HTTP **422** for invalid or missing input fields and HTTP **503** when the model is unavailable.

## Code and experiments

```text
.
├── .github/workflows/ci.yml   # Automated tests and Docker image build
├── configs/config.yaml        # ML, data, API and model artifact settings
├── notebooks/                # EDA, feature engineering and model experiments
├── scripts/                  # Training and MLflow utilities
├── src/
│   ├── api/                   # FastAPI, Pydantic schemas and model loader
│   ├── ui/app.py              # Streamlit demo
│   ├── preprocessing.py      # Reusable preprocessing pipeline
│   ├── transformers.py       # Custom feature transformations
│   ├── train.py              # Model training pipeline
│   ├── data.py               # Data loading
│   └── config.py             # Configuration management
├── tests/                    # API, UI, preprocessing and training tests
├── example_house.json        # Complete example inference request
├── compose.yaml              # API + Streamlit orchestration
├── Dockerfile
└── pyproject.toml
```

Model development and inference are deliberately separated. Training uses the dataset configured in S3, while the inference containers only need to download the approved model artifact over HTTPS.

## Tests and continuous integration

The test suite covers API input validation and inference behavior (using mocks where appropriate), Streamlit request/response behavior, configuration, preprocessing, custom transformers, and model training helpers. Tests do not require a live S3 download.

With a local Python environment and development dependencies installed:

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/ -v
```

On Windows, if pytest cannot access its default temporary directory, run:

```bash
python -m pytest tests/ -v --basetemp=.pytest_tmp
```

The GitHub Actions workflow runs tests first, then builds a Docker image if testing succeeds. Pull requests are checked before merging into `main`.

## Technology stack

**ML:** Python, pandas, scikit-learn, XGBoost, Optuna, MLflow  
**Serving / UI:** FastAPI, Pydantic, Streamlit  
**Infrastructure:** Docker, Docker Compose, Amazon S3  
**Quality:** pytest, GitHub Actions

## Data attribution

Dataset: Kaggle — [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Ames Housing).
