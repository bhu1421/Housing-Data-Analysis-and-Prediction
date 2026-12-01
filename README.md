## Housing ML end2end Project

## Project Overview

Housing Regression MLE is an end-to-end machine learning pipeline for predicting housing prices using XGBoost. The project follows ML engineering best practices with modular pipelines, experiment tracking via MLflow, containerization, AWS cloud deployment, and comprehensive testing. The system includes both a REST API and a Streamlit dashboard for interactive predictions.

## Architecture

The codebase is organized into distinct pipelines following the flow:
`Load → Preprocess → Feature Engineering → Train → Tune → Evaluate → Inference → Batch → Serve`

## 🚀 Live Demo

[Explore the EstateIQ Dashboard](http://43.204.230.4:8501/dashboard/)

Deployed on AWS EC2 using Docker and Streamlit.

### Core Modules

- **`src/feature_pipeline/`**: Data loading, preprocessing, and feature engineering
  - `load.py`: Time-aware data splitting (train <2020, eval 2020-21, holdout ≥2022)
  - `preprocess.py`: City normalization, deduplication, outlier removal  
  - `feature_engineering.py`: Date features, frequency encoding (zipcode), target encoding (city_full)

- **`src/training_pipeline/`**: Model training and hyperparameter optimization
  - `train.py`: Baseline XGBoost training with configurable parameters
  - `tune.py`: Optuna-based hyperparameter tuning with MLflow integration
  - `eval.py`: Model evaluation and metrics calculation

- **`src/inference_pipeline/`**: Production inference
  - `inference.py`: Applies same preprocessing/encoding transformations using saved encoders

- **`src/batch/`**: Batch prediction processing
  - `run_monthly.py`: Generates monthly predictions on holdout data

- **`src/api/`**: FastAPI web service
  - `main.py`: REST API with S3 integration, health checks, prediction endpoints, and batch processing

### Web Applications

- **`app.py`**: Streamlit dashboard for interactive housing price predictions
  - Real-time predictions via FastAPI integration
  - Interactive filtering by year, month, and region
  - Visualization of predictions vs actuals with metrics (MAE, RMSE, % Error)
  - Yearly trend analysis with highlighted selected periods

- **`src/dashboard/scenario_view.py`** — Streamlit form for ZIP-level price estimates from editable inputs

### Cloud Infrastructure & Deployment

- **AWS S3 Integration**: Data and model storage in `house-price-421-bucket` bucket
- **Amazon ECR**: Container registry for Docker images
- **Amazon EC2** — Ubuntu host for the FastAPI and Streamlit containers
- **CI/CD** — GitHub Actions tests the Docker build, publishes both images to ECR, and deploys through Systems Manager Run Command

### Data Leakage Prevention

The project implements strict data leakage prevention:
- Time-based splits (not random)
- Encoders fitted only on training data
- Leakage-prone columns dropped before training
- Schema alignment enforced between train/eval/inference

## Common Commands

### Environment Setup

Use Python 3.11. From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Testing
```bash
# Run all tests
pytest

# Run specific test modules  
pytest tests/test_features.py
pytest tests/test_training.py
pytest tests/test_inference.py

# Run with verbose output
pytest -v
```

### Data Pipeline
```bash
# 1. Load and split raw data
python src/feature_pipeline/load.py

# 2. Preprocess splits
python -m src.feature_pipeline.preprocess

# 3. Feature engineering
python -m src.feature_pipeline.feature_engineering
```

### Training Pipeline
```bash
# Train baseline model
python src/training_pipeline/train.py

# Hyperparameter tuning with MLflow
python src/training_pipeline/tune.py

# Model evaluation
python -m src.training_pipeline.eval
```

### Inference
```bash
# Single inference
python -m src.inference_pipeline.inference --input data/raw/holdout.csv --output predictions.csv

# Batch monthly predictions
python -m src.batch.run_monthly
```

### API Service
```bash
# Start FastAPI server locally
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### Streamlit Dashboard
```bash
# Start Streamlit dashboard locally
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

In **Scenario prediction**, select a year, month, and ZIP code. Edit the market inputs and click **Predict price**. Defaults come from the most recent ZIP record available through the chosen month. For a future month, enter the market values you expect for that month.

### Offline ZIP forecast backtest

Train and backtest the forecast from the repository root:

```powershell
python -m src.training_pipeline.forecast
```

The command saves `models/zip_price_forecast.pkl`. It learns from target months before 2020, selects the method on 2020–2021, and reports a one-step-ahead backtest from January 2022 through December 2023 against the last observed price. The forecast uses prices known at each monthly cutoff.

### Docker
```bash
# Build API container
docker build -t housing-regression .

# Build Streamlit container  
docker build -t housing-streamlit -f Dockerfile.streamlit .

# Create a network so the dashboard can reach the API by name
docker network create housing-net
docker run -d --name housing-api --network housing-net -p 8000:8000 housing-regression

# Run Streamlit container
docker run -d --name housing-streamlit --network housing-net -p 8501:8501 housing-streamlit
```

Open the dashboard at `http://localhost:8501/dashboard`. The API health check is at `http://localhost:8000/health`.

The Docker builds include the local geographic lookup and cleaned holdout data when present. Run training and evaluation from the project checkout, where their datasets are available.

### Deploy to EC2 with GitHub Actions

1. Prepare an **x86-64 Ubuntu EC2 instance** with Docker running and the AWS CLI available to root. Enable the SSM Agent. Attach an EC2 instance role with `AmazonSSMManagedInstanceCore` and ECR pull permissions for the two application repositories. Verify that the instance is **Online** in Systems Manager. [Set up a managed node](https://docs.aws.amazon.com/systems-manager/latest/userguide/setup-instance-permissions.html)
2. Extract the deployment bundle to `/home/ubuntu/housing-app` on EC2. If preparing that directory manually, place the following files there. The release mounts these files from the instance and stores batch results in `data/predictions/` there.

   ```text
   data/processed/cleaning_holdout.csv
   data/raw/usmetros.csv
   models/xgb_best_model.pkl
   models/freq_encoder.pkl
   models/target_encoder.pkl
   ```

3. Make sure the ECR repositories `housing-api` and `housing-streamlit` exist. Configure a GitHub OIDC role in AWS. Limit trust to `repo:bhu1421/Housing-Data-Analysis-and-Prediction:ref:refs/heads/main`. Give the role ECR push access to those two repositories, `ssm:SendCommand` for `AWS-RunShellScript` on the intended EC2 instance, and `ssm:GetCommandInvocation` to read the result. [GitHub OIDC setup](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-aws) · [ECR push permissions](https://docs.aws.amazon.com/AmazonECR/latest/userguide/image-push-iam.html) · [Run Command permissions](https://docs.aws.amazon.com/systems-manager/latest/userguide/run-command-setting-up.html)
4. In GitHub, go to **Settings → Secrets and variables → Actions → Variables** and add these repository variables.

   | Variable | Value |
   | --- | --- |
   | `AWS_REGION` | Region of the EC2 instance |
   | `AWS_ROLE_ARN` | ARN of the GitHub OIDC role |
   | `EC2_INSTANCE_ID` | Target EC2 instance ID, such as `i-0123456789abcdef0` |
   | `ECR_REGION` | Optional. Region of the ECR repositories if different from `AWS_REGION` |

5. Push to `main` or select **Actions → Deploy Docker app to EC2 → Run workflow** on `main`. The workflow runs the feature tests before pushing images, then replaces the `housing-api` and `housing-ui` containers on EC2. It checks both services and restores the prior containers if the rollout fails.

The dashboard listens on EC2 at `127.0.0.1:8501/dashboard`. Open it through your SSH tunnel at `http://localhost:18501/dashboard`. Streamlit reaches the API through the Docker network.

### MLflow Tracking
```bash
# Start MLflow UI (view experiments)
mlflow ui
```

## Key Design Patterns

### Pipeline Modularity
Each pipeline component can be run independently with consistent interfaces. All modules accept configurable input/output paths for testing isolation.

### Cloud-Native Architecture
- **S3-First Storage**: Models and data automatically sync from S3 buckets
- **Containerized Services**: Both API and dashboard run in Docker containers  
- **Deployment checks** — The EC2 rollout checks both containers before removing their previous versions
- **Environment-based Configuration**: Separate configs for local development and production

### Encoder Persistence  
Frequency and target encoders are saved as pickle files during training and loaded during inference to ensure consistent transformations.

### Configuration Management
Model parameters, file paths, and pipeline settings use sensible defaults but can be overridden through function parameters or environment variables. Production deployments use AWS environment variables.

### Testing Strategy
- Unit tests for individual pipeline components
- Integration tests for end-to-end pipeline flows  
- Smoke tests for inference pipeline
- All tests use temporary directories to avoid touching production data

## Dependencies

Key production dependencies (see `requirements.txt`):
- **ML/Data**: `xgboost==3.0.4`, `scikit-learn`, `pandas==2.1.1`, `numpy==1.26.4`
- **API**: `fastapi`, `uvicorn`
- **Dashboard**: `streamlit`, `plotly`
- **Cloud**: `boto3` (AWS integration)
- **Experimentation**: `mlflow`, `optuna`
- **Quality**: `great-expectations`

## File Structure Notes

- **`data/`**: Raw, processed, and prediction data (time-structured, S3-synced)
- **`models/`**: Trained models and encoders (pkl files, S3-synced)
- **`mlruns/`**: MLflow experiment tracking data
- **`notebooks/`**: Jupyter notebooks for EDA and experimentation
- **`tests/`**: Comprehensive test suite with sample data
- **`deploy/ec2/`** — Docker rollout script for the EC2 host
- **CI/CD** — `.github/workflows/ci.yml` builds, tests, and deploys the containers
