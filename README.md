# Housing Price Prediction

An end-to-end XGBoost project for predicting monthly housing prices across 30 U.S. metropolitan areas. It combines a time-based ML pipeline with a FastAPI prediction service and a Streamlit dashboard for comparing predicted and actual prices by region and month.

## Results

- Processed 884,092 observations from 2012–2023 into 874,206 cleaned rows. Built 39 model features and reserved the 2022–2023 split for holdout evaluation.
- The saved tuned model achieved **0.9233 R²**, **$55,699 MAE**, and **$118,203 RMSE** on **148,943 holdout rows**. Its MAE was 81.7% lower than a median-price baseline scored on the same holdout.
- A separate 100-trial Optuna study reached **0.9644 validation R²** after refitting the best notebook settings. The local MLflow experiment contains 149 completed runs.
- A local FastAPI and Streamlit smoke test returned 74,444 predictions in one yearly request. These results describe model quality and local serving behavior.

See the [data split](notebooks/00_data_split.ipynb), [feature engineering](notebooks/02_feature_eng_encoding.ipynb), [baseline](notebooks/03_baseline.ipynb), [XGBoost](notebooks/05_XGBoost.ipynb), and [Optuna and MLflow](notebooks/06_hyperparameter_tuning_MFLow.ipynb) notebooks for the experimental workflow.

## Run locally

Use Python 3.11. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Supply the following project artifacts before starting both services. Use the model and encoders from the same training release.

| Local path | Purpose |
| --- | --- |
| `models/xgb_best_model.pkl` | Saved XGBoost model |
| `models/freq_encoder.pkl` | Training-fitted ZIP frequency encoder |
| `models/target_encoder.pkl` | Training-fitted city target encoder |
| `data/processed/feature_engineered_train.csv` | Training feature schema |
| `data/processed/cleaning_holdout.csv` | Dashboard data and monthly batch inputs |

If using S3, set `S3_BUCKET` and `AWS_REGION` to your bucket and region and use credentials with read access. The services can download the model and required CSVs on startup. Place the encoder files in `models/` locally. The [S3 notebook](notebooks/07_S3_push_datasets_AWS.ipynb) documents the object layout.

Start FastAPI in one terminal and Streamlit in another, with the virtual environment active in both:

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
python -m streamlit run app.py
```

Open Streamlit at `http://localhost:8501` and the API docs at `http://127.0.0.1:8000/docs`. To use a different prediction endpoint, set `API_URL` before starting Streamlit.

## Tests

```powershell
$testTemp = Join-Path $env:TEMP ("housing-pytest-" + [guid]::NewGuid().ToString("N"))
python -m pytest --basetemp $testTemp
```

The training and inference tests also use `data/processed/feature_engineered_eval.csv` and the saved model artifacts.

### One-month ZIP price forecast

Train and backtest the forecast from the repository root:

```powershell
python -m src.training_pipeline.forecast
```

The command saves `models/zip_price_forecast.pkl`. It learns from target months before 2020, selects the method on 2020–2021, and reports a one-step-ahead backtest from January 2022 through December 2023 against the last observed price. The forecast uses prices known at each monthly cutoff.

In the Streamlit sidebar, select **One-month forecast**. **Project history** demonstrates a January 2024 forecast. To forecast an upcoming month, select **Upload newer prices** and choose a CSV with `date,zipcode,price`. Supply the same ZIP-level price measure used in training, with one positive dollar price per ZIP per month and at least four consecutive months for each ZIP you want to forecast. The app forecasts one month after the latest month in the file.
