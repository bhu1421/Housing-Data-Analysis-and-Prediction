import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import boto3, os
from pathlib import Path
from src.dashboard.scenario_view import render_scenario

# ============================
# Config
# ============================
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000/predict")
S3_BUCKET = os.getenv("S3_BUCKET", "house-price-421-bucket")
REGION = os.getenv("AWS_REGION", "ap-south-1")

def load_from_s3(key, local_path):
    """Download from S3 if not already cached locally."""
    local_path = Path(local_path)
    if not local_path.exists():
        os.makedirs(local_path.parent, exist_ok=True)
        st.info(f"📥 Downloading {key} from S3…")
        boto3.client("s3", region_name=REGION).download_file(S3_BUCKET, key, str(local_path))
    return str(local_path)

# ============================
# Data loading
# ============================
@st.cache_data
def load_data():
    holdout_path = load_from_s3(
        "processed/cleaning_holdout.csv",
        "data/processed/cleaning_holdout.csv",
    )
    holdout = pd.read_csv(holdout_path)
    disp = holdout[["date", "city_full", "zipcode", "price"]].rename(
        columns={"city_full": "region", "price": "actual_price"}
    )
    disp["zipcode"] = disp["zipcode"].astype("Int64").astype("string").str.zfill(5)
    disp["date"] = pd.to_datetime(disp["date"])
    disp["year"] = disp["date"].dt.year
    disp["month"] = disp["date"].dt.month
    return holdout, disp

dashboard_view = st.sidebar.radio("View", ["Scenario prediction", "Historical results"])
if dashboard_view == "Scenario prediction":
    holdout_df, disp_df = load_data()
    render_scenario(holdout_df, disp_df, API_URL)
    st.stop()

holdout_df, disp_df = load_data()

# ============================
# UI
# ============================
st.title("🏠 Housing Price Prediction — Holdout Explorer")

years = sorted(disp_df["year"].unique())
months = list(range(1, 13))
regions = ["All"] + sorted(disp_df["region"].dropna().unique())

col1, col2, col3 = st.columns(3)
with col1:
    year = st.selectbox("Select Year", years, index=0)
with col2:
    month = st.selectbox("Select Month", months, index=0)
with col3:
    region = st.selectbox("Select Region", regions, index=0)

if st.button("Show Predictions 🚀"):
    mask = disp_df["year"].eq(year)
    if region != "All":
        mask &= (disp_df["region"] == region)

    yearly_data = disp_df.loc[mask]

    if not yearly_data["month"].eq(month).any():
        st.warning("No data found for these filters.")
    else:
        st.write(f"📅 Running predictions for **{year}-{month:02d}** | Region: **{region}**")

        rows = holdout_df.loc[yearly_data.index].astype(object)
        payload = rows.where(rows.notna(), None).to_dict(orient="records")

        try:
            resp = requests.post(API_URL, json=payload, timeout=60)
            resp.raise_for_status()
            out = resp.json()
            if "error" in out:
                raise ValueError(out["error"])
            positions = out.get("row_positions", range(len(yearly_data)))
            yearly_data = yearly_data.iloc[list(positions)].assign(prediction=out["predictions"])
            view = yearly_data.loc[yearly_data["month"].eq(month)].sort_values("date", kind="stable")
            if view.empty:
                st.warning("No predictions returned for the selected month.")
                st.stop()

            # Metrics
            mae = (view["prediction"] - view["actual_price"]).abs().mean()
            rmse = ((view["prediction"] - view["actual_price"]) ** 2).mean() ** 0.5
            avg_pct_error = ((view["prediction"] - view["actual_price"]).abs() / view["actual_price"]).mean() * 100

            st.subheader("Predictions vs Actuals")
            st.dataframe(
                view[["date", "region", "zipcode", "actual_price", "prediction"]].reset_index(drop=True),
                use_container_width=True,
                column_config={"zipcode": "ZIP code"},
            )

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("MAE", f"{mae:,.0f}")
            with c2:
                st.metric("RMSE", f"{rmse:,.0f}")
            with c3:
                st.metric("Avg % Error", f"{avg_pct_error:.2f}%")

            # ============================
            # Yearly Trend Chart
            # ============================
            # Aggregate by month
            monthly_avg = yearly_data.groupby("month")[["actual_price", "prediction"]].mean().reset_index()

            # Highlight selected month
            monthly_avg["highlight"] = monthly_avg["month"].apply(lambda m: "Selected" if m == month else "Other")

            fig = px.line(
                monthly_avg,
                x="month",
                y=["actual_price", "prediction"],
                markers=True,
                labels={"value": "Price", "month": "Month"},
                title=f"Yearly Trend — {year}{'' if region=='All' else f' — {region}'}"
            )

            # Add highlight with background shading
            highlight_month = month
            fig.add_vrect(
                x0=highlight_month - 0.5,
                x1=highlight_month + 0.5,
                fillcolor="red",
                opacity=0.1,
                layer="below",
                line_width=0,
            )

            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"API call failed: {e}")
            st.exception(e)

else:
    st.info("Choose filters and click **Show Predictions** to compute.")
