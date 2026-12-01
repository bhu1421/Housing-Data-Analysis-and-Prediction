from joblib import load
import pandas as pd
import streamlit as st

from src.training_pipeline.forecast import (
    DEFAULT_FORECAST_MODEL,
    forecast_next_month,
    read_price_history,
)


def render_forecast(load_project_history):
    st.title("One-month price forecast")
    st.caption("Forecast the month after the latest observation in your data.")

    source = st.radio("Price history", ["Project history", "Upload newer prices"], horizontal=True)
    uploaded = None
    if source == "Upload newer prices":
        uploaded = st.file_uploader("Monthly ZIP prices", type="csv")
        st.caption("Use date, zipcode, and price columns with four consecutive months per ZIP.")
    else:
        st.caption("Project history ends in December 2023. It can be used to demonstrate a January 2024 forecast.")

    if not DEFAULT_FORECAST_MODEL.is_file():
        st.info("Train the forecast with python -m src.training_pipeline.forecast to enable this view.")
        return
    artifact = load(DEFAULT_FORECAST_MODEL)
    report = artifact["report"]

    with st.expander("Backtest results"):
        st.caption(
            f"{report['holdout_start']} to {report['holdout_end']} · "
            f"{report['holdout_rows']:,} ZIP-month forecasts"
        )
        scores = pd.DataFrame({
            "Method": [report["method"], "Last observed price baseline"],
            "MAE": [report["holdout_mae"], report["holdout_baseline_mae"]],
            "RMSE": [report["holdout_rmse"], report["holdout_baseline_rmse"]],
        })
        st.dataframe(scores, hide_index=True, column_config={
            "MAE": st.column_config.NumberColumn(format="$%.2f"),
            "RMSE": st.column_config.NumberColumn(format="$%.2f"),
        })

    waiting_for_upload = source == "Upload newer prices" and uploaded is None
    if not st.button("Generate forecasts", type="primary", disabled=waiting_for_upload):
        return

    try:
        history = read_price_history(uploaded) if uploaded is not None else load_project_history()
        results, skipped = forecast_next_month(history, artifact["model"])
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        return

    target_month = results["target_month"].iloc[0].strftime("%B %Y")
    observed_month = results["month"].iloc[0].strftime("%B %Y")
    st.subheader(f"{target_month} forecast")
    st.caption(f"{len(results):,} ZIP codes · Based on observed prices through {observed_month}")
    if skipped:
        st.info(f"Skipped {skipped:,} ZIP codes without four consecutive observations through {observed_month}.")
    st.dataframe(
        results[["zipcode", "last_price", "forecast_price"]],
        hide_index=True,
        column_config={
            "zipcode": "ZIP code",
            "last_price": st.column_config.NumberColumn("Last observed price", format="$%.2f"),
            "forecast_price": st.column_config.NumberColumn("Forecast price", format="$%.2f"),
        },
    )
