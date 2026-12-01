from calendar import month_name, monthrange
from datetime import date
from math import isfinite

import pandas as pd
import requests
import streamlit as st


MARKET_INPUTS = {
    "median_list_price": "Median listing price ($)",
    "Median Home Value": "Median home value ($)",
    "median_ppsf": "Median sale price per sq. ft. ($)",
    "median_list_ppsf": "Median listing price per sq. ft. ($)",
    "inventory": "Homes available",
    "median_dom": "Median days on market",
}

ADDITIONAL_INPUTS = {
    "homes_sold": "Homes sold",
    "pending_sales": "Pending sales",
    "new_listings": "New listings",
    "avg_sale_to_list": "Average sale-to-list ratio",
    "sold_above_list": "Share sold above list price",
    "off_market_in_two_weeks": "Share off market within two weeks",
    "Median Rent": "Median rent ($)",
    "Per Capita Income": "Per capita income ($)",
}


def render_inputs(row, labels):
    columns = st.columns(2)
    values = {}
    for index, (feature, label) in enumerate(labels.items()):
        value = row[feature]
        values[feature] = columns[index % 2].number_input(
            label,
            min_value=0.0,
            max_value=19_000_000.0 if feature == "median_list_price" else None,
            value=None if value is None else float(value),
            format="%.4f" if feature in (
                "avg_sale_to_list", "sold_above_list", "off_market_in_two_weeks"
            ) else "%.2f",
        )
    return values


def render_scenario(holdout, locations, api_url):
    st.title("Housing price prediction")
    st.write("Choose a month and ZIP code, then enter the market conditions you want to model.")

    today = date.today()
    first_year = int(locations["date"].min().year)
    year_column, month_column, zip_column = st.columns(3)
    year = year_column.number_input(
        "Year",
        min_value=first_year,
        max_value=pd.Timestamp.max.year - 1,
        value=max(2022, first_year),
        step=1,
    )
    month = month_column.selectbox(
        "Month", range(1, 13), index=today.month - 1, format_func=lambda number: month_name[number]
    )
    month_end = pd.Timestamp(year, month, monthrange(year, month)[1])
    available = locations.loc[locations["date"].le(month_end)]
    zipcodes = sorted(available["zipcode"].dropna().unique())
    if not zipcodes:
        st.info("Choose a month with available ZIP-level data.")
        return

    zipcode = zip_column.selectbox("ZIP code", zipcodes)
    baseline_index = available.loc[available["zipcode"].eq(zipcode), "date"].idxmax()
    baseline_date = locations.at[baseline_index, "date"]
    region = locations.at[baseline_index, "region"]
    st.caption(f"{region} · Defaults from {baseline_date:%B %Y} · Other ZIP inputs use this record")

    baseline = holdout.loc[baseline_index].drop(labels=["price", "median_sale_price"], errors="ignore")
    baseline = baseline.astype(object)
    row = baseline.where(baseline.notna(), None).to_dict()

    with st.form(f"scenario_{zipcode}_{month_end:%Y%m}"):
        market = render_inputs(row, MARKET_INPUTS)
        with st.expander("More inputs"):
            st.caption("For ratios and shares, enter 0.25 for 25%.")
            market.update(render_inputs(row, ADDITIONAL_INPUTS))
        submitted = st.form_submit_button("Predict price", type="primary")

    if not submitted:
        return

    row.update(market, date=month_end.date().isoformat())
    try:
        response = requests.post(api_url, json=[row], timeout=60)
        response.raise_for_status()
        predictions = response.json()["predictions"]
        if len(predictions) != 1 or not isfinite(predictions[0]):
            st.error("The model did not return a price for these inputs.")
            return
    except (requests.RequestException, KeyError, TypeError, ValueError):
        st.error("Could not get a prediction. Check that the FastAPI service is running and try again.")
        return

    st.metric(f"Estimated price · {month_end:%B %Y} · ZIP {zipcode}", f"${predictions[0]:,.0f}")
    st.caption("This estimate depends on the values entered for the selected month.")
