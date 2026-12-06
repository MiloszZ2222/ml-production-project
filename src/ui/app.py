"""
Streamlit demo using the existing FastAPI /predict endpoint.
Run from the repository root with: python -m streamlit run src/ui/app.py
"""

import json
import os
from pathlib import Path

import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_PATH = PROJECT_ROOT / "example_house.json"
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def load_example() -> dict:
    """Return a fresh copy of the complete, valid 79-feature example."""
    with EXAMPLE_PATH.open(encoding="utf-8") as file:
        return json.load(file)


st.set_page_config(
    page_title="House Price Predictor", page_icon="🏠", layout="centered"
)
st.title("🏠 House Price Predictor")
st.write(
    "Explore a house-price prediction model trained on the historical Ames Housing dataset. "
    "Change selected properties and request a prediction from the existing FastAPI backend."
)
st.caption(
    "Demo only: predicted prices are in USD and reflect historical Ames, Iowa housing data "
    "(sales from 2006–2010), not current market valuations."
)

example = load_example()

with st.form("house_form"):
    st.subheader("House characteristics")
    col1, col2 = st.columns(2)
    with col1:
        quality = st.slider(
            "Overall quality (1–10)", 1, 10, value=example["OverallQual"]
        )
        living_area = st.number_input(
            "Above-ground living area (sq ft)",
            min_value=1,
            max_value=5000,
            value=example["GrLivArea"],
            step=50,
        )
        built = st.number_input(
            "Year built",
            min_value=1800,
            max_value=2030,
            value=example["YearBuilt"],
            step=1,
        )
        bathrooms = st.number_input(
            "Full bathrooms",
            min_value=0,
            max_value=10,
            value=example["FullBath"],
            step=1,
        )
    with col2:
        condition = st.slider(
            "Overall condition (1–10)", 1, 10, value=example["OverallCond"]
        )
        lot_area = st.number_input(
            "Lot area (sq ft)",
            min_value=1,
            max_value=100_000,
            value=example["LotArea"],
            step=100,
        )
        garage_cars = st.number_input(
            "Garage capacity (cars)",
            min_value=0,
            max_value=10,
            value=example["GarageCars"],
            step=1,
        )

    submitted = st.form_submit_button(
        "Predict price", type="primary", use_container_width=True
    )

# The endpoint requires all 79 features: keep the remaining values from the fixture.
payload = dict(example)
payload.update(
    OverallQual=quality,
    OverallCond=condition,
    GrLivArea=int(living_area),
    YearBuilt=int(built),
    FullBath=int(bathrooms),
    LotArea=int(lot_area),
    GarageCars=int(garage_cars),
)

st.info(
    "Only seven features are editable in this demo. All other features retain "
    "their values from example_house.json. Changing a single feature may create "
    "a combination that is less realistic than the original example."
)

if submitted:
    try:
        with st.spinner("Requesting prediction from FastAPI..."):
            response = requests.post(
                f"{API_BASE_URL}/predict", json=payload, timeout=30
            )
            response.raise_for_status()
            price = float(response.json()["predicted_price"])
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to FastAPI. Start the API server on port 8000 first.")
    except requests.exceptions.Timeout:
        st.error("FastAPI did not respond within 30 seconds. Check its terminal logs.")
    except requests.exceptions.HTTPError as error:
        st.error(f"API returned HTTP {error.response.status_code}.")
        try:
            st.json(error.response.json())
        except ValueError:
            st.text(error.response.text)
    except (ValueError, KeyError, TypeError):
        st.error("The API returned an unexpected prediction response.")
    else:
        st.success("Prediction completed.")
        st.metric("Estimated sale price", f"${price:,.0f}")

with st.expander("Show the complete JSON request (79 features)"):
    st.json(payload)

st.caption(f"Backend: {API_BASE_URL}/predict")
