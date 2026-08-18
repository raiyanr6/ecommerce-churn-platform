"""
databricks_client.py

Handles all communication with the Databricks Model Serving endpoint.
Reads credentials from st.secrets (Streamlit) with a fallback to
environment variables, so the same code works locally, on Streamlit
Community Cloud, and in a Docker/CI environment.

Never hardcode DATABRICKS_TOKEN or the endpoint URL in this file.
"""

import os
from typing import Dict, Optional, Tuple

import requests
import streamlit as st

REQUEST_TIMEOUT_SECONDS = 60


def _get_credential(key: str) -> Optional[str]:
    """Check st.secrets first, then environment variables."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        # st.secrets raises if no secrets.toml exists at all — that's fine,
        # fall through to environment variables.
        pass
    return os.environ.get(key)


def get_credentials() -> Tuple[Optional[str], Optional[str]]:
    """Returns (endpoint_url, token). Either may be None if missing."""
    endpoint_url = _get_credential("DATABRICKS_ENDPOINT_URL")
    token = _get_credential("DATABRICKS_TOKEN")
    return endpoint_url, token


def predict_churn(feature_row: Dict[str, float]) -> Tuple[Optional[dict], Optional[str]]:
    """
    Sends a single-row prediction request to the Databricks serving
    endpoint.

    Returns (response_json, error_message). Exactly one will be non-None.
    Never raises — all failure modes are converted into a friendly
    error string so app.py can display it with st.error().
    """
    endpoint_url, token = get_credentials()

    if not endpoint_url or not token:
        return None, (
            "Databricks credentials are not configured. Set "
            "DATABRICKS_ENDPOINT_URL and DATABRICKS_TOKEN in "
            ".streamlit/secrets.toml or as environment variables."
        )

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {"dataframe_records": [feature_row]}

    try:
        response = requests.post(
            endpoint_url,
            headers=headers,
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.exceptions.Timeout:
        return None, "The model endpoint took too long to respond. Please try again."
    except requests.exceptions.ConnectionError:
        return None, "Unable to connect to the Databricks model endpoint. Please try again."
    except requests.exceptions.RequestException:
        return None, "An unexpected network error occurred while contacting the model endpoint."

    if response.status_code == 401 or response.status_code == 403:
        return None, "Authentication with the Databricks endpoint failed. Check your token."
    if response.status_code == 404:
        return None, "The model serving endpoint URL could not be found. Check the URL."
    if response.status_code == 429:
        return None, "The model endpoint is rate-limiting requests. Please wait and try again."
    if response.status_code >= 500:
        return None, "The Databricks model endpoint is currently unavailable. Please try again shortly."
    if response.status_code >= 400:
        return None, f"The model endpoint rejected the request (status {response.status_code})."

    try:
        result = response.json()
    except ValueError:
        return None, "The model endpoint returned a response that wasn't valid JSON."

    return result, None


def parse_prediction(result: dict) -> Tuple[Optional[int], Optional[float]]:
    """
    Extracts (predicted_class, churn_probability) from a Model Serving
    response. Handles the shape differences between:
      - a plain sklearn pyfunc model:      {"predictions": [0]}
      - a custom pyfunc returning columns: {"predictions": [{"prediction": 0, "churn_probability": 0.12}]}

    churn_probability will be None if the deployed model doesn't return it
    (see README.md for how to add it to the serving response).
    """
    if "predictions" not in result:
        raise ValueError(f"Unexpected response shape, no 'predictions' key: {result}")

    predictions = result["predictions"]
    if not predictions:
        raise ValueError("Model endpoint returned an empty predictions list.")

    first = predictions[0]

    # Case 1: plain class prediction, e.g. 0 or 1
    if isinstance(first, (int, float)):
        return int(first), None

    # Case 2: dict with class + probability
    if isinstance(first, dict):
        pred = first.get("prediction")
        proba = first.get("churn_probability")
        return (int(pred) if pred is not None else None, proba)

    raise ValueError(f"Unrecognized prediction entry format: {first}")