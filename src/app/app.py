import os
import json
import time
import requests
import pandas as pd

import dash
from dash import html, dcc, Input, Output, State, no_update

# -----------------------------
# Configuration
# -----------------------------
# Prefer a full URL if provided (e.g., https://adb-<id>.<region>.azuredatabricks.net/serving-endpoints/<name>/invocations)
SERVING_ENDPOINT_URL = os.getenv("SERVING_ENDPOINT_URL", "").strip()

# Or build from host + endpoint name:
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "").rstrip("/")
SERVING_ENDPOINT = os.getenv("SERVING_ENDPOINT", "").strip()

# Auth: support PAT or an app-injected bearer token in env
# (If running in Databricks Apps, configure env/secret mapping; locally, export DATABRICKS_TOKEN)
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "").strip()

# Payload style: one of {"inputs", "tf_serving", "dataframe_split"}
PAYLOAD_STYLE = os.getenv("PAYLOAD_STYLE", "inputs").strip().lower()

# Optional: top-level input key under "inputs" (defaults to "query")
INPUTS_KEY = os.getenv("INPUTS_KEY", "query").strip()

# -----------------------------
# Helpers
# -----------------------------
def _endpoint_url() -> str:
    if SERVING_ENDPOINT_URL:
        return SERVING_ENDPOINT_URL
    if DATABRICKS_HOST and SERVING_ENDPOINT:
        return f"{DATABRICKS_HOST}/serving-endpoints/{SERVING_ENDPOINT}/invocations"
    raise ValueError(
        "No endpoint configured. Set SERVING_ENDPOINT_URL or both DATABRICKS_HOST and SERVING_ENDPOINT."
    )

def _headers() -> dict:
    if not DATABRICKS_TOKEN:
        raise ValueError(
            "Missing DATABRICKS_TOKEN. Provide a PAT or configure the app to inject an access token."
        )
    return {
        "Authorization": f"Bearer {DATABRICKS_TOKEN}",
        "Content-Type": "application/json",
    }

def create_tf_serving_json(data):
    """
    TF-serving style payload. For dict-like inputs, make an inputs map {name: list(values)}.
    For list-like inputs, serialize to a list.
    """
    if isinstance(data, dict):
        return {"inputs": {k: (v if isinstance(v, list) else [v]) for k, v in data.items()}}
    # single string -> wrap in list
    if isinstance(data, str):
        return {"inputs": [data]}
    # fallback to list
    return {"inputs": list(data)}

def build_payload(user_text: str) -> dict:
    # Most pyfunc endpoints with a 'map' input expect a list of maps:
    # {"inputs": [ {"<field>": "<value>"} ]}
    key = os.getenv("INPUTS_KEY", "query")
    return {"inputs": [{key: user_text}]}

def score_model(user_text: str) -> dict:
    url = _endpoint_url()
    payload = build_payload(user_text)
    data_json = json.dumps(payload, allow_nan=True)

    resp = requests.post(url=url, headers=_headers(), data=data_json, timeout=90)
    if resp.status_code != 200:
        # surface detailed error back to UI
        raise RuntimeError(f"Request failed [{resp.status_code}]: {resp.text}")
    return resp.json()

# -----------------------------
# Dash UI
# -----------------------------
app = dash.Dash(__name__)
app.title = "Dash Chatbot (Databricks Model Serving)"

app.layout = html.Div(
    style={"maxWidth": "900px", "margin": "0 auto", "fontFamily": "Segoe UI, system-ui, Arial"},
    children=[
        html.H2("Get insights into Virgin Money technical mapping documents"),
        html.Div(
            "Type a question or prompt below. The app will send your input to the Databricks model serving endpoint."
        ),
        html.Div(
            style={"display": "flex", "gap": "8px", "marginTop": "12px"},
            children=[
                dcc.Textarea(
                    id="user-input",
                    placeholder="Ask me anything...",
                    style={"width": "100%", "height": "120px", "fontSize": "16px"},
                ),
                html.Div(
                    style={"display": "flex", "flexDirection": "column", "gap": "8px"},
                    children=[
                        html.Button("Send", id="send", n_clicks=0, style={"height": "48px"}),
                        html.Div(id="status", style={"fontSize": "12px", "color": "#666"}),
                    ],
                ),
            ],
        ),
        html.Hr(),
        html.H4("Response"),
        html.Pre(id="response", style={"whiteSpace": "pre-wrap", "overflowY": "auto", "maxHeight": "140vh", "fontSize": "14px"}),
        dcc.Store(id="history", data=[]),
        html.Div(
            style={"marginTop": "16px", "fontSize": "12px", "color": "#666"},
            children=[
                html.Div(f"Payload style: {PAYLOAD_STYLE}"),
                html.Div(f"Inputs key: {INPUTS_KEY}"),
            ],
        ),
    ],
)


from dash import callback, Output, Input, State

@callback(
    Output("response", "children"),
    Output("status", "children"),
    Input("send", "n_clicks"),
    State("user-input", "value"),
    prevent_initial_call=True,
)

def on_send(n_clicks, user_text):
    if not user_text or not user_text.strip():
        return no_update, "Please enter a prompt."
    started = time.time()
    started = time.time()
    try:
        result = score_model(user_text.strip())
        elapsed = time.time() - started
        #pretty = json.dumps(result, indent=2, ensure_ascii=False)
        #return pretty, f"OK • {elapsed:.2f}s"

        try:
            text = result["predictions"][0]["result"]
        except Exception:
            text = ""   # fallback so Dash does not crash
        return text, f"OK • {elapsed:.2f}s"    

    except Exception as e:
        return f"Error:\n{e}", "Failed"


server = app.server  # For WSGI compatibility

if __name__ == "__main__":
    # Helpful defaults for local dev: set env before running
    # export DATABRICKS_HOST="https://adb-<id>.<region>.azuredatabricks.net"
    # export SERVING_ENDPOINT="<name>" or SERVING_ENDPOINT_URL="<full-url>"
    # export DATABRICKS_TOKEN="<your PAT>"
    app.run_server(host="0.0.0.0", port=int(os.getenv("PORT", "8080")), debug=True)