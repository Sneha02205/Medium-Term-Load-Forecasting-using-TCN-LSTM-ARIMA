import os
from datetime import date
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Time series models
from pmdarima import auto_arima
from statsmodels.tsa.statespace.sarimax import SARIMAX

# TensorFlow models
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten, InputLayer
from tensorflow.keras.callbacks import EarlyStopping


# -----------------------------
# Data loading and preprocessing
# -----------------------------
@st.cache_data(show_spinner=False)
def load_data(base_dir: str) -> pd.DataFrame:
    data_path = os.path.join(base_dir, "Data", "building-electrical-energy-daily-use-ubcv-2019-2021.csv")
    temp_path = os.path.join(base_dir, "Data", "Temperature.csv")
    if not os.path.exists(data_path):
        st.error("Energy data not found at Data/building-electrical-energy-daily-use-ubcv-2019-2021.csv")
        st.stop()

    df = pd.read_csv(data_path)
    # Fill NaNs column-wise
    for c in df.columns[1:]:
        df[c] = df[c].fillna(df[c].mean())
    # Total energy
    df["TotalEnergy"] = df[df.columns[1:]].sum(axis=1)
    # Keep only Date and TotalEnergy initially
    df = df[["Date", "TotalEnergy"]].copy()

    # Parse date
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    # Calendar features
    df["Day"] = df["Date"].dt.dayofweek.astype(int)
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Month"] = df["Date"].dt.month.astype(int)
    df["Year"] = df["Date"].dt.year.astype(int)

    # Simple US holiday flag (fixed dates only, quick demo)
    def is_holiday(d: pd.Timestamp):
        md = (d.month, d.day)
        fixed = {(1,1),(7,4),(12,25)}
        return 1 if md in fixed else 0
    df["Holiday"] = df["Date"].apply(is_holiday).astype(int)

    # Optional temperature merge
    if os.path.exists(temp_path):
        try:
            tdf = pd.read_csv(temp_path)
            # Try common column names
            date_col = "Date" if "Date" in tdf.columns else tdf.columns[0]
            val_col = "Temperature" if "Temperature" in tdf.columns else tdf.columns[-1]
            tdf[date_col] = pd.to_datetime(tdf[date_col], errors="coerce")
            tdf = tdf.dropna(subset=[date_col])[[date_col, val_col]].rename(columns={date_col: "Date", val_col: "Temperature"})
            # Aggregate per day if needed
            tdf = tdf.groupby("Date", as_index=False).mean()
            df = df.merge(tdf, on="Date", how="left")
        except Exception:
            df["Temperature"] = np.nan
    else:
        df["Temperature"] = np.nan
    # Fill temperature by forward/backward fill for continuity
    df["Temperature"] = df["Temperature"].interpolate(limit_direction="both")
    return df


def build_sequences(series: np.ndarray, feats: np.ndarray, window: int, horizon: int):
    X, Xf, y = [], [], []
    for i in range(len(series) - window - horizon + 1):
        X.append(series[i:i+window])
        Xf.append(feats[i:i+window, :])
        y.append(series[i+window:i+window+horizon])
    X = np.array(X).reshape(-1, window, 1)
    Xf = np.array(Xf)
    y = np.array(y)
    return X, Xf, y


def train_lstm(X: np.ndarray, Xf: np.ndarray, y: np.ndarray, epochs: int = 8):
    # Concatenate features along channels
    X_in = np.concatenate([X, Xf], axis=2)
    model = Sequential([
        InputLayer(input_shape=(X_in.shape[1], X_in.shape[2])),
        LSTM(32, return_sequences=False),
        Dense(y.shape[1], activation="linear")
    ])
    model.compile(optimizer="adam", loss="mse")
    cb = EarlyStopping(monitor="loss", patience=2, restore_best_weights=True, min_delta=1e-3)
    model.fit(X_in, y, epochs=epochs, batch_size=32, verbose=0, callbacks=[cb])
    return model


def train_tcn_like(X: np.ndarray, Xf: np.ndarray, y: np.ndarray, epochs: int = 8):
    # Concatenate features along channels
    X_in = np.concatenate([X, Xf], axis=2)
    model = Sequential([
        InputLayer(input_shape=(X_in.shape[1], X_in.shape[2])),
        Conv1D(filters=16, kernel_size=2, padding="causal", activation="relu"),
        Conv1D(filters=16, kernel_size=2, padding="same", activation="relu"),
        MaxPooling1D(pool_size=2, padding="same"),
        Flatten(),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(y.shape[1], activation="linear")
    ])
    model.compile(optimizer="adam", loss="mse")
    cb = EarlyStopping(monitor="loss", patience=2, restore_best_weights=True, min_delta=1e-3)
    model.fit(X_in, y, epochs=epochs, batch_size=32, verbose=0, callbacks=[cb])
    return model


def arima_fit(series: pd.Series):
    # Auto ARIMA to find (p,d,q); then fit SARIMAX for forecasting
    step = auto_arima(series, seasonal=False, suppress_warnings=True, error_action="ignore")
    order = step.order
    model = SARIMAX(series, order=order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    return res


def metrics_table(y_true: np.ndarray, pred_dict: dict) -> pd.DataFrame:
    rows = []
    for name, y_pred in pred_dict.items():
        # Align lengths and drop any NaN/Inf values before computing metrics
        y_true_arr = np.asarray(y_true, dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)
        n = min(len(y_true_arr), len(y_pred_arr))
        if n == 0:
            continue
        y_true_arr = y_true_arr[:n]
        y_pred_arr = y_pred_arr[:n]
        mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
        if mask.sum() < 2:
            continue
        yt = y_true_arr[mask]
        yp = y_pred_arr[mask]
        rmse = np.sqrt(mean_squared_error(yt, yp))
        mae = mean_absolute_error(yt, yp)
        mse = mean_squared_error(yt, yp)
        rows.append({"Model": name, "RMSE": rmse, "MAE": mae, "MSE": mse})
    if not rows:
        return pd.DataFrame(columns=["Model", "RMSE", "MAE", "MSE"])
    return pd.DataFrame(rows).sort_values("RMSE")


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Load Forecasting Dashboard", layout="wide")
st.title("⚡ Medium-Term Load Forecasting Dashboard")
st.caption("ARIMA vs LSTM vs TCN on UBC daily energy data (2019–2021)")

base_dir = os.path.dirname(__file__)
df = load_data(base_dir)

min_date = df["Date"].min()
max_date = df["Date"].max()
ui_max_date = pd.to_datetime(date(2025, 12, 31))

with st.sidebar:
    st.header("Controls")
    date_range = st.date_input(
        "Select historical range",
        value=(min_date.date(), min(max_date.date(), ui_max_date.date())),
        min_value=min_date.date(),
        max_value=ui_max_date.date()
    )
    forecast_mode = st.radio("Forecast mode", ["Next N days", "Until date"], index=0)
    if forecast_mode == "Next N days":
        horizon_input = st.number_input("Forecast horizon (days)", min_value=1, max_value=1095, value=30, step=1)
        target_until = None
    else:
        # Allow selecting a target date up to end of 2025
        default_target = date(2025, 12, 31)
        target_min = (max_date + pd.Timedelta(days=1)).date()
        target_until = st.date_input("Forecast until date", value=default_target, min_value=target_min, max_value=default_target)
        horizon_input = None
    window = st.slider("Input window (days)", min_value=7, max_value=28, value=14, step=7)
    train_epochs = st.slider("NN epochs", min_value=4, max_value=20, value=8, step=2)
    go_btn = st.button("Predict", type="primary")


def plot_actual_pred(df_range: pd.DataFrame, y_pred: pd.Series, title: str):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_range["Date"], y=df_range["TotalEnergy"], name="Actual", mode="lines", line=dict(color="black")))
    fig.add_trace(go.Scatter(x=df_range["Date"], y=y_pred, name="Predicted", mode="lines"))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Energy (kWh)")
    return fig


if go_btn:
    # Filter range
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    df_range = df[(df["Date"] >= start_d) & (df["Date"] <= end_d)].copy()
    if len(df_range) < window + 2:
        st.warning("Selected range is too short. Increase range or reduce window.")
        st.stop()

    # Feature matrix
    feat_cols = ["Day", "WeekOfYear", "Month", "Holiday", "Temperature"]
    series = df_range["TotalEnergy"].values.astype(np.float32)
    feats = df_range[feat_cols].values.astype(np.float32)

    # Scale features and target for NN models (keep target scaler for inverse transform)
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(series.reshape(-1, 1)).ravel()
    scaler_x = StandardScaler()
    feats_scaled = scaler_x.fit_transform(feats)

    # Build supervised sequences for 1-step ahead for in-range evaluation
    X, Xf, y1 = build_sequences(y_scaled, feats_scaled, window=window, horizon=1)
    if len(X) < 10:
        st.warning("Not enough samples in the selected range for training/validation. Increase range or reduce window.")
        st.stop()
    # Train/validation split within the selected range
    split = int(0.8 * len(X))
    if split >= len(X):
        split = max(1, len(X) - 1)
    X_tr, Xf_tr, y_tr = X[:split], Xf[:split], y1[:split, :].reshape(-1, 1)
    X_va, Xf_va, y_va = X[split:], Xf[split:], y1[split:, :].reshape(-1, 1)

    # Train NN models
    lstm_model = train_lstm(X_tr, Xf_tr, y_tr, epochs=train_epochs)
    tcn_model = train_tcn_like(X_tr, Xf_tr, y_tr, epochs=train_epochs)

    # Validation predictions (inverse scale)
    lstm_pred_va = lstm_model.predict(np.concatenate([X_va, Xf_va], axis=2), verbose=0).ravel()
    tcn_pred_va = tcn_model.predict(np.concatenate([X_va, Xf_va], axis=2), verbose=0).ravel()
    lstm_pred_va = scaler_y.inverse_transform(lstm_pred_va.reshape(-1, 1)).ravel()
    tcn_pred_va = scaler_y.inverse_transform(tcn_pred_va.reshape(-1, 1)).ravel()
    y_true_va = scaler_y.inverse_transform(y_va).ravel()

    # ARIMA on actual (non-scaled) series within range, use training portion only
    arima_series_tr = pd.Series(series[: split + window])
    arima_res = arima_fit(arima_series_tr)
    # Generate dynamic 1-step predictions over validation span
    start_idx = split + window
    end_idx = len(series) - 1
    arima_pred_va = arima_res.get_prediction(start=start_idx, end=end_idx).predicted_mean.values

    # Align validation dates
    va_dates = df_range["Date"].values[window + split :]
    df_va = pd.DataFrame({
        "Date": va_dates,
        "Actual": y_true_va,
        "ARIMA": arima_pred_va[: len(va_dates)],
        "LSTM": lstm_pred_va[: len(va_dates)],
        "TCN": tcn_pred_va[: len(va_dates)],
    })

    # Plot Actual vs Predicted (use best model by RMSE for the view)
    table = metrics_table(df_va["Actual"].values, {
        "ARIMA": df_va["ARIMA"].values,
        "LSTM": df_va["LSTM"].values,
        "TCN": df_va["TCN"].values,
    })
    best_model_name = table.iloc[0]["Model"]
    st.subheader("Actual vs Predicted (validation in selected range)")
    fig_ap = go.Figure()
    fig_ap.add_trace(go.Scatter(x=df_va["Date"], y=df_va["Actual"], name="Actual", line=dict(color="black")))
    fig_ap.add_trace(go.Scatter(x=df_va["Date"], y=df_va[best_model_name], name=f"Predicted ({best_model_name})"))
    fig_ap.update_layout(xaxis_title="Date", yaxis_title="Energy (kWh)")
    st.plotly_chart(fig_ap, use_container_width=True)

    # Determine forecast horizon (days)
    last_hist_date = df_range["Date"].iloc[-1]
    if forecast_mode == "Until date":
        horizon_days = max(1, (pd.to_datetime(target_until) - last_hist_date).days)
    else:
        horizon_days = int(horizon_input)

    # Forecast next horizon days using each model
    st.subheader(f"Forecast for next {horizon_days} day(s)" if forecast_mode == "Next N days" else f"Forecast until {pd.to_datetime(target_until).date()}")
    last_idx = len(series)
    future_dates = pd.date_range(last_hist_date + pd.Timedelta(days=1), periods=horizon_days)

    # Build last window for NN models
    last_window_y = y_scaled[-window:]
    last_window_f = feats_scaled[-window:, :]

    def nn_multi_step(model):
        y_hist = last_window_y.copy()
        f_hist = last_window_f.copy()
        preds = []
        for _ in range(horizon_days):
            x_in = y_hist.reshape(1, window, 1)
            xf_in = f_hist.reshape(1, window, f_hist.shape[1])
            y_hat = model.predict(np.concatenate([x_in, xf_in], axis=2), verbose=0).ravel()[0]
            preds.append(y_hat)
            # Roll window: append predicted y, repeat last-known features (simple hold)
            y_hist = np.concatenate([y_hist[1:], [y_hat]])
            f_hist = np.concatenate([f_hist[1:], [f_hist[-1]]])
        arr = np.array(preds, dtype=float)
        # Replace any NaNs/Infs in NN predictions with the last known actual value
        arr = np.where(np.isfinite(arr), arr, y_scaled[-1])
        return scaler_y.inverse_transform(arr.reshape(-1, 1)).ravel()

    lstm_future = nn_multi_step(lstm_model)
    tcn_future = nn_multi_step(tcn_model)

    # ARIMA future forecast
    arima_res_full = arima_fit(pd.Series(series))
    arima_future = arima_res_full.get_forecast(steps=horizon_days).predicted_mean.values
    arima_future = np.asarray(arima_future, dtype=float)
    if not np.isfinite(arima_future).any():
        arima_future[:] = series[-1]
    else:
        arima_future = np.where(np.isfinite(arima_future), arima_future, series[-1])

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=df_range["Date"], y=series, name="History", line=dict(color="#888")))
    fig_fc.add_trace(go.Scatter(x=future_dates, y=arima_future, name="ARIMA", line=dict(color="red")))
    fig_fc.add_trace(go.Scatter(x=future_dates, y=lstm_future, name="LSTM", line=dict(color="blue")))
    fig_fc.add_trace(go.Scatter(x=future_dates, y=tcn_future, name="TCN", line=dict(color="green")))
    fig_fc.update_layout(xaxis_title="Date", yaxis_title="Energy (kWh)")
    st.plotly_chart(fig_fc, use_container_width=True)

    # Numeric forecast comparison for the horizon
    st.subheader("Forecast values (per day)")
    df_future = pd.DataFrame({
        "Date": future_dates,
        "ARIMA": arima_future,
        "LSTM": lstm_future,
        "TCN": tcn_future,
    })
    st.dataframe(df_future, use_container_width=True)

    # Total energy forecast over the horizon for each model
    st.subheader("Total forecast over horizon")
    total_arima = float(np.nansum(df_future["ARIMA"].values))
    total_lstm = float(np.nansum(df_future["LSTM"].values))
    total_tcn = float(np.nansum(df_future["TCN"].values))
    c1, c2, c3 = st.columns(3)
    c1.metric("Total ARIMA", f"{total_arima:,.0f} kWh")
    c2.metric("Total LSTM", f"{total_lstm:,.0f} kWh")
    c3.metric("Total TCN", f"{total_tcn:,.0f} kWh")

    # Model comparison chart (validation period)
    st.subheader("Model Comparison (validation)")
    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Scatter(x=df_va["Date"], y=df_va["Actual"], name="Actual", line=dict(color="black")))
    fig_cmp.add_trace(go.Scatter(x=df_va["Date"], y=df_va["ARIMA"], name="ARIMA", line=dict(color="red")))
    fig_cmp.add_trace(go.Scatter(x=df_va["Date"], y=df_va["LSTM"], name="LSTM", line=dict(color="blue")))
    fig_cmp.add_trace(go.Scatter(x=df_va["Date"], y=df_va["TCN"], name="TCN", line=dict(color="green")))
    fig_cmp.update_layout(xaxis_title="Date", yaxis_title="Energy (kWh)")
    st.plotly_chart(fig_cmp, use_container_width=True)

    # Error metric dashboard
    st.subheader("Error Metrics (validation)")
    st.dataframe(table.reset_index(drop=True), use_container_width=True)
else:
    st.info("Select a date range and click Predict to run the models and view the dashboard.")
