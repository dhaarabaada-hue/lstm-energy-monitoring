import io
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Energy & Universal Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme / helpers ----------
NAVY = "#10233F"
BLUE = "#2878D0"
TEAL = "#16A6A1"

st.markdown("""
<style>
    .stApp { background: #F5F7FB; }
    section[data-testid="stSidebar"] { background: #10233F; }
    section[data-testid="stSidebar"] * { color: #F5F7FB; }
    .hero { background: linear-gradient(115deg,#10233F,#1C4772);
            padding: 1.35rem 1.6rem; border-radius: 16px; color: white;
            margin-bottom: 1rem; }
    .hero h1 { color: white; margin: 0; font-size: 1.8rem; }
    .hero p { color: #D8E7F7; margin: .35rem 0 0 0; }
    div[data-testid="stMetric"] { background: white; padding: 14px;
        border: 1px solid #E5EAF2; border-radius: 12px; }
    .section-note { color: #66758A; font-size: .9rem; }
</style>
""", unsafe_allow_html=True)

def read_uploaded_file(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        # Try common encodings and delimiter inference.
        raw = file.getvalue()
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
            except Exception:
                continue
        raise ValueError("Could not read this CSV. Check its delimiter and encoding.")
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    raise ValueError("Unsupported file type. Upload CSV or Excel.")

def normalize_columns(df):
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out

def detect_datetime_columns(df):
    found = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            found.append(col)
        elif df[col].dtype == "object":
            sample = df[col].dropna().astype(str).head(150)
            if len(sample) >= 3:
                parsed = pd.to_datetime(sample, errors="coerce")
                if parsed.notna().mean() >= 0.8:
                    found.append(col)
    return found

def energy_candidates(df):
    terms = ("energy", "consumption", "kwh", "kw", "power", "watt",
             "electricity", "load", "voltage", "current", "usage")
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    return [c for c in numeric if any(t in str(c).lower() for t in terms)]

def safe_numeric_summary(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return None
    return {
        "count": int(s.count()),
        "mean": float(s.mean()),
        "min": float(s.min()),
        "max": float(s.max()),
        "sum": float(s.sum()),
        "std": float(s.std()) if len(s) > 1 else 0.0,
    }

def prepare_time_series(df, date_col, value_col, freq):
    temp = df[[date_col, value_col]].copy()
    temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
    temp[value_col] = pd.to_numeric(temp[value_col], errors="coerce")
    temp = temp.dropna().sort_values(date_col)
    if temp.empty:
        return pd.Series(dtype=float)
    series = temp.groupby(date_col)[value_col].mean().sort_index()
    if freq != "Keep original intervals":
        series = series.resample(freq).mean()
        series = series.interpolate(limit_direction="both")
    return series.dropna()

def forecast_arima(series, steps):
    from statsmodels.tsa.arima.model import ARIMA
    # A small, robust baseline order; avoid seasonal assumptions.
    model = ARIMA(series.astype(float), order=(1, 1, 1))
    fitted = model.fit()
    pred = fitted.get_forecast(steps=steps)
    idx = pd.date_range(
        start=series.index[-1],
        periods=steps + 1,
        freq=pd.infer_freq(series.index) or "D"
    )[1:]
    result = pd.DataFrame({
        "Date": idx,
        "Forecast": np.asarray(pred.predicted_mean),
        "Lower": np.asarray(pred.conf_int().iloc[:, 0]),
        "Upper": np.asarray(pred.conf_int().iloc[:, 1]),
    })
    return result, fitted

def forecast_prophet(series, steps, freq):
    from prophet import Prophet
    train = pd.DataFrame({"ds": series.index, "y": series.values})
    model = Prophet()
    model.fit(train)
    future = model.make_future_dataframe(periods=steps, freq=freq)
    fc = model.predict(future).tail(steps)
    return pd.DataFrame({
        "Date": fc["ds"].values,
        "Forecast": fc["yhat"].values,
        "Lower": fc["yhat_lower"].values,
        "Upper": fc["yhat_upper"].values,
    }), model

def forecast_recurrent(series, steps, cell="LSTM", window=12, epochs=20):
    # TensorFlow is an optional dependency because it is large.
    from sklearn.preprocessing import MinMaxScaler
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, LSTM, GRU
    values = series.values.astype("float32").reshape(-1, 1)
    if len(values) <= window + 5:
        raise ValueError(f"At least {window + 6} observations are recommended for {cell}.")
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)
    X, y = [], []
    for i in range(window, len(scaled)):
        X.append(scaled[i-window:i, 0])
        y.append(scaled[i, 0])
    X = np.array(X).reshape(-1, window, 1)
    y = np.array(y)
    layer = LSTM if cell == "LSTM" else GRU
    model = Sequential([layer(32, input_shape=(window, 1)), Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=epochs, batch_size=16, verbose=0)
    current = scaled[-window:].flatten().tolist()
    forecasts = []
    for _ in range(steps):
        x = np.array(current[-window:]).reshape(1, window, 1)
        next_value = float(model.predict(x, verbose=0)[0, 0])
        forecasts.append(next_value)
        current.append(next_value)
    predicted = scaler.inverse_transform(np.array(forecasts).reshape(-1, 1)).flatten()
    inferred = pd.infer_freq(series.index)
    if inferred is None:
        inferred = "D"
    dates = pd.date_range(series.index[-1], periods=steps+1, freq=inferred)[1:]
    return pd.DataFrame({"Date": dates, "Forecast": predicted}), model

# ---------- Sidebar ----------
st.sidebar.markdown("## ⚡ ENERGY ANALYTICS")
st.sidebar.caption("Universal monitoring & prediction platform")
page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard Overview", "Explore Dataset", "Energy Analysis", "AI Prediction", "About"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Upload a dataset to begin")
uploaded = st.sidebar.file_uploader(
    "Choose CSV / Excel",
    type=["csv", "xlsx", "xls"],
    key="dataset_upload",
)

if uploaded is None:
    st.markdown("""
    <div class="hero">
      <h1>Energy Monitoring & Universal Analytics</h1>
      <p>Upload a dataset to explore data, monitor energy usage and generate forecasts.</p>
    </div>
    """, unsafe_allow_html=True)
    st.info("Start by uploading a CSV or Excel file from the sidebar.")
    st.subheader("What this dashboard can do")
    c1, c2, c3 = st.columns(3)
    c1.markdown("### 📁 Universal upload\nCSV and Excel datasets from different domains.")
    c2.markdown("### 📊 Automatic analytics\nData profile, KPIs, charts, filters and correlations.")
    c3.markdown("### 🔮 Energy forecasting\nTime-series forecasting when date and numeric usage columns are available.")
    st.stop()

try:
    df = normalize_columns(read_uploaded_file(uploaded))
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()

if df.empty:
    st.error("The uploaded dataset has no rows.")
    st.stop()

date_cols = detect_datetime_columns(df)
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
energy_cols = energy_candidates(df)

st.sidebar.success(f"Loaded: {uploaded.name}")
st.sidebar.caption(f"{len(df):,} rows · {len(df.columns)} columns")

# ---------- Header ----------
st.markdown(f"""
<div class="hero">
  <h1>Energy Monitoring & Universal Analytics</h1>
  <p>Dataset: {uploaded.name} &nbsp; | &nbsp; Interactive analysis workspace</p>
</div>
""", unsafe_allow_html=True)

# ---------- Pages ----------
if page == "Dashboard Overview":
    st.subheader("Dashboard Overview")
    a, b, c, d = st.columns(4)
    a.metric("Total Records", f"{len(df):,}")
    b.metric("Total Columns", f"{len(df.columns):,}")
    c.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")
    d.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

    left, right = st.columns([1.4, 1])
    with left:
        st.markdown("#### Dataset preview")
        st.dataframe(df.head(12), use_container_width=True)
    with right:
        st.markdown("#### Data types")
        type_counts = df.dtypes.astype(str).value_counts().reset_index()
        type_counts.columns = ["Data type", "Columns"]
        fig = px.pie(type_counts, names="Data type", values="Columns", hole=.48)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Automatic column detection")
    x, y, z = st.columns(3)
    x.write("**Date/time columns**")
    x.write(date_cols or "None detected")
    y.write("**Numeric columns**")
    y.write(numeric_cols or "None detected")
    z.write("**Energy-related numeric columns**")
    z.write(energy_cols or "None detected")

    if numeric_cols:
        st.markdown("#### Numeric summary")
        st.dataframe(df[numeric_cols].describe().T, use_container_width=True)

elif page == "Explore Dataset":
    st.subheader("Explore and filter your dataset")
    filtered = df.copy()
    f1, f2 = st.columns(2)
    with f1:
        if categorical_cols:
            cat_col = st.selectbox("Filter by category", ["No filter"] + categorical_cols)
            if cat_col != "No filter":
                options = filtered[cat_col].dropna().unique().tolist()
                chosen = st.multiselect("Select values", options, default=options[:min(5, len(options))])
                filtered = filtered[filtered[cat_col].isin(chosen)]
    with f2:
        if date_cols:
            date_col_filter = st.selectbox("Date filter column", ["No date filter"] + date_cols)
            if date_col_filter != "No date filter":
                dates = pd.to_datetime(filtered[date_col_filter], errors="coerce")
                valid = dates.dropna()
                if not valid.empty:
                    start, end = st.date_input(
                        "Date range",
                        value=(valid.min().date(), valid.max().date()),
                        min_value=valid.min().date(),
                        max_value=valid.max().date(),
                    )
                    filtered = filtered[(dates.dt.date >= start) & (dates.dt.date <= end)]
    st.caption(f"Showing {len(filtered):,} of {len(df):,} records")
    st.dataframe(filtered, use_container_width=True, height=420)

    if numeric_cols:
        st.markdown("#### Visualize any numeric column")
        metric_col = st.selectbox("Numeric column", numeric_cols)
        chart_type = st.selectbox("Chart type", ["Histogram", "Box plot", "Line chart"])
        if chart_type == "Histogram":
            fig = px.histogram(filtered, x=metric_col, title=f"Distribution: {metric_col}")
        elif chart_type == "Box plot":
            fig = px.box(filtered, y=metric_col, title=f"Spread: {metric_col}")
        else:
            x_options = date_cols + [c for c in df.columns if c != metric_col]
            x_col = st.selectbox("X-axis", x_options, key="explore_x")
            fig = px.line(filtered, x=x_col, y=metric_col, title=f"{metric_col} over {x_col}")
        st.plotly_chart(fig, use_container_width=True)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download filtered dataset", csv_bytes,
                       "filtered_dataset.csv", "text/csv")

elif page == "Energy Analysis":
    st.subheader("Energy Analysis")
    if not numeric_cols:
        st.warning("No numeric columns were detected. Energy analysis needs numeric measurements.")
    else:
        if energy_cols:
            default_energy = energy_cols[0]
            st.success(f"Possible energy measurement detected: {default_energy}")
        else:
            default_energy = numeric_cols[0]
            st.info("No energy-specific column name was detected. Choose the numeric measurement that represents energy or power.")
        value_col = st.selectbox("Select energy / measurement column", numeric_cols,
                                 index=numeric_cols.index(default_energy))
        stats = safe_numeric_summary(df[value_col])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Average", f"{stats['mean']:,.3f}")
        m2.metric("Maximum", f"{stats['max']:,.3f}")
        m3.metric("Minimum", f"{stats['min']:,.3f}")
        m4.metric("Total / Sum", f"{stats['sum']:,.3f}")

        if date_cols:
            date_col = st.selectbox("Select date/time column", date_cols)
            temp = df[[date_col, value_col]].copy()
            temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
            temp[value_col] = pd.to_numeric(temp[value_col], errors="coerce")
            temp = temp.dropna().sort_values(date_col)
            if not temp.empty:
                grouped = temp.groupby(date_col, as_index=False)[value_col].mean()
                fig = px.line(grouped, x=date_col, y=value_col,
                              title=f"{value_col} trend over time", markers=True)
                st.plotly_chart(fig, use_container_width=True)
                fig2 = px.histogram(temp, x=value_col, title=f"{value_col} distribution")
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.warning("No valid date and measurement pairs were found.")
        else:
            st.info("No date/time column was detected. Showing a distribution instead.")
            st.plotly_chart(px.histogram(df, x=value_col), use_container_width=True)

        if len(numeric_cols) > 1:
            st.markdown("#### Relationship between measurements")
            corr = df[numeric_cols].corr(numeric_only=True)
            st.plotly_chart(px.imshow(corr, text_auto=".2f", aspect="auto",
                                      title="Numeric correlation heatmap"),
                            use_container_width=True)

elif page == "AI Prediction":
    st.subheader("AI Time-Series Prediction")
    st.write("Forecasting requires a date/time column and a numeric measurement column with enough valid observations.")
    if not date_cols or not numeric_cols:
        st.warning("This dataset does not have both a detectable date/time column and numeric column.")
        st.stop()

    date_col = st.selectbox("Date/time column", date_cols)
    suggested = energy_cols[0] if energy_cols else numeric_cols[0]
    value_col = st.selectbox("Measurement to forecast", numeric_cols,
                             index=numeric_cols.index(suggested))
    freq_label = st.selectbox("Time interval", [
        "Keep original intervals", "Hourly", "Daily", "Weekly", "Monthly"
    ])
    freq_map = {"Hourly": "h", "Daily": "D", "Weekly": "W", "Monthly": "MS"}
    freq = freq_map.get(freq_label, "Keep original intervals")

    series = prepare_time_series(df, date_col, value_col, freq)
    st.caption(f"Prepared observations: {len(series):,}")
    if len(series) < 20:
        st.warning("At least 20 usable observations are recommended for forecasting. More data usually improves reliability.")
    if len(series) >= 2:
        st.plotly_chart(px.line(x=series.index, y=series.values,
                                labels={"x": "Date/time", "y": value_col},
                                title="Prepared time series"), use_container_width=True)

    model_choice = st.selectbox("Forecasting model",
                                ["ARIMA", "Prophet (optional)", "LSTM (optional)", "GRU (optional)"])
    steps = st.number_input("Number of future periods", min_value=1, max_value=365, value=24)
    epochs = 20
    if model_choice in ("LSTM (optional)", "GRU (optional)"):
        epochs = st.slider("Training epochs", 5, 100, 20)

    if st.button("🚀 Generate Forecast", type="primary"):
        if len(series) < 20:
            st.error("Not enough observations. Please upload more time-series data.")
        else:
            try:
                with st.spinner(f"Training {model_choice} model..."):
                    if model_choice == "ARIMA":
                        forecast, fitted_model = forecast_arima(series, int(steps))
                    elif model_choice.startswith("Prophet"):
                        prophet_freq = {"Hourly": "h", "Daily": "D", "Weekly": "W", "Monthly": "MS"}.get(freq_label, "D")
                        forecast, fitted_model = forecast_prophet(series, int(steps), prophet_freq)
                    else:
                        cell = "LSTM" if model_choice.startswith("LSTM") else "GRU"
                        forecast, fitted_model = forecast_recurrent(series, int(steps), cell=cell, epochs=epochs)

                fig = go.Figure()
                fig.add_trace(go.Scatter(x=series.index, y=series.values,
                                         mode="lines", name="Historical"))
                fig.add_trace(go.Scatter(x=forecast["Date"], y=forecast["Forecast"],
                                         mode="lines+markers", name="Forecast"))
                if "Lower" in forecast and "Upper" in forecast:
                    fig.add_trace(go.Scatter(
                        x=list(forecast["Date"]) + list(forecast["Date"][::-1]),
                        y=list(forecast["Upper"]) + list(forecast["Lower"][::-1]),
                        fill="toself", name="Confidence interval",
                        line=dict(width=0), opacity=.18
                    ))
                fig.update_layout(title=f"{model_choice} forecast for {value_col}",
                                  xaxis_title="Date/time", yaxis_title=value_col)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(forecast, use_container_width=True)
                st.download_button("⬇️ Download forecast",
                                   forecast.to_csv(index=False).encode("utf-8"),
                                   "forecast_results.csv", "text/csv")
                st.caption("Forecasts are estimates, not guaranteed future values. Validate model performance before relying on them.")
            except ImportError as e:
                missing = str(e).split("'")[1] if "'" in str(e) else str(e)
                st.error(f"Optional package missing: {missing}. Install the matching package from requirements-ml.txt and restart the app.")
            except Exception as e:
                st.error(f"Forecast could not be generated: {e}")

elif page == "About":
    st.subheader("About this dashboard")
    st.write("""
    This dashboard combines universal dataset exploration with energy-focused analytics.
    It accepts tabular CSV and Excel files, profiles the data, supports interactive
    filtering and charts, and offers time-series forecasting when suitable columns
    and sufficient observations are available.
    """)
    st.markdown("**Supported inputs:** CSV, XLSX and XLS.")
    st.markdown("**Core stack:** Python, Streamlit, Pandas, NumPy and Plotly.")
    st.markdown("**Optional forecasting stack:** Statsmodels, Prophet and TensorFlow.")
    st.warning("The app processes uploaded files in the running Streamlit session. Do not upload confidential or personally sensitive datasets to a public deployment.")
