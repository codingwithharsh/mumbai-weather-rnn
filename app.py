
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.graph_objects as go

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Mumbai Weather AI",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM LIGHT THEME
# =====================================================

st.markdown("""
<style>
.stApp {
    background: #f4f8fc;
    color: #1e293b;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #17365d;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
    margin-bottom: 25px;
}

.section-title {
    color: #17365d;
    font-size: 24px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 15px;
}

.metric-card {
    background: #ffffff;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #e2eaf3;
    box-shadow: 0 4px 14px rgba(30, 64, 100, 0.07);
    min-height: 125px;
}

.metric-label {
    color: #64748b;
    font-size: 14px;
}

.metric-value {
    color: #0284c7;
    font-size: 30px;
    font-weight: 800;
    margin-top: 10px;
}

.prediction-card {
    background: linear-gradient(120deg, #dbeafe, #cffafe);
    padding: 35px;
    border-radius: 18px;
    text-align: center;
    margin-top: 20px;
    border: 1px solid #bae6fd;
}

.prediction-value {
    font-size: 48px;
    font-weight: 800;
    color: #0369a1;
    margin: 10px 0;
}

.prediction-label {
    color: #475569;
    font-size: 16px;
}

.sidebar-heading {
    color: #17365d;
    font-size: 23px;
    font-weight: 800;
}

.footer {
    text-align: center;
    color: #94a3b8;
    padding: 25px;
    font-size: 13px;
}

div.stButton > button {
    background: linear-gradient(90deg, #0284c7, #06b6d4);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: #0369a1;
    color: white;
    border: none;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MODEL, SCALER AND DATASET
# =====================================================

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "mumbai_temperature_lstm.keras"
    )

    scaler = joblib.load(
        "temperature_scaler.pkl"
    )

    return model, scaler


@st.cache_data
def load_data():
    data = pd.read_csv(
        "mumbai_weather_prepared.csv"
    )

    data["date"] = pd.to_datetime(data["date"])

    data = data.sort_values(
        "date"
    ).reset_index(drop=True)

    return data


try:
    model, scaler = load_model()
    df = load_data()

    if len(df) < 30:
        st.error("At least 30 temperature records are required.")
        st.stop()

    if "temperature" not in df.columns or "date" not in df.columns:
        st.error("Dataset must contain date and temperature columns.")
        st.stop()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown(
    '<div class="sidebar-heading">🌤️ Weather AI</div>',
    unsafe_allow_html=True
)

st.sidebar.caption("Mumbai Temperature Analytics")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Overview",
        "📈 Historical Data",
        "🔮 Prediction"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### 📍 Location")

st.sidebar.info(
    "Mumbai, Maharashtra, India"
)

st.sidebar.markdown("### 🧠 About the Project")

st.sidebar.write(
    "An LSTM-based Recurrent Neural Network "
    "that learns historical temperature patterns "
    "to estimate the next day's temperature."
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by Python, TensorFlow and Streamlit"
)


# =====================================================
# 5. APPLICATION HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🌤️ Mumbai Weather AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Daily Temperature Prediction using Deep Learning | LSTM Model</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# 6. OVERVIEW PAGE
# =====================================================

if page == "🏠 Overview":

    st.markdown(
        '<div class="section-title">📊 Weather Dashboard</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore Mumbai's historical daily temperature information."
    )

    avg_temp = df["temperature"].mean()
    max_temp = df["temperature"].max()
    min_temp = df["temperature"].min()
    total_records = len(df)

    # Metric cards

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "🌡️ Average Temperature", f"{avg_temp:.2f} °C"),
        (c2, "🔥 Maximum Temperature", f"{max_temp:.2f} °C"),
        (c3, "❄️ Minimum Temperature", f"{min_temp:.2f} °C"),
        (c4, "📅 Total Records", f"{total_records:,}")
    ]

    for col, label, value in metrics:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    # Temperature chart

    st.markdown(
        '<div class="section-title">📈 Temperature Overview</div>',
        unsafe_allow_html=True
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["temperature"],
            mode="lines",
            name="Daily Temperature",
            line=dict(color="#0284c7", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(2,132,199,0.08)"
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=430,
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="#ffffff",
        xaxis_title="Date",
        yaxis_title="Temperature (°C)",
        margin=dict(l=20, r=20, t=35, b=20),
        hovermode="x unified",
        font=dict(color="#334155"),
        xaxis=dict(
            showgrid=True,
            gridcolor="#e2e8f0"
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#e2e8f0"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        f"Historical records cover "
        f"{df['date'].min().strftime('%d %B %Y')} "
        f"to {df['date'].max().strftime('%d %B %Y')}."
    )


# =====================================================
# 7. HISTORICAL DATA PAGE
# =====================================================

elif page == "📈 Historical Data":

    st.markdown(
        '<div class="section-title">📈 Historical Temperature Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Select a date range to explore historical temperature changes."
    )

    start_date = df["date"].min().date()
    end_date = df["date"].max().date()

    selected_dates = st.date_input(
        "Select Date Range",
        value=(start_date, end_date),
        min_value=start_date,
        max_value=end_date
    )

    if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:

        filtered_df = df[
            (df["date"].dt.date >= selected_dates[0]) &
            (df["date"].dt.date <= selected_dates[1])
        ]

        if not filtered_df.empty:

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=filtered_df["date"],
                    y=filtered_df["temperature"],
                    mode="lines",
                    name="Temperature",
                    line=dict(color="#0891b2", width=2.5)
                )
            )

            fig.update_layout(
                template="plotly_white",
                height=430,
                paper_bgcolor="rgba(255,255,255,0)",
                plot_bgcolor="#ffffff",
                xaxis_title="Date",
                yaxis_title="Temperature (°C)",
                hovermode="x unified",
                font=dict(color="#334155"),
                xaxis=dict(gridcolor="#e2e8f0"),
                yaxis=dict(gridcolor="#e2e8f0")
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.markdown("### 📊 Selected Period Statistics")

            a, b, c = st.columns(3)

            a.metric(
                "Average Temperature",
                f"{filtered_df['temperature'].mean():.2f} °C"
            )

            b.metric(
                "Maximum Temperature",
                f"{filtered_df['temperature'].max():.2f} °C"
            )

            c.metric(
                "Minimum Temperature",
                f"{filtered_df['temperature'].min():.2f} °C"
            )

            with st.expander("📋 View Historical Records"):
                st.dataframe(
                    filtered_df,
                    use_container_width=True,
                    hide_index=True
                )

        else:
            st.warning("No records found for the selected dates.")

    else:
        st.info("Please select both a start date and an end date.")


# =====================================================
# 8. PREDICTION PAGE
# =====================================================

elif page == "🔮 Prediction":

    st.markdown(
        '<div class="section-title">🔮 Next-Day Temperature Prediction</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Use our trained LSTM model to estimate Mumbai's next-day temperature."
    )

    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-label">MODEL INFORMATION</div>
            <div style="color:#17365d;font-size:21px;font-weight:800;">
                🧠 Long Short-Term Memory (LSTM)
            </div>
            <br>
            <div class="metric-label">
                Input: Previous 30 days of temperature observations
            </div>
            <div class="metric-label">
                Output: Estimated next-day temperature
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    if st.button("🚀 Predict Next-Day Temperature"):

        with st.spinner("Analysing historical temperature patterns..."):

            # Get previous 30 days

            last_30_days = df["temperature"].values[-30:]

            # Scale the input

            scaled_data = scaler.transform(
                last_30_days.reshape(-1, 1)
            )

            # Reshape for LSTM

            input_data = scaled_data.reshape(1, 30, 1)

            # Predict

            prediction_scaled = model.predict(
                input_data,
                verbose=0
            )

            # Convert prediction into Celsius

            prediction = scaler.inverse_transform(
                prediction_scaled
            )

            predicted_temp = float(prediction[0][0])

        # Correctly formatted prediction card

        st.markdown(
            f'<div class="prediction-card">'
            f'<div class="prediction-label">🌡️ PREDICTED NEXT-DAY TEMPERATURE</div>'
            f'<div class="prediction-value">{predicted_temp:.2f} °C</div>'
            f'<div class="prediction-label">📍 Mumbai, India</div>'
            f'</div>',
            unsafe_allow_html=True
        )

        st.success(
            "Temperature prediction generated successfully!"
        )

        st.info(
            "This is a model-generated estimate based on "
            "the latest date available in the dataset. "
            "It is not a live weather forecast."
        )

        st.write(
            "**Latest date in dataset:** "
            f"{df['date'].max().strftime('%d %B %Y')}"
        )


# =====================================================
# 9. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        🌤️ Mumbai Weather AI<br>
        Daily Temperature Prediction using RNN (LSTM)<br>
        Built with Python | TensorFlow | Streamlit | Plotly
    </div>
    """,
    unsafe_allow_html=True
)
