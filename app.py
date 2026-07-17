"""Basic Streamlit dashboard structure for the Weather Prediction Dashboard."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils.preprocessing import (
    check_duplicates,
    check_missing_values,
    convert_date_column,
    load_data,
    sort_by_date,
)

DATA_PATH = Path("data") / "DailyDelhiClimateTrain.csv"
MODEL_PATH = Path("models") / "linear_regression_model.pkl"
METRICS_PATHS = [
    Path("models") / "evaluation_metrics.json",
    Path("models") / "metrics.json",
]
FEATURE_COLUMNS = ["meantemp", "humidity", "wind_speed", "meanpressure"]
R2_LABEL = "R\u00b2 Score"
DEGREE_C_LABEL = "\u00b0C"
WEATHER_EMOJI = "\u2601\ufe0f"
SUN_EMOJI = "\u2600\ufe0f"
THERMOMETER_EMOJI = "\U0001f321\ufe0f"
HEART_EMOJI = "\u2764\ufe0f"


def configure_page() -> None:
    """Configure the Streamlit page settings.

    Returns:
        None
    """
    # Set the browser tab title and wide layout for a dashboard feel.
    st.set_page_config(
        page_title="Weather Prediction Dashboard",
        layout="wide",
    )


def inject_custom_css() -> None:
    """Add custom CSS for a modern weather dashboard look."""

    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

            :root {
                --primary: #1976D2;
                --secondary: #42A5F5;
                --accent: #90CAF9;
                --background: #F5FAFF;
                --card: #FFFFFF;
                --text: #1E293B;
                --muted: #64748B;
                --border: #BBDEFB;
            }

            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(144, 202, 249, 0.45), transparent 32rem),
                    linear-gradient(180deg, var(--background) 0%, #ffffff 100%);
                color: var(--text);
                font-family: 'Inter', sans-serif;
            }

            section[data-testid="stSidebar"] {
                background: linear-gradient(
                    180deg,
                    var(--primary) 0%,
                    var(--secondary) 100%
                );
                border-right: 1px solid rgba(255, 255, 255, 0.25);
            }

            section[data-testid="stSidebar"] * {
                color: #ffffff;
            }

            section[data-testid="stSidebar"] [data-testid="stRadio"] label {
                background: rgba(255, 255, 255, 0.12);
                border-radius: 14px;
                padding: 8px 10px;
                margin: 4px 0;
            }

            .block-container {
                padding-top: 2.2rem;
                padding-bottom: 2.2rem;
                max-width: 1200px;
            }

            h1, h2, h3 {
                color: #0F4C81;
                letter-spacing: 0;
            }

            h1 {
                font-size: clamp(2rem, 4vw, 3rem);
                font-weight: 800;
            }

            /* HERO SECTION */

            .hero-card {
                background: linear-gradient(
                    135deg,
                    var(--primary) 0%,
                    var(--secondary) 56%,
                    var(--accent) 100%
                );
                border: 1px solid rgba(255, 255, 255, 0.45);
                border-radius: 28px;
                padding: clamp(28px, 5vw, 48px);
                box-shadow: 0 22px 48px rgba(25, 118, 210, 0.24);
                margin-bottom: 28px;
                overflow: hidden;
            }

            .hero-title {
                color: #ffffff;
                font-size: clamp(2.1rem, 5vw, 3.4rem);
                font-weight: 800;
                margin-bottom: 10px;
            }

            .hero-subtitle {
                color: #EAF6FF;
                font-size: clamp(1rem, 2vw, 1.25rem);
                margin-bottom: 0;
                max-width: 780px;
            }

            /* CUSTOM CARDS */

            .custom-card {
                background: var(--card);
                border: 1px solid var(--border);
                border-radius: 22px;
                padding: 24px;
                box-shadow: 0 14px 34px rgba(25, 118, 210, 0.10);
                height: 100%;
                transition: transform 0.2s ease, box-shadow 0.2s ease;
                margin-bottom: 16px;
                color: #1E293B;
            }

            .custom-card:hover {
                transform: translateY(-4px);
                box-shadow: 0 20px 42px rgba(25, 118, 210, 0.18);
            }

            .card-title {
                color: var(--primary);
                font-weight: 700;
                font-size: 1.08rem;
                margin-bottom: 8px;
            }

            /* TECHNOLOGY BADGES */

            .badge {
                display: inline-block;
                background: linear-gradient(
                    135deg,
                    #E3F2FD 0%,
                    #BBDEFB 100%
                );
                color: #0D47A1;
                border: 1px solid var(--accent);
                border-radius: 999px;
                padding: 9px 14px;
                margin: 5px 6px 5px 0;
                font-weight: 700;
                font-size: 0.92rem;
            }

            /* PREDICTION RESULT CARD */

            .prediction-card {
                background: linear-gradient(
                    135deg,
                    var(--primary) 0%,
                    var(--secondary) 100%
                );
                color: #ffffff;
                border-radius: 26px;
                padding: 30px;
                box-shadow: 0 20px 44px rgba(25, 118, 210, 0.28);
                margin-top: 16px;
                margin-bottom: 18px;
            }

            .prediction-title {
                color: #ffffff;
                font-size: 1.1rem;
                font-weight: 700;
                margin-bottom: 8px;
            }

            .prediction-value {
                color: #ffffff;
                font-size: clamp(2rem, 6vw, 3.3rem);
                font-weight: 800;
                margin: 0;
            }

            /* SOFT SECTION */

            .soft-section {
                background: rgba(255, 255, 255, 0.90);
                border: 1px solid var(--border);
                border-radius: 22px;
                padding: 22px;
                box-shadow: 0 12px 28px rgba(25, 118, 210, 0.08);
                margin-bottom: 20px;
                color: #1E293B;
            }

            /* METRIC CARDS */

            div[data-testid="stMetric"] {
                background-color: #ffffff !important;
                border: 1px solid #90CAF9 !important;
                border-radius: 18px !important;
                padding: 18px !important;
                box-shadow: 0 12px 28px rgba(25, 118, 210, 0.09);
                transition: transform 0.2s ease, box-shadow 0.2s ease;
            }

            div[data-testid="stMetric"]:hover {
                transform: translateY(-3px);
                box-shadow: 0 18px 34px rgba(25, 118, 210, 0.16);
            }

            /* Fix metric label visibility */

            [data-testid="stMetricLabel"],
            [data-testid="stMetricLabel"] p,
            [data-testid="stMetricLabel"] div {
                color: #1E3A5F !important;
                font-weight: 600 !important;
                opacity: 1 !important;
            }

            /* Fix metric value visibility */

            [data-testid="stMetricValue"],
            [data-testid="stMetricValue"] div {
                color: #1565C0 !important;
                font-weight: 800 !important;
                opacity: 1 !important;
            }

            /* Fix metric delta visibility */

            [data-testid="stMetricDelta"] {
                color: #1976D2 !important;
                opacity: 1 !important;
            }

            /* BUTTONS */

            .stButton > button {
                background: linear-gradient(
                    135deg,
                    var(--primary),
                    var(--secondary)
                );
                color: #ffffff !important;
                border: none;
                border-radius: 999px;
                padding: 0.7rem 1.4rem;
                font-weight: 700;
                box-shadow: 0 10px 22px rgba(25, 118, 210, 0.22);
                transition: transform 0.2s ease, box-shadow 0.2s ease;
            }

            .stButton > button:hover {
                color: #ffffff !important;
                transform: translateY(-2px);
                box-shadow: 0 16px 28px rgba(25, 118, 210, 0.30);
            }

            /* DATAFRAME */

            div[data-testid="stDataFrame"] {
                border: 1px solid var(--border);
                border-radius: 18px;
                overflow: hidden;
                box-shadow: 0 10px 24px rgba(25, 118, 210, 0.08);
            }

            /* STREAMLIT CONTAINERS */

            div[data-testid="stVerticalBlockBorderWrapper"] {
                border-color: var(--border);
                border-radius: 22px;
                box-shadow: 0 12px 30px rgba(25, 118, 210, 0.08);
                background: rgba(255, 255, 255, 0.88);
            }

            /* FOOTER */

            .footer {
                text-align: center;
                color: #475569;
                padding: 18px 0 6px 0;
                font-weight: 600;
            }

            /* RESPONSIVE DESIGN */

            @media (max-width: 768px) {
                .hero-card {
                    padding: 24px;
                }

                .custom-card {
                    padding: 18px;
                }

                div[data-testid="stMetric"] {
                    margin-bottom: 10px;
                }
            }

        </style>
        """,
        unsafe_allow_html=True,
    )

def create_sidebar() -> str:
    """Create the sidebar navigation menu.

    Returns:
        str: The page selected by the user.
    """
    # Add project identity and a short description to the sidebar.
    st.sidebar.title(f"{WEATHER_EMOJI} Weather Prediction Dashboard")
    st.sidebar.write(
        "Analyze Delhi climate data and predict tomorrow's temperature with "
        "a Linear Regression model."
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Navigation")

    # Let the user choose which dashboard section to view.
    page_options = {
        "\U0001f3e0 Home": "Home",
        "\U0001f4ca Dataset Analysis": "Dataset Analysis",
        f"{THERMOMETER_EMOJI} Temperature Prediction": "Temperature Prediction",
        "\u2139\ufe0f About": "About",
    }
    selected_label = st.sidebar.radio(
        "Select a page",
        list(page_options.keys()),
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("Version 1.0")
    return page_options[selected_label]


def show_footer() -> None:
    """Display the dashboard footer.

    Returns:
        None
    """
    # Add a consistent footer at the bottom of each page.
    st.markdown("---")
    st.markdown(
        f'<div class="footer">Made with {HEART_EMOJI} using Python &bull; '
        "Streamlit &bull; Scikit-Learn<br>Developed by Vanshika Malik</div>",
        unsafe_allow_html=True,
    )


@st.cache_data
def load_weather_dataset() -> pd.DataFrame:
    """Load and prepare the weather dataset for dashboard analysis.

    Returns:
        pandas.DataFrame: Weather dataset with the date column converted and sorted.
    """
    # Load the training dataset using the reusable preprocessing function.
    data = load_data(DATA_PATH)

    # Convert the date column so matplotlib can plot it correctly.
    data = convert_date_column(data)

    # Sort by date to make the historical line charts display in time order.
    data = sort_by_date(data)
    return data


@st.cache_resource
def load_prediction_model() -> object:
    """Load the saved Linear Regression model.

    Returns:
        object: Trained model loaded from disk.
    """
    # Load the saved model only when prediction is requested.
    model = joblib.load(MODEL_PATH)
    return model


def load_saved_metrics() -> tuple[dict[str, float], bool]:
    """Load saved model metrics if a metrics file exists.

    Returns:
        tuple[dict[str, float], bool]: Metrics dictionary and a flag showing
        whether the values came from a saved file.
    """
    # Check common metric file names without creating any new files.
    for metrics_path in METRICS_PATHS:
        if metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as file:
                metrics = json.load(file)
            return metrics, True

    # Use placeholders when evaluation metrics have not been saved yet.
    placeholder_metrics = {
        "MAE": 0.0,
        "RMSE": 0.0,
        "R2 Score": 0.0,
    }
    return placeholder_metrics, False


def show_home_page() -> None:
    """Display the Home page content.

    Returns:
        None
    """
    # Display a modern hero section for the dashboard landing page.
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">{WEATHER_EMOJI} Weather Prediction Dashboard</div>
            <p class="hero-subtitle">
                Interactive AI &amp; Machine Learning Dashboard for Next-Day Temperature Prediction
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Show the objective inside a clean container for stronger visual grouping.
    st.header("Objective")
    st.markdown(
        """
        <div class="soft-section">
            Analyze historical weather data, prepare it for machine learning,
            train a Linear Regression model, and present insights through an
            interactive Streamlit dashboard.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Highlight the important project capabilities in separate columns.
    st.header("Project Highlights")
    highlight_col1, highlight_col2, highlight_col3, highlight_col4 = st.columns(4)
    with highlight_col1:
        st.markdown(
            '<div class="custom-card"><div class="card-title">&#128202; &#10004; Historical Weather Analysis</div>'
            "Explore temperature, humidity, wind speed, and pressure trends.</div>",
            unsafe_allow_html=True,
        )
    with highlight_col2:
        st.markdown(
            '<div class="custom-card"><div class="card-title">&#129302; &#10004; Machine Learning Prediction</div>'
            "Predict tomorrow's temperature with Linear Regression.</div>",
            unsafe_allow_html=True,
        )
    with highlight_col3:
        st.markdown(
            '<div class="custom-card"><div class="card-title">&#128187; &#10004; Interactive Dashboard</div>'
            "Use clean pages, inputs, charts, and metric cards.</div>",
            unsafe_allow_html=True,
        )
    with highlight_col4:
        st.markdown(
            '<div class="custom-card"><div class="card-title">&#9728; &#10004; AI Weather Recommendation</div>'
            "Get simple recommendations based on predicted temperature.</div>",
            unsafe_allow_html=True,
        )

    # List the tools and libraries used in the project.
    st.header("Technologies Used")
    st.markdown(
        """
        <span class="badge">Python</span>
        <span class="badge">Pandas</span>
        <span class="badge">NumPy</span>
        <span class="badge">Matplotlib</span>
        <span class="badge">Scikit-learn</span>
        <span class="badge">Streamlit</span>
        <span class="badge">Joblib</span>
        """,
        unsafe_allow_html=True,
    )

    # Display the project workflow using markdown as requested.
    st.header("Project Workflow")
    st.markdown(
        """
        <div class="soft-section">
            <strong>Historical Weather Data</strong>
            <br>&darr;<br>
            <strong>Preprocessing</strong>
            <br>&darr;<br>
            <strong>Feature Engineering</strong>
            <br>&darr;<br>
            <strong>Linear Regression</strong>
            <br>&darr;<br>
            <strong>Prediction</strong>
            <br>&darr;<br>
            <strong>Dashboard</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Add student and university information.
    st.header("Developed By")
    st.markdown(
        """
        <div class="custom-card">
            <div class="card-title">Vanshika Malik</div>
            <p>B.Tech Computer Science &amp; Engineering</p>
            <p>Lovely Professional University</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_weather_trend(
    data: pd.DataFrame,
    column_name: str,
    title: str,
    y_label: str,
) -> None:
    """Create and display a line chart for a weather column.

    Args:
        data (pandas.DataFrame): Weather dataset containing date and weather values.
        column_name (str): Column to plot on the y-axis.
        title (str): Chart title.
        y_label (str): Label for the y-axis.

    Returns:
        None
    """
    # Create a larger matplotlib figure for the selected weather trend.
    fig, ax = plt.subplots(figsize=(12, 6.5))

    # Plot the selected weather column against the date column.
    ax.plot(data["date"], data[column_name], linewidth=3, color="#1976D2")

    # Add labels, title, and grid to keep the chart readable.
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()

    # Show the matplotlib figure inside Streamlit.
    st.pyplot(fig)


def show_dataset_preview(data: pd.DataFrame) -> None:
    """Display the dataset preview section.

    Args:
        data (pandas.DataFrame): Weather dataset to preview.

    Returns:
        None
    """
    # Show the first 10 rows so users can quickly understand the dataset.
    st.subheader("Section 1: Dataset Preview")
    with st.container(border=True):
        st.write("First 10 rows")
        st.dataframe(data.head(10), use_container_width=True)

        # Display shape and column names as basic dataset information.
        st.write(f"Shape of dataset: {data.shape}")
        st.write("Column names:")
        st.write(list(data.columns))


def show_dataset_information(data: pd.DataFrame) -> None:
    """Display rows, columns, missing values, and duplicate rows.

    Args:
        data (pandas.DataFrame): Weather dataset to inspect.

    Returns:
        None
    """
    # Calculate simple dataset information using reusable preprocessing functions.
    missing_values = check_missing_values(data)
    total_missing_values = int(missing_values.sum())
    duplicate_rows = check_duplicates(data)

    st.subheader("Section 2: Dataset Information")

    with st.container(border=True):
        # Display key dataset statistics as metric cards.
        row_col, column_col, missing_col, duplicate_col = st.columns(4)
        row_col.metric("Rows", data.shape[0])
        column_col.metric("Columns", data.shape[1])
        missing_col.metric("Missing Values", total_missing_values)
        duplicate_col.metric("Duplicate Rows", duplicate_rows)

        st.write("Missing values:")
        st.dataframe(missing_values.rename("Missing Values"), use_container_width=True)


def show_summary_statistics(data: pd.DataFrame) -> None:
    """Display summary statistics for the dataset.

    Args:
        data (pandas.DataFrame): Weather dataset to summarize.

    Returns:
        None
    """
    # Display pandas describe output for numerical columns.
    st.subheader("Section 3: Summary Statistics")
    with st.container(border=True):
        st.dataframe(data.describe(), use_container_width=True)


def show_historical_weather_trends(data: pd.DataFrame) -> None:
    """Display historical weather trend charts.

    Args:
        data (pandas.DataFrame): Weather dataset containing date and weather columns.

    Returns:
        None
    """
    st.subheader("Section 4: Historical Weather Trends")

    # Create three separate line charts inside containers.
    with st.container(border=True):
        plot_weather_trend(
            data,
            "meantemp",
            "Historical Mean Temperature Trend",
            f"Mean Temperature ({DEGREE_C_LABEL})",
        )
    with st.container(border=True):
        plot_weather_trend(data, "humidity", "Historical Humidity Trend", "Humidity (%)")
    with st.container(border=True):
        plot_weather_trend(data, "wind_speed", "Historical Wind Speed Trend", "Wind Speed")


def show_correlation_analysis(data: pd.DataFrame) -> None:
    """Display the correlation matrix as a table.

    Args:
        data (pandas.DataFrame): Weather dataset used for correlation analysis.

    Returns:
        None
    """
    # Select numeric columns only because correlation works on numeric values.
    numeric_data = data.select_dtypes(include="number")

    # Calculate and display the correlation matrix without using seaborn.
    correlation_matrix = numeric_data.corr()

    st.subheader("Section 5: Correlation Analysis")
    with st.container(border=True):
        st.dataframe(correlation_matrix, use_container_width=True)


def show_dataset_analysis_page() -> None:
    """Display the complete Dataset Analysis page.

    Returns:
        None
    """
    # Load the prepared dataset once for all analysis sections.
    data = load_weather_dataset()

    st.title("\U0001f4ca Dataset Analysis")

    # Render each analysis section in a clear order.
    show_dataset_preview(data)
    show_dataset_information(data)
    show_summary_statistics(data)
    show_historical_weather_trends(data)
    show_correlation_analysis(data)


def clamp_value(value: float, minimum: float, maximum: float) -> float:
    """Keep a numeric value inside a minimum and maximum range.

    Args:
        value (float): Value to check.
        minimum (float): Smallest allowed value.
        maximum (float): Largest allowed value.

    Returns:
        float: Value adjusted to stay inside the range.
    """
    # Keep default input values valid for Streamlit number inputs.
    return max(minimum, min(value, maximum))


def get_prediction_input_defaults(data: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Create reasonable input ranges and defaults from the dataset.

    Args:
        data (pandas.DataFrame): Historical weather dataset.

    Returns:
        dict[str, dict[str, float]]: Input settings for each prediction feature.
    """
    # Use the latest row as a practical default for today's weather values.
    latest_row = data.iloc[-1]

    # Use robust dataset percentiles so unusual outliers do not dominate input ranges.
    input_settings = {
        "meantemp": {
            "min": float(data["meantemp"].quantile(0.01)),
            "max": float(data["meantemp"].quantile(0.99)),
            "default": float(latest_row["meantemp"]),
        },
        "humidity": {
            "min": 0.0,
            "max": 100.0,
            "default": float(latest_row["humidity"]),
        },
        "wind_speed": {
            "min": float(data["wind_speed"].quantile(0.01)),
            "max": float(data["wind_speed"].quantile(0.99)),
            "default": float(latest_row["wind_speed"]),
        },
        "meanpressure": {
            "min": float(data["meanpressure"].quantile(0.01)),
            "max": float(data["meanpressure"].quantile(0.99)),
            "default": float(latest_row["meanpressure"]),
        },
    }

    # Clamp defaults so every default value is valid for its input range.
    for settings in input_settings.values():
        settings["default"] = clamp_value(
            settings["default"],
            settings["min"],
            settings["max"],
        )

    return input_settings


def create_prediction_input_dataframe(
    mean_temperature: float,
    humidity: float,
    wind_speed: float,
    mean_pressure: float,
) -> pd.DataFrame:
    """Create a one-row DataFrame for model prediction.

    Args:
        mean_temperature (float): Today's mean temperature.
        humidity (float): Today's humidity.
        wind_speed (float): Today's wind speed.
        mean_pressure (float): Today's mean pressure.

    Returns:
        pandas.DataFrame: One-row feature DataFrame matching model input columns.
    """
    # Match the same feature column order used during model training.
    input_data = pd.DataFrame(
        [[mean_temperature, humidity, wind_speed, mean_pressure]],
        columns=FEATURE_COLUMNS,
    )
    return input_data


def get_weather_recommendations(predicted_temperature: float) -> list[str]:
    """Generate weather recommendations from the predicted temperature.

    Args:
        predicted_temperature (float): Predicted temperature for tomorrow.

    Returns:
        list[str]: Recommendation messages for the user.
    """
    # Give simple rule-based recommendations based on temperature ranges.
    if predicted_temperature < 15:
        return [
            "Cold weather",
            "Carry a jacket",
            "Hot drinks recommended",
        ]

    if predicted_temperature <= 25:
        return [
            "Comfortable weather",
            "Great for outdoor activities",
            "Carry water",
        ]

    if predicted_temperature <= 35:
        return [
            "Warm weather",
            "Wear light cotton clothes",
            "Stay hydrated",
        ]

    return [
        "Very hot weather",
        "Avoid afternoon sunlight",
        "Drink plenty of water",
        "Wear light-colored clothes",
    ]


def get_metric_value(metrics: dict[str, float], primary_key: str, fallback_key: str = "") -> float:
    """Read a metric value from a dictionary with an optional fallback key.

    Args:
        metrics (dict[str, float]): Dictionary containing metric values.
        primary_key (str): Preferred metric key.
        fallback_key (str): Optional fallback metric key.

    Returns:
        float: Metric value, or 0.0 if the metric is missing.
    """
    # Support both exact milestone labels and common ASCII labels.
    if primary_key in metrics:
        return float(metrics[primary_key])

    if fallback_key and fallback_key in metrics:
        return float(metrics[fallback_key])

    return 0.0


def format_recommendation_message(recommendations: list[str]) -> str:
    """Format recommendations with weather icons and check marks for display.

    Args:
        recommendations (list[str]): Recommendation messages from existing logic.

    Returns:
        str: Markdown text for the Streamlit info box.
    """
    # Keep the original recommendation logic and only improve visual formatting.
    if not recommendations:
        return "No recommendation available."

    weather_label = recommendations[0]
    if "Cold" in weather_label:
        heading = "\u2744\ufe0f Cold Weather"
    elif "Comfortable" in weather_label:
        heading = "\U0001f324\ufe0f Comfortable Weather"
    elif "Warm" in weather_label:
        heading = f"{SUN_EMOJI} Warm Weather"
    else:
        heading = f"{THERMOMETER_EMOJI} Very Hot Weather"

    detail_lines = [f"\u2714 {recommendation}" for recommendation in recommendations[1:]]
    return "\n".join([heading, *detail_lines])


def show_model_performance() -> None:
    """Display model performance metrics.

    Returns:
        None
    """
    # Load saved metrics if available, otherwise use placeholder values.
    metrics, metrics_loaded = load_saved_metrics()

    st.subheader("Section 5: Model Performance")

    with st.container(border=True):
        # Display the three requested metrics as Streamlit metric cards.
        col1, col2, col3 = st.columns(3)
        col1.metric("MAE", f"{get_metric_value(metrics, 'MAE'):.2f}")
        col2.metric("RMSE", f"{get_metric_value(metrics, 'RMSE'):.2f}")
        col3.metric(R2_LABEL, f"{get_metric_value(metrics, R2_LABEL, 'R2 Score'):.2f}")

    # Explain placeholder values when no saved evaluation metrics are available.
    if not metrics_loaded:
        st.warning(
            "Evaluation metrics have not been saved yet. Placeholder values are "
            "shown here and can be replaced after model evaluation metrics are saved."
        )


def show_prediction_form(data: pd.DataFrame) -> None:
    """Display user inputs and run temperature prediction.

    Args:
        data (pandas.DataFrame): Historical dataset used to build input ranges.

    Returns:
        None
    """
    st.subheader("Section 2: User Input Form")

    # Build input settings from the historical dataset.
    input_settings = get_prediction_input_defaults(data)

    # Create number inputs for the four model features in a clean two-column layout.
    with st.container(border=True):
        input_col1, input_col2 = st.columns(2)
        with input_col1:
            mean_temperature = st.number_input(
                f"Today's Mean Temperature ({DEGREE_C_LABEL})",
                min_value=input_settings["meantemp"]["min"],
                max_value=input_settings["meantemp"]["max"],
                value=input_settings["meantemp"]["default"],
                step=0.10,
            )
            wind_speed = st.number_input(
                "Wind Speed",
                min_value=input_settings["wind_speed"]["min"],
                max_value=input_settings["wind_speed"]["max"],
                value=input_settings["wind_speed"]["default"],
                step=0.10,
            )

        with input_col2:
            humidity = st.number_input(
                "Humidity (%)",
                min_value=input_settings["humidity"]["min"],
                max_value=input_settings["humidity"]["max"],
                value=input_settings["humidity"]["default"],
                step=0.10,
            )
            mean_pressure = st.number_input(
                "Mean Pressure",
                min_value=input_settings["meanpressure"]["min"],
                max_value=input_settings["meanpressure"]["max"],
                value=input_settings["meanpressure"]["default"],
                step=0.10,
            )

    st.subheader("Section 3: Prediction")

    # Run prediction only after the user clicks the button.
    if st.button("Predict Temperature"):
        if not MODEL_PATH.exists():
            st.error("Trained model file not found. Please train the model first.")
            return

        # Load the saved model and create the input DataFrame.
        model = load_prediction_model()
        input_data = create_prediction_input_dataframe(
            mean_temperature,
            humidity,
            wind_speed,
            mean_pressure,
        )

        # Predict tomorrow's temperature using the saved model.
        predicted_temperature = float(model.predict(input_data)[0])

        # Store the result so other sections can use it during this app run.
        st.session_state["predicted_temperature"] = predicted_temperature

        # Display the prediction result in a large success box and colored card.
        st.success("Predicted Tomorrow's Temperature")
        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prediction-title">{THERMOMETER_EMOJI} Tomorrow's Temperature</div>
                <p class="prediction-value">{predicted_temperature:.2f} {DEGREE_C_LABEL}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def show_model_information() -> None:
    """Display information about the prediction model.

    Returns:
        None
    """
    st.subheader("Section 4: Model Information")
    with st.container(border=True):
        st.write("Model Used")
        st.info("Linear Regression")


def show_ai_weather_recommendation() -> None:
    """Display AI-style weather recommendations after prediction.

    Returns:
        None
    """
    st.subheader("Section 6: AI Weather Recommendation")

    # Show recommendations only after a prediction has been generated.
    predicted_temperature = st.session_state.get("predicted_temperature")
    if predicted_temperature is None:
        st.info("Click Predict Temperature to generate weather recommendations.")
        return

    # Generate and display recommendations based on the predicted temperature.
    recommendations = get_weather_recommendations(predicted_temperature)
    recommendation_text = format_recommendation_message(recommendations)
    st.info(recommendation_text)


def show_temperature_prediction_page() -> None:
    """Display the complete Temperature Prediction page.

    Returns:
        None
    """
    # Load dataset values for reasonable user input ranges.
    data = load_weather_dataset()

    st.title(f"{THERMOMETER_EMOJI} Temperature Prediction")
    st.write(
        "Enter today's weather details to predict tomorrow's temperature using "
        "the trained Linear Regression model."
    )

    show_prediction_form(data)
    st.divider()
    show_model_information()
    show_model_performance()
    show_ai_weather_recommendation()


def show_about_page() -> None:
    """Display the About page content.

    Returns:
        None
    """
    st.title("\u2139\ufe0f About")

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">About This Project</div>
            <p class="hero-subtitle">
                A professional AI and Machine Learning dashboard for weather data
                analysis and next-day temperature prediction.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    about_col1, about_col2 = st.columns(2)
    with about_col1:
        st.markdown(
            """
            <div class="custom-card">
                <div class="card-title">Project Description</div>
                <p>
                    This dashboard analyzes historical weather data and provides an
                    interactive interface for predicting the next day's temperature.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="custom-card">
                <div class="card-title">Objective</div>
                <p>
                    Prepare weather data, train a Linear Regression model, evaluate
                    model performance, and present results through Streamlit.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="custom-card">
                <div class="card-title">Machine Learning Model</div>
                <p>Linear Regression for next-day mean temperature prediction.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with about_col2:
        st.markdown(
            """
            <div class="custom-card">
                <div class="card-title">Features</div>
                <p>
                    Dataset analysis, historical trends, model performance metrics,
                    temperature prediction, and AI-based weather recommendations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="custom-card">
                <div class="card-title">Technologies Used</div>
                <span class="badge">Python</span>
                <span class="badge">Pandas</span>
                <span class="badge">NumPy</span>
                <span class="badge">Matplotlib</span>
                <span class="badge">Scikit-Learn</span>
                <span class="badge">Streamlit</span>
                <span class="badge">Joblib</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="custom-card">
                <div class="card-title">Developer</div>
                <p><strong>Vanshika Malik</strong></p>
                <p>B.Tech Computer Science &amp; Engineering</p>
                <p>Lovely Professional University</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def show_placeholder_page(page_title: str) -> None:
    """Display a simple placeholder page for future dashboard sections.

    Args:
        page_title (str): Name of the selected page.

    Returns:
        None
    """
    # Keep future sections available in navigation without adding future milestone work.
    st.title(page_title)
    st.info("This section will be developed in a future milestone.")


def main() -> None:
    """Run the Streamlit dashboard application.

    Returns:
        None
    """
    # Configure the page before displaying content.
    configure_page()
    inject_custom_css()

    # Create sidebar navigation and capture the selected page.
    selected_page = create_sidebar()

    # Display the selected page.
    if selected_page == "Home":
        show_home_page()
    elif selected_page == "Dataset Analysis":
        show_dataset_analysis_page()
    elif selected_page == "Temperature Prediction":
        show_temperature_prediction_page()
    elif selected_page == "About":
        show_about_page()
    else:
        show_placeholder_page(selected_page)

    # Display the footer after the selected page content.
    show_footer()


if __name__ == "__main__":
    main()
