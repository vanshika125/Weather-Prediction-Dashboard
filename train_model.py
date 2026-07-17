"""Train and save the Linear Regression weather prediction model."""

import json
from pathlib import Path

from utils.evaluation import (
    calculate_metrics,
    plot_actual_vs_predicted,
    plot_residuals,
    print_metrics,
)
from utils.feature_engineering import create_target_column, split_features_target
from utils.model_utils import save_model, split_train_test, train_linear_regression
from utils.preprocessing import convert_date_column, load_data, sort_by_date


def main() -> None:
    """Run the full model training workflow."""

    # Define the path to the training dataset.
    data_path = Path("data") / "DailyDelhiClimateTrain.csv"

    # Load the historical weather training dataset.
    data = load_data(data_path)

    # Convert the date column to datetime format.
    data = convert_date_column(data)

    # Sort the dataset by date.
    data = sort_by_date(data)

    # Create the next_day_temperature target column.
    data = create_target_column(data)

    # Split the prepared dataset into features and target.
    X, y = split_features_target(data)

    # Split into training and testing sets.
    X_train, X_test, y_train, y_test = split_train_test(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    # Train the Linear Regression model.
    model = train_linear_regression(X_train, y_train)

    # Predict next-day temperatures.
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics.
    metrics = calculate_metrics(y_test, y_pred)

    # Print evaluation metrics.
    print_metrics(metrics)

    # Save evaluation metrics for the Streamlit dashboard.
    metrics_path = Path("models") / "evaluation_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    with open(metrics_path, "w") as file:
        json.dump(
            {key: float(value) for key, value in metrics.items()},
            file,
            indent=4,
        )

    print(f"Evaluation metrics saved to: {metrics_path}")

    # Display actual vs predicted graph.
    plot_actual_vs_predicted(y_test, y_pred)

    # Display residual graph.
    plot_residuals(y_test, y_pred)

    # Save the trained model.
    model_path = save_model(
        model,
        model_dir="models",
        filename="linear_regression_model.pkl",
    )

    print("Model trained successfully.")
    print("Model saved to:")
    print(model_path)


if __name__ == "__main__":
    main()