"""Train and save the Linear Regression weather prediction model."""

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

    # Sort the dataset by date so the time order is correct before shifting.
    data = sort_by_date(data)

    # Create the next_day_temperature target column.
    data = create_target_column(data)

    # Split the prepared dataset into input features X and target values y.
    X, y = split_features_target(data)

    # Split X and y into training and testing sets using random_state=42.
    X_train, X_test, y_train, y_test = split_train_test(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    # Train the Linear Regression model using only the training data.
    model = train_linear_regression(X_train, y_train)

    # Predict next-day temperatures for the test feature data.
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics by comparing actual and predicted temperatures.
    metrics = calculate_metrics(y_test, y_pred)

    # Print the model evaluation results in a readable format.
    print_metrics(metrics)

    # Display a graph comparing actual temperatures with predicted temperatures.
    plot_actual_vs_predicted(y_test, y_pred)

    # Display a residual graph to show prediction errors.
    plot_residuals(y_test, y_pred)

    # Save the trained model inside the models folder.
    model_path = save_model(model, model_dir="models", filename="linear_regression_model.pkl")

    # Print a simple success message and the saved model path.
    print("Model trained successfully.")
    print("Model saved to:")
    print(model_path)


if __name__ == "__main__":
    main()
