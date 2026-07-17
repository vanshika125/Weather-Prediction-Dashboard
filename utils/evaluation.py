"""Reusable evaluation functions for the weather prediction model."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate regression evaluation metrics.

    Args:
        y_true (pandas.Series): Actual target values.
        y_pred (numpy.ndarray): Predicted target values from the model.

    Returns:
        dict[str, float]: Dictionary containing MAE, MSE, RMSE, and R2 Score.
    """
    # Calculate Mean Absolute Error to measure average absolute prediction error.
    mae = mean_absolute_error(y_true, y_pred)

    # Calculate Mean Squared Error to give larger errors more penalty.
    mse = mean_squared_error(y_true, y_pred)

    # Calculate Root Mean Squared Error so the error is in temperature units.
    rmse = np.sqrt(mse)

    # Calculate R2 Score to show how well the model explains the target variation.
    r2 = r2_score(y_true, y_pred)

    # Return all metrics in one reusable dictionary.
    metrics = {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R² Score": r2,
    }
    return metrics


def print_metrics(metrics: dict[str, float]) -> None:
    """Print evaluation metrics in a clean readable format.

    Args:
        metrics (dict[str, float]): Dictionary containing evaluation metrics.

    Returns:
        None
    """
    # Print a simple heading so the evaluation output is easy to find.
    print("==============================")
    print("MODEL EVALUATION")
    print("==============================")
    print()

    # Print each metric rounded to two decimal places.
    print(f"MAE : {metrics['MAE']:.2f}")
    print(f"MSE : {metrics['MSE']:.2f}")
    print(f"RMSE: {metrics['RMSE']:.2f}")
    print(f"R²  : {metrics['R² Score']:.2f}")


def plot_actual_vs_predicted(y_true: pd.Series, y_pred: np.ndarray) -> None:
    """Plot actual temperature values against predicted temperature values.

    Args:
        y_true (pandas.Series): Actual target values.
        y_pred (numpy.ndarray): Predicted target values from the model.

    Returns:
        None
    """
    # Create a figure with the required size.
    plt.figure(figsize=(10, 6))

    # Plot actual values against predicted values using blue points.
    plt.scatter(y_true, y_pred, color="blue",alpha=0.7)

    # Build the diagonal reference line where perfect predictions would appear.
    min_value = min(y_true.min(), y_pred.min())
    max_value = max(y_true.max(), y_pred.max())
    plt.plot([min_value, max_value], [min_value, max_value], color="red",linewidth=2,
    linestyle="--")

    # Add labels, title, and grid to make the graph easy to read.
    plt.title("Actual Temperature vs Predicted Temperature")
    plt.xlabel("Actual Temperature")
    plt.ylabel("Predicted Temperature")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_residuals(y_true: pd.Series, y_pred: np.ndarray) -> None:
    """Plot residual errors against predicted temperature values.

    Args:
        y_true (pandas.Series): Actual target values.
        y_pred (numpy.ndarray): Predicted target values from the model.

    Returns:
        None
    """
    # Calculate residual error as actual temperature minus predicted temperature.
    residuals = y_true - y_pred

    # Create a scatter plot of predicted values against residual errors.
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred, residuals, color="blue")

    # Add a horizontal reference line at zero error.
    plt.axhline(y=0, color="red", linestyle="--",
    linewidth=2)

    # Add labels, title, and grid to make the graph easy to understand.
    plt.title("Residual Errors vs Predicted Temperature")
    plt.xlabel("Predicted Temperature")
    plt.ylabel("Residual Error")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
