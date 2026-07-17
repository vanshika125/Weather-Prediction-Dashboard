"""Reusable model utility functions for the weather prediction project."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target values into training and testing sets.

    Args:
        X (pandas.DataFrame): Feature columns used as model inputs.
        y (pandas.Series): Target column used as the value to predict.
        test_size (float): Fraction of data reserved for testing.
        random_state (int): Random seed used to make the split reproducible.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame, pandas.Series, pandas.Series]:
        X_train, X_test, y_train, and y_test.
    """
    # Use scikit-learn's train_test_split so the split is standard and reusable.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def train_linear_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> LinearRegression:
    """Train a Linear Regression model.

    Args:
        X_train (pandas.DataFrame): Training feature data.
        y_train (pandas.Series): Training target data.

    Returns:
        sklearn.linear_model.LinearRegression: Trained Linear Regression model.
    """
    # Create the Linear Regression model.
    model = LinearRegression()

    # Fit the model using the training features and target values.
    model.fit(X_train, y_train)
    return model


def save_model(
    model: LinearRegression,
    model_dir: str | Path = "models",
    filename: str = "linear_regression_model.pkl",
) -> Path:
    """Save a trained model to disk using joblib.

    Args:
        model (sklearn.linear_model.LinearRegression): Trained model to save.
        model_dir (str or pathlib.Path): Folder where the model file will be saved.
        filename (str): Name of the saved model file.

    Returns:
        pathlib.Path: Path to the saved model file.
    """
    # Convert the model folder to a Path object so strings and Path values both work.
    model_folder = Path(model_dir)

    # Make sure the models folder exists before saving the file.
    model_folder.mkdir(parents=True, exist_ok=True)

    # Build the complete output path for the model file.
    model_path = model_folder / filename

    # Save the trained model so it can be loaded later by the dashboard.
    joblib.dump(model, model_path)
    return model_path
