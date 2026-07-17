"""Reusable feature engineering functions for next-day temperature prediction."""

import pandas as pd


FEATURE_COLUMNS = ["meantemp", "humidity", "wind_speed", "meanpressure"]
TARGET_COLUMN = "next_day_temperature"


def _validate_required_columns(data: pd.DataFrame, required_columns: list[str]) -> None:
    """Validate that all required columns exist in the dataset.

    Args:
        data (pandas.DataFrame): Dataset to validate.
        required_columns (list[str]): Column names that must exist.

    Returns:
        None

    Raises:
        ValueError: If one or more required columns are missing.
    """
    # Find any required columns that are not present in the dataset.
    missing_columns = [column for column in required_columns if column not in data.columns]

    # Raise a clear error message so beginners can quickly identify the issue.
    if missing_columns:
        raise ValueError(
            "Missing required column(s): " + ", ".join(missing_columns)
        )


def create_target_column(
    data: pd.DataFrame,
    temperature_column: str = "meantemp",
    target_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Create the next-day temperature target column.

    Args:
        data (pandas.DataFrame): Dataset containing the current day's temperature.
        temperature_column (str): Column used to create the next-day target.
        target_column (str): Name of the new target column.

    Returns:
        pandas.DataFrame: Copy of the dataset with the target column added and
        the final row removed.
    """
    # Check that the temperature column exists before creating the target.
    _validate_required_columns(data, [temperature_column])

    # Work on a copy so the original DataFrame is not changed unexpectedly.
    data_copy = data.copy()

    # Shift the temperature column upward so each row stores the next day's temperature.
    data_copy[target_column] = data_copy[temperature_column].shift(-1)

    # Remove the last row because it has no next-day value after shifting.
    data_copy = data_copy.dropna(subset=[target_column]).reset_index(drop=True)
    return data_copy


def select_features(
    data: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Select the feature columns used for model input.

    Args:
        data (pandas.DataFrame): Dataset containing feature columns.
        feature_columns (list[str] or None): Feature columns to select. If None,
            the default weather feature columns are used.

    Returns:
        pandas.DataFrame: DataFrame containing only the selected feature columns.
    """
    # Use the default weather features when no custom feature list is provided.
    selected_columns = feature_columns if feature_columns is not None else FEATURE_COLUMNS

    # Check that all selected feature columns exist in the dataset.
    _validate_required_columns(data, selected_columns)

    # Return a copy containing only the model input features.
    features = data[selected_columns].copy()
    return features


def split_features_target(
    data: pd.DataFrame,
    feature_columns: list[str] | None = None,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split the dataset into input features and the prediction target.

    Args:
        data (pandas.DataFrame): Dataset containing feature columns and target column.
        feature_columns (list[str] or None): Feature columns to use as X. If None,
            the default weather feature columns are used.
        target_column (str): Target column to use as y.

    Returns:
        tuple[pandas.DataFrame, pandas.Series]: X feature data and y target data.
    """
    # Use the default weather features when no custom feature list is provided.
    selected_columns = feature_columns if feature_columns is not None else FEATURE_COLUMNS

    # Check that all feature columns and the target column exist before splitting.
    _validate_required_columns(data, selected_columns + [target_column])

    # Select the input columns for X.
    X = data[selected_columns].copy()

    # Select the target column for y.
    y = data[target_column].copy()
    return X, y
