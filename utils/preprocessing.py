"""Reusable preprocessing functions for the weather prediction project."""

from pathlib import Path

import pandas as pd


def load_data(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset into a pandas DataFrame.

    Args:
        file_path (str or pathlib.Path): Path to the CSV file.

    Returns:
        pandas.DataFrame: Loaded dataset.
    """
    # Convert the input path to a Path object so the function accepts strings or Path values.
    csv_path = Path(file_path)

    # Read the CSV file and return it as a DataFrame.
    data = pd.read_csv(csv_path)
    return data


def convert_date_column(data: pd.DataFrame,
    date_column: str = "date"
) -> pd.DataFrame: 
    """Convert a date column to pandas datetime format.

    Args:
        data (pandas.DataFrame): Dataset containing the date column.
        date_column (str): Name of the column that stores dates.

    Returns:
        pandas.DataFrame: Copy of the dataset with the date column converted to datetime.
    """
    # Work on a copy so the original DataFrame is not changed unexpectedly.
    data_copy = data.copy()

    # Convert the selected date column to datetime format for time-series operations.
    data_copy[date_column] = pd.to_datetime(data_copy[date_column], errors="coerce")
    return data_copy


def check_missing_values(data):
    """Count missing values in each column.

    Args:
        data (pandas.DataFrame): Dataset to inspect.

    Returns:
        pandas.Series: Number of missing values for every column.
    """
    # isnull() marks missing cells, and sum() counts them column by column.
    missing_values = data.isnull().sum()
    return missing_values


def handle_missing_values(data, method="drop"):
    """Handle missing values using a simple reusable strategy.

    Args:
        data (pandas.DataFrame): Dataset that may contain missing values.
        method (str): Missing value handling method. Use "drop" to remove rows
            with missing values, or "mean" to fill numeric columns with their mean.

    Returns:
        pandas.DataFrame: Copy of the dataset after handling missing values.
    """
    # Work on a copy so the original DataFrame remains available for comparison.
    data_copy = data.copy()

    # Remove rows that contain at least one missing value.
    if method == "drop":
        data_copy = data_copy.dropna()

    # Fill missing numeric values with the mean of each numeric column.
    elif method == "mean":
        numeric_columns = data_copy.select_dtypes(include="number").columns
        data_copy[numeric_columns] = data_copy[numeric_columns].fillna(
            data_copy[numeric_columns].mean()
        )

    # Stop early if an unsupported method is provided.
    else:
        raise ValueError("method must be either 'drop' or 'mean'")

    return data_copy


def check_duplicates(data):
    """Count duplicate rows in the dataset.

    Args:
        data (pandas.DataFrame): Dataset to inspect.

    Returns:
        int: Number of duplicate rows.
    """
    # duplicated() marks repeated rows, and sum() counts how many were found.
    duplicate_count = data.duplicated().sum()
    return duplicate_count


def remove_duplicates(data):
    """Remove duplicate rows from the dataset.

    Args:
        data (pandas.DataFrame): Dataset that may contain duplicate rows.

    Returns:
        pandas.DataFrame: Copy of the dataset with duplicate rows removed.
    """
    # Work on a copy and remove repeated rows while keeping the first occurrence.
    data_without_duplicates = data.copy().drop_duplicates(keep="first",
    ignore_index=True)
    return data_without_duplicates


def sort_by_date(data, date_column="date"):
    """Sort the dataset by a date column.

    Args:
        data (pandas.DataFrame): Dataset containing a date column.
        date_column (str): Name of the date column used for sorting.

    Returns:
        pandas.DataFrame: Copy of the dataset sorted by date.
    """
    # Work on a copy, sort by date, and reset the index for a clean row order.
    sorted_data = data.copy().sort_values(by=date_column).reset_index(drop=True)
    return sorted_data
