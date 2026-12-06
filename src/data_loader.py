"""DataLoader: reads the raw CSV file.

Two ways of reading the same file:
- read_rows()      -> core Python (open + csv), gives a list of dicts. Used by the validator.
- read_dataframe() -> pandas, gives a DataFrame. Used for modelling.
"""
import csv
import os

import pandas as pd

MISSING_MARKERS = {"", "NaN", "nan", "NA"}  # set: fast "is this text a missing value?" check


class DataLoader:
    def __init__(self, path):
        self._path = path  # underscore = internal; read it through the property below

    @property
    def path(self):
        return self._path

    def _check_file_exists(self):
        if not os.path.exists(self._path):
            raise FileNotFoundError(f"Data file not found. Put the CSV at: {self._path}")

    def read_rows(self):
        """Core Python: one dict per child, e.g. {"Age": "12.68", "Sex": "female", ...}.
        Missing values become None."""
        self._check_file_exists()
        rows = []
        try:
            with open(self._path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    clean = {}
                    for col, value in row.items():
                        clean[col] = None if value.strip() in MISSING_MARKERS else value.strip()
                    rows.append(clean)
        except UnicodeDecodeError as err:
            raise ValueError(f"{self._path} is not a UTF-8 text file") from err
        return rows

    def read_columns(self):
        """Core Python: only the header line, as a list of column names."""
        self._check_file_exists()
        with open(self._path, newline="", encoding="utf-8") as f:
            return next(csv.reader(f))

    def read_dataframe(self):
        """pandas version, used for modelling."""
        self._check_file_exists()
        return pd.read_csv(self._path)
