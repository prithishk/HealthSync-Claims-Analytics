# src/data_prep.py
import argparse
import logging
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# -----------------------------
# Utility functions
# -----------------------------

def load_csv(path: Path) -> pd.DataFrame:
    """Load CSV into a DataFrame with basic error handling."""
    logger.info('Loading CSV: %s', path)
    df = pd.read_csv(path)
    logger.info('Loaded dataframe with shape %s', df.shape)
    return df


def ensure_dirs(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def detect_yes_no_columns(df: pd.DataFrame) -> list:
    """Return list of columns that look like Yes/No flags (case-insensitive)."""
    yesno_cols = []
    for c in df.columns:
        if df[c].dtype == object:
            uniques = df[c].dropna().unique()
            if len(uniques) <= 3:
                lowered = {str(x).strip().lower() for x in uniques}
                if lowered <= {"yes", "no", "y", "n", "true", "false"}:
                    yesno_cols.append(c)
    return yesno_cols


def yesno_to_int(series: pd.Series) -> pd.Series:
    """Convert a Yes/No (or similar) series to 1/0 int. Preserves NaN."""
    mapping = {
        'yes': 1, 'y': 1, 'true': 1, 't': 1,
        'no': 0, 'n': 0, 'false': 0, 'f': 0
    }

    def _map_val(x):
        if pd.isna(x):
            return np.nan
        v = str(x).strip().lower()
        return mapping.get(v, np.nan)

    return series.apply(_map_val).astype('float')


def extract_first_number(s: str):
    """Extract the first floating number from a string. Return np.nan if none."""
    if pd.isna(s):
        return np.nan
    if isinstance(s, (int, float)):
        return float(s)
    # common patterns: '120 Nm', '100/110', '100 bhp@6000rpm', '100.0'
    m = re.search(r"-?\d+[\d\.]*", str(s))
    if m:
        try:
            return float(m.group())
        except Exception:
            return np.nan
    return np.nan


def bin_vehicle_age(df: pd.DataFrame, col: str = 'vehicle_age') -> pd.Series:
    """Create categorical bins for vehicle age."""
    bins = [-1, 0.5, 2, 5, 10, 20, 100]
    labels = ['new','very_low','low','mid','high','vhigh']
    return pd.cut(df[col], bins=bins, labels=labels)


# -----------------------------
# Main preprocessing pipeline
# -----------------------------

def preprocess(df: pd.DataFrame, keep_policy_id: bool = True) -> pd.DataFrame:
    """Run full cleaning and basic feature engineering on dataframe.

    Steps performed:
    - Trim column names
    - Convert obvious Yes/No columns to 0/1
    - Extract numeric parts from `max_torque` and `max_power` into new columns
    - Create vehicle_age bin
    - Cast well-known columns to numeric dtypes
    - Optional: drop policy_id if not required
    """
    # copy to avoid mutating original
    df = df.copy()

    # Standardize column names (trim whitespace)
    df.columns = [c.strip() for c in df.columns]

    logger.info('Starting preprocessing on %d rows and %d columns', df.shape[0], df.shape[1])

    # 1) Identify and convert Yes/No columns
    yesno_cols = detect_yes_no_columns(df)
    logger.info('Detected yes/no columns: %s', yesno_cols)
    for c in yesno_cols:
        try:
            df[c] = yesno_to_int(df[c])
        except Exception as e:
            logger.warning('Could not convert column %s to yes/no int: %s', c, e)

    # 2) Extract numbers from 'max_torque' and 'max_power' if present
    for c in ['max_torque', 'max_power']:
        if c in df.columns:
            new_col = c + '_num'
            logger.info('Extracting numeric values from %s into %s', c, new_col)
            df[new_col] = df[c].apply(extract_first_number)

    # 3) Create vehicle_age bins
    if 'vehicle_age' in df.columns:
        df['vehicle_age_bin'] = bin_vehicle_age(df, 'vehicle_age')

    # 4) Ensure numeric types for certain columns if they exist
    int_cols = ['airbags','displacement','cylinder','length','width','gross_weight','ncap_rating']
    for c in int_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').astype('Int64')

    float_cols = ['subscription_length','vehicle_age','turning_radius']
    for c in float_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # 5) Handle missing values (minimal strategy)
    # At this stage we won't impute aggressively; we will record missing counts for downstream decisions
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        logger.info('Columns with missing values (sample):\n%s', missing.head(20).to_string())

    # 6) Keep or drop policy_id
    if 'policy_id' in df.columns:
        if not keep_policy_id:
            df.drop(columns=['policy_id'], inplace=True)
        else:
            # ensure as string
            df['policy_id'] = df['policy_id'].astype(str)

    # 7) Final housekeeping: reorder columns (policy_id first if present)
    cols = list(df.columns)
    if 'policy_id' in cols:
        cols.remove('policy_id')
        cols = ['policy_id'] + cols
        df = df[cols]

    logger.info('Preprocessing complete. Resulting shape: %s', df.shape)
    return df


def save_parquet(df: pd.DataFrame, out_path: Path):
    """Save dataframe to parquet (snappy) and also a CSV for convenience."""
    ensure_dirs(out_path)
    logger.info('Saving processed dataframe to: %s', out_path)
    df.to_parquet(out_path, engine='pyarrow', index=False)
    # also write a small CSV sample and a schema JSON
    sample_csv = out_path.parent / (out_path.stem + '_sample.csv')
    df.head(5000).to_csv(sample_csv, index=False)
    logger.info('Wrote sample CSV to: %s', sample_csv)


# -----------------------------
# CLI
# -----------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Data prep for HealthSync Claims Analytics')
    p.add_argument('--input', '-i', required=True, help='Path to input CSV file')
    p.add_argument('--output', '-o', required=True, help='Path to output parquet file')
    p.add_argument('--keep-id', action='store_true', help='Keep policy_id column (default True)')
    return p.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        logger.error('Input file does not exist: %s', input_path)
        sys.exit(1)

    df = load_csv(input_path)

    processed = preprocess(df, keep_policy_id=True)

    save_parquet(processed, output_path)

    logger.info('All done. Processed file: %s', output_path)


if __name__ == '__main__':
    main()
