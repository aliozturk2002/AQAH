# -*- coding: utf-8 -*-
"""Run the focused AQAH PM10 revision analyses from one script.

Run this script from the archive root with Python or press F5 in Spyder.
Station workbooks are beside the script. Stored forecast workbooks are in
reference_inputs/ or beside the script.

Required station workbooks
    Aliaga_Station_Data.xlsx, Bornova_Station_Data.xlsx, Menemen_Station_Data.xlsx
One of these ML forecast workbooks
    PM10_Future_1_3_6_24h_Forecast_Diagnostics.xlsx
    PM10_ML_Common_Issue_Time.xlsx
Optional SARIMAX forecast workbook
    PM10_SARIMAX_Diagnostics.xlsx

Output workbook: AQAH_Revision_Results/AQAH_Revision_Results.xlsx.
New training is limited to two fixed-parameter imputation strategies at the
1- and 24-hour horizons in Bornova. Each completed outer fold and final fit
is saved. Rerunning with the same script and inputs reuses completed stages.

Requires Python 3.10 or later and numpy, pandas, openpyxl, scikit-learn,
xgboost, lightgbm, threadpoolctl, filelock.
"""

from collections import OrderedDict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from typing import Dict, Mapping, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")

from filelock import FileLock, Timeout
from lightgbm import LGBMRegressor
import numpy as np
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor


NAMES = {"Aliaga": "Aliağa", "Bornova": "Bornova", "Menemen": "Menemen"}
HORIZONS = (1, 3, 6, 24)
SENSITIVITY_HORIZONS = (1, 24)
HOUR = pd.Timedelta(1, unit="h")
MIN_DAILY_HOURS = 18
DAILY_THRESHOLDS = (45.0, 50.0)
KEYS = ["Station", "Horizon_h", "Issue_Time", "Target_Time"]
ACTUAL = "Actual_PM10"
TREE_NAMES = ("ExtraTrees", "XGBoost", "LightGBM", "HistGB")
TREE_PREDICTIONS = [f"Pred_{model}" for model in TREE_NAMES]
STORED_ML_COLUMNS = [*TREE_PREDICTIONS, "Pred_Stacking", "Pred_Persistence"]
LAST_OBS = "Pred_Last_Observed"
SARIMAX = "Pred_SARIMAX"
ARMS = ("Frozen_Preholdout", "Fold_Specific")
STACK_COLUMNS = [f"Pred_Stacking_{arm}" for arm in ARMS]
ML_FILES = (
    ("PM10_ML_Common_Issue_Time.xlsx", "Test_Predictions_Common"),
    ("PM10_Future_1_3_6_24h_Forecast_Diagnostics.xlsx", "Test_Predictions"),
)
SARIMAX_FILE = "PM10_SARIMAX_Diagnostics.xlsx"
OUTPUT_DIR = "AQAH_Revision_Results"
OUTPUT_FILE = "AQAH_Revision_Results.xlsx"
PACKAGES = ("numpy", "pandas", "openpyxl", "scikit-learn", "xgboost", "lightgbm",
            "threadpoolctl", "filelock")


# Station workbook normalization and observed-value diagnostics

RANDOM_STATE = 42


CV_SPLITS = 5


MIN_MODEL_ROWS = 100


MIN_IMPUTE_OBS = 20


TARGET = "PM10"


OBSERVED_TARGET = "PM10_observed"


BASE_FEATURE_CANDIDATES = [
    "SO2",
    "CO",
    "NO2",
    "NOX",
    "NO",
    "O3",
    "Temp",
    "Humidity",
    "Pressure",
    "Windspeed",
    "Winddirection",
]


CYCLIC_FEATURE_CANDIDATES = [
    "Hour_sin",
    "Hour_cos",
    "DOW_sin",
    "DOW_cos",
    "DOY_sin",
    "DOY_cos",
    "WindDir_sin",
    "WindDir_cos",
    "Wind_u",
    "Wind_v",
]


COLUMN_ALIASES = {
    "time": "Timestamp",
    "Date": "Timestamp",
    "Datetime": "Timestamp",
    "temperature_2m": "Temp",
    "relative_humidity_2m": "Humidity",
    "surface_pressure": "Pressure",
    "windspeed_10m": "Windspeed",
    "wind_speed_10m": "Windspeed",
    "winddirection_10m": "Winddirection",
    "wind_direction_10m": "Winddirection",
    "NOx": "NOX",
}


NONNEGATIVE_COLUMNS = [
    "PM10",
    "SO2",
    "CO",
    "NO2",
    "NOX",
    "NO",
    "O3",
    "Humidity",
    "Pressure",
    "Windspeed",
]


def coerce_numeric(series: pd.Series) -> pd.Series:
    """Convert numeric strings, including decimal-comma values, to float."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def rename_known_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        old: new
        for old, new in COLUMN_ALIASES.items()
        if old in df.columns and new not in df.columns
    }
    # The archived station workbooks store timestamps in the first column.
    if "Timestamp" not in df.columns and "Timestamp" not in rename_map.values() and len(df.columns):
        first_column = df.columns[0]
        if (first_column not in {TARGET, *BASE_FEATURE_CANDIDATES}
                and not pd.api.types.is_numeric_dtype(df[first_column])):
            rename_map[first_column] = "Timestamp"
    return df.rename(columns=rename_map)


def load_and_clean_station(file_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load one station while retaining PM10 gaps for training-only imputation."""
    if not file_path.exists():
        raise FileNotFoundError(f"Station workbook not found: {file_path}")

    raw = rename_known_columns(pd.read_excel(file_path, engine="openpyxl"))
    if "Timestamp" not in raw.columns or TARGET not in raw.columns:
        raise KeyError(f"{file_path.name}: Timestamp and PM10 columns are required.")

    raw_rows = len(raw)
    raw["Timestamp"] = pd.to_datetime(raw["Timestamp"], errors="coerce").dt.floor("h")
    invalid_date_rows = int(raw["Timestamp"].isna().sum())
    raw = raw.dropna(subset=["Timestamp"]).copy()

    numeric_columns = [TARGET] + [
        column for column in BASE_FEATURE_CANDIDATES if column in raw.columns
    ]
    for column in numeric_columns:
        raw[column] = coerce_numeric(raw[column]).replace([np.inf, -np.inf], np.nan)

    for column in NONNEGATIVE_COLUMNS:
        if column in raw.columns:
            raw.loc[raw[column] < 0, column] = np.nan
    if "Humidity" in raw.columns:
        raw.loc[~raw["Humidity"].between(0, 100), "Humidity"] = np.nan
    if "Winddirection" in raw.columns:
        raw["Winddirection"] = raw["Winddirection"] % 360.0

    duplicate_mask = raw.duplicated(subset=["Timestamp"], keep=False)
    duplicate_hour_rows = int(duplicate_mask.sum())
    if duplicate_hour_rows:
        examples = (
            raw.loc[duplicate_mask, "Timestamp"]
            .drop_duplicates()
            .sort_values()
            .head(5)
            .dt.strftime("%Y-%m-%d %H:%M:%S")
            .tolist()
        )
        raise ValueError(
            f"{file_path.name}: Found {duplicate_hour_rows} duplicate rows after "
            f"normalizing timestamps to the hour. Examples: {examples}"
        )

    cleaned = raw.sort_values("Timestamp").reset_index(drop=True)
    cleaned[OBSERVED_TARGET] = cleaned[TARGET].copy()
    if len(cleaned) < MIN_MODEL_ROWS:
        raise ValueError(f"{file_path.name}: Only {len(cleaned)} rows have valid timestamps.")

    summary = {
        "Raw_rows": raw_rows,
        "Removed_invalid_date": invalid_date_rows,
        "Duplicate_hour_rows": duplicate_hour_rows,
        "Rows_after_date_filter": len(cleaned),
        "Observed_PM10_rows": int(cleaned[OBSERVED_TARGET].notna().sum()),
        "Missing_PM10_rows": int(cleaned[OBSERVED_TARGET].isna().sum()),
        "First_timestamp": cleaned["Timestamp"].min(),
        "Last_timestamp": cleaned["Timestamp"].max(),
    }
    return cleaned, summary


def add_cyclic_time_wind_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add issue-time cyclic and speed-weighted wind-direction features after imputation."""
    out = df.copy()
    dt = out["Timestamp"]
    hour = dt.dt.hour + dt.dt.minute / 60.0
    dow = dt.dt.dayofweek
    doy = dt.dt.dayofyear

    out["Hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["Hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["DOW_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["DOW_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["DOY_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["DOY_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    if "Winddirection" in out.columns:
        radians = np.deg2rad(out["Winddirection"] % 360.0)
        out["WindDir_sin"] = np.sin(radians)
        out["WindDir_cos"] = np.cos(radians)
        if "Windspeed" in out.columns:
            out["Wind_u"] = out["Windspeed"] * np.cos(radians)
            out["Wind_v"] = out["Windspeed"] * np.sin(radians)

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out


def constrain_imputed_values(values: np.ndarray, column: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if column in NONNEGATIVE_COLUMNS:
        values = np.clip(values, 0.0, None)
    if column == "Humidity":
        values = np.clip(values, 0.0, 100.0)
    if column == "Winddirection":
        values = values % 360.0
    return values


def fit_multivariate_imputer_state(
    train_df: pd.DataFrame,
    targets: Sequence[str],
    model,
) -> tuple[OrderedDict, list[dict]]:
    """Fit every target-specific imputer on one training block only."""
    working = train_df.copy()
    state = OrderedDict()
    audit_records = []

    for target in targets:
        observed = working[target].notna()
        observed_count = int(observed.sum())
        missing_before = int((~observed).sum())
        features = [
            column
            for column in working.columns
            if column != target and working[column].notna().sum() >= 2
        ]

        if observed_count < MIN_IMPUTE_OBS or not features:
            training_median = working.loc[observed, target].median()
            if pd.isna(training_median):
                raise ValueError(
                    f"{target}: No observed values for imputation in this training fold."
                )
            state[target] = {
                "method": "Training median fallback",
                "median": float(training_median),
                "features": [],
                "pipeline": None,
            }
            if missing_before:
                working.loc[~observed, target] = training_median
            method = "Training median fallback"
        else:
            target_pipeline = Pipeline(
                [
                    ("feature_imputer", SimpleImputer(strategy="median")),
                    ("regressor", clone(model)),
                ]
            )
            target_pipeline.fit(
                working.loc[observed, features],
                working.loc[observed, target],
            )
            state[target] = {
                "method": type(model).__name__,
                "median": None,
                "features": features,
                "pipeline": target_pipeline,
            }
            if missing_before:
                prediction = target_pipeline.predict(working.loc[~observed, features])
                working.loc[~observed, target] = constrain_imputed_values(
                    prediction, target
                )
            method = type(model).__name__

        audit_records.append(
            {
                "Variable": target,
                "Method": method,
                "Observed_train": observed_count,
                "Train_missing_before": missing_before,
                "Train_missing_after": int(working[target].isna().sum()),
            }
        )
    return state, audit_records


def apply_multivariate_imputer_state(
    frame: pd.DataFrame,
    state: OrderedDict,
) -> pd.DataFrame:
    """Apply an already-fitted state forward without refitting anything."""
    transformed = frame.copy()
    for target, target_state in state.items():
        missing = transformed[target].isna()
        if not missing.any():
            continue
        if target_state["pipeline"] is None:
            transformed.loc[missing, target] = target_state["median"]
        else:
            prediction = target_state["pipeline"].predict(
                transformed.loc[missing, target_state["features"]]
            )
            transformed.loc[missing, target] = constrain_imputed_values(
                prediction, target
            )
    return transformed


def file_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def station_q95(frame):
    boundary = frame.index[-1] - pd.DateOffset(years=1)
    q95 = frame.loc[frame.index < boundary, OBSERVED_TARGET].quantile(0.95)
    if not np.isfinite(q95):
        raise ValueError("The station has no observations for its pre-holdout Q95 threshold.")
    return q95


SEASONS = {m: ("DJF" if m in (12, 1, 2) else "MAM" if m in (3, 4, 5)
               else "JJA" if m in (6, 7, 8) else "SON") for m in range(1, 13)}


def catalog(series, mask):
    if len(series) != len(mask):
        raise ValueError("Run mask must have the same regular grid as the observations.")
    change = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    records = []
    for a, b in zip(change[::2], change[1::2]):
        values = series.iloc[a:b]
        records.append({"Start": values.index[0], "End": values.index[-1],
                        "Hours": b-a, "Maximum": values.max()})
    return pd.DataFrame(records, columns=["Start", "End", "Hours", "Maximum"])


def coverage(frame, by):
    counts = frame.groupby(by, observed=True).agg(
        Clock_Hours=(OBSERVED_TARGET, "size"), Valid_PM10=(OBSERVED_TARGET, "count"), High_Q95=("High_Q95", "sum"),
        Mean_PM10=(OBSERVED_TARGET, "mean"),
    ).reset_index()
    counts["Missing_PM10"] = counts.Clock_Hours - counts.Valid_PM10
    counts["Missing_Percent"] = counts.Missing_PM10 / counts.Clock_Hours * 100
    counts["Q95_Percent_of_Valid"] = (counts.High_Q95
                                     / counts.Valid_PM10.replace(0,np.nan) * 100)
    return counts


# Concentration scores and calendar-day bootstrap

BOOTSTRAP_REPLICATES = 5000


BOOTSTRAP_SEED = 42


BOOTSTRAP_CI_PERCENT = 95.0


HIGHER_IS_BETTER: Mapping[str, bool] = {
    "Sensitivity_Recall_POD": True,
    "Specificity": True,
    "Precision_PPV": True,
    "F1": True,
    "Balanced_Accuracy": True,
    "Critical_Success_Index_CSI": True,
    "False_Alarm_Ratio_FAR": False,
    "Accuracy": True,
    "Matthews_Correlation_MCC": True,
}


BOOTSTRAP_METRICS: Tuple[str, ...] = tuple(HIGHER_IS_BETTER)


def _safe_divide(numerator: np.ndarray | float, denominator: np.ndarray | float):
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.divide(num, den, out=np.full(np.broadcast(num, den).shape, np.nan), where=den != 0)
    return float(result) if result.ndim == 0 else result


def _metrics_from_counts(
    tp: np.ndarray | float,
    fp: np.ndarray | float,
    fn: np.ndarray | float,
    tn: np.ndarray | float,
) -> Dict[str, np.ndarray | float]:
    tp_arr = np.asarray(tp, dtype=float)
    fp_arr = np.asarray(fp, dtype=float)
    fn_arr = np.asarray(fn, dtype=float)
    tn_arr = np.asarray(tn, dtype=float)
    total = tp_arr + fp_arr + fn_arr + tn_arr
    recall = _safe_divide(tp_arr, tp_arr + fn_arr)
    specificity = _safe_divide(tn_arr, tn_arr + fp_arr)
    precision = _safe_divide(tp_arr, tp_arr + fp_arr)
    f1 = _safe_divide(2 * tp_arr, 2 * tp_arr + fp_arr + fn_arr)
    balanced = (np.asarray(recall) + np.asarray(specificity)) / 2.0
    csi = _safe_divide(tp_arr, tp_arr + fp_arr + fn_arr)
    far = _safe_divide(fp_arr, tp_arr + fp_arr)
    frequency_bias = _safe_divide(tp_arr + fp_arr, tp_arr + fn_arr)
    accuracy = _safe_divide(tp_arr + tn_arr, total)
    mcc_denom = np.sqrt(
        (tp_arr + fp_arr) * (tp_arr + fn_arr) * (tn_arr + fp_arr) * (tn_arr + fn_arr)
    )
    mcc = _safe_divide(tp_arr * tn_arr - fp_arr * fn_arr, mcc_denom)
    return {
        "Sensitivity_Recall_POD": recall,
        "Specificity": specificity,
        "Precision_PPV": precision,
        "F1": f1,
        "Balanced_Accuracy": balanced,
        "Critical_Success_Index_CSI": csi,
        "False_Alarm_Ratio_FAR": far,
        "Frequency_Bias": frequency_bias,
        "Accuracy": accuracy,
        "Matthews_Correlation_MCC": mcc,
    }


def _stable_rng(*parts: object) -> np.random.Generator:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], byteorder="little", signed=False)
    seed_sequence = np.random.SeedSequence([BOOTSTRAP_SEED, offset & 0xFFFFFFFF])
    return np.random.default_rng(seed_sequence)


def _point_event_metrics(
    frame: pd.DataFrame, actual_column: str, prediction_column: str, threshold: float
) -> Dict[str, float | int]:
    valid = frame[[actual_column, prediction_column]].apply(pd.to_numeric, errors="coerce").dropna()
    actual = valid[actual_column].to_numpy(float)
    prediction = valid[prediction_column].to_numpy(float)
    observed = actual >= threshold
    forecast = prediction >= threshold
    tp = int(np.sum(observed & forecast))
    fp = int(np.sum(~observed & forecast))
    fn = int(np.sum(observed & ~forecast))
    tn = int(np.sum(~observed & ~forecast))
    metrics = {key: float(value) for key, value in _metrics_from_counts(tp, fp, fn, tn).items()}
    metrics.update(
        {
            "N": int(len(valid)),
            "Observed_Events": int(observed.sum()),
            "Predicted_Events": int(forecast.sum()),
            "True_Positive_TP": tp,
            "False_Positive_FP": fp,
            "False_Negative_FN": fn,
            "True_Negative_TN": tn,
            "Observed_Event_Prevalence": float(observed.mean()) if len(observed) else np.nan,
            "Predicted_Event_Rate": float(forecast.mean()) if len(forecast) else np.nan,
        }
    )
    if len(valid) and np.unique(observed).size == 2:
        metrics["ROC_AUC_Continuous_Forecast"] = float(roc_auc_score(observed, prediction))
        metrics["Average_Precision_Continuous_Forecast"] = float(
            average_precision_score(observed, prediction)
        )
    else:
        metrics["ROC_AUC_Continuous_Forecast"] = np.nan
        metrics["Average_Precision_Continuous_Forecast"] = np.nan
    return metrics


def _day_confusion_counts(
    frame: pd.DataFrame,
    actual_column: str,
    prediction_column: str,
    threshold: float,
    block_column: str,
) -> pd.DataFrame:
    valid = frame[[block_column, actual_column, prediction_column]].copy()
    valid[actual_column] = pd.to_numeric(valid[actual_column], errors="coerce")
    valid[prediction_column] = pd.to_numeric(valid[prediction_column], errors="coerce")
    valid = valid.dropna(subset=[block_column, actual_column, prediction_column])
    observed = valid[actual_column].to_numpy(float) >= threshold
    forecast = valid[prediction_column].to_numpy(float) >= threshold
    valid["TP"] = observed & forecast
    valid["FP"] = ~observed & forecast
    valid["FN"] = observed & ~forecast
    valid["TN"] = ~observed & ~forecast
    return valid.groupby(block_column, sort=True)[["TP", "FP", "FN", "TN"]].sum().astype(int)


def _bootstrap_metric_distributions(
    day_counts: pd.DataFrame, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    if BOOTSTRAP_REPLICATES <= 0 or len(day_counts) < 2:
        return {metric: np.array([], dtype=float) for metric in BOOTSTRAP_METRICS}
    values = day_counts[["TP", "FP", "FN", "TN"]].to_numpy(dtype=np.int64)
    n_blocks = len(values)
    output = {metric: np.full(BOOTSTRAP_REPLICATES, np.nan) for metric in BOOTSTRAP_METRICS}
    chunk_size = min(500, BOOTSTRAP_REPLICATES)
    start = 0
    while start < BOOTSTRAP_REPLICATES:
        size = min(chunk_size, BOOTSTRAP_REPLICATES - start)
        indices = rng.integers(0, n_blocks, size=(size, n_blocks))
        totals = values[indices].sum(axis=1)
        metrics = _metrics_from_counts(
            totals[:, 0], totals[:, 1], totals[:, 2], totals[:, 3]
        )
        for metric in BOOTSTRAP_METRICS:
            output[metric][start : start + size] = np.asarray(metrics[metric], dtype=float)
        start += size
    return output


def _percentile_interval(values: np.ndarray) -> Tuple[float, float, int]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return np.nan, np.nan, 0
    alpha = (100.0 - BOOTSTRAP_CI_PERCENT) / 2.0
    low, high = np.percentile(finite, [alpha, 100.0 - alpha])
    return float(low), float(high), int(len(finite))


def _evaluate_group(
    frame: pd.DataFrame,
    actual_column: str,
    prediction_column: str,
    threshold: float,
    block_column: str,
    bootstrap_key: Sequence[object],
    calculate_ci: bool,
) -> Dict[str, object]:
    record: Dict[str, object] = _point_event_metrics(
        frame, actual_column, prediction_column, threshold
    )
    record["Calendar_Day_Blocks"] = int(frame[block_column].nunique())
    record["Bootstrap_Replicates_Requested"] = int(BOOTSTRAP_REPLICATES if calculate_ci else 0)
    distributions: Dict[str, np.ndarray] = {}
    if calculate_ci:
        day_counts = _day_confusion_counts(
            frame, actual_column, prediction_column, threshold, block_column
        )
        distributions = _bootstrap_metric_distributions(
            day_counts, _stable_rng(*bootstrap_key)
        )
    for metric in BOOTSTRAP_METRICS:
        values = distributions.get(metric, np.array([], dtype=float))
        low, high, valid_reps = _percentile_interval(values)
        record[f"{metric}_CI_Lower"] = low
        record[f"{metric}_CI_Upper"] = high
        record[f"{metric}_Bootstrap_Valid_Reps"] = valid_reps
    return record


def errors(y, p):
    e = p - y
    n = len(y)
    v = ((y - y.mean()) ** 2).sum()
    return {"N": n, "RMSE": np.sqrt((e ** 2).mean()), "MAE": e.abs().mean(),
            "Bias": e.mean(), "R2": 1 - (e ** 2).sum() / v if n >= 2 and v else np.nan}


def pair_effect(frame, name, a, b, q, block_time):
    """Paired day bootstrap for RMSE, MAE, and CSI differences."""
    f = frame[[block_time, "Actual_PM10", a, b]].dropna().copy()
    if f.empty:
        return []
    f["Day"] = f[block_time].dt.normalize()
    truth = f.Actual_PM10.ge(q)
    for side, col in [("A", a), ("B", b)]:
        error = f[col] - f.Actual_PM10
        hit = f[col].ge(q)
        f[f"{side}_SE"] = error ** 2
        f[f"{side}_AE"] = error.abs()
        f[f"{side}_TP"] = truth & hit
        f[f"{side}_Union"] = truth | hit
    f["N"] = 1
    blocks = f.groupby("Day").sum(numeric_only=True)
    fields = ["N", "A_SE", "A_AE", "A_TP", "A_Union",
              "B_SE", "B_AE", "B_TP", "B_Union"]
    values = blocks[fields].to_numpy(dtype=float)

    def deltas(totals):
        n, a_se, a_ae, a_tp, a_union, b_se, b_ae, b_tp, b_union = totals.T
        return np.vstack((np.sqrt(a_se/n) - np.sqrt(b_se/n), (a_ae-b_ae)/n,
                          _safe_divide(a_tp,a_union)
                          - _safe_divide(b_tp,b_union))).T

    point = deltas(values.sum(axis=0, keepdims=True))[0]
    rng = _stable_rng(name, block_time, q)
    boot = []
    if len(values) >= 2:
        outstanding = BOOTSTRAP_REPLICATES
        while outstanding:
            n = min(256, outstanding)
            sampled = values[rng.integers(len(values), size=(n, len(values)))].sum(axis=1)
            boot.append(deltas(sampled))
            outstanding -= n
    intervals = np.concatenate(boot) if boot else np.empty((0, 3))
    records = []
    for j, metric in enumerate(("RMSE", "MAE", "CSI")):
        low, high, valid = _percentile_interval(intervals[:, j])
        if metric == "CSI" and not truth.any():
            low, high, valid = np.nan, np.nan, 0
            point[j] = np.nan
        records.append({"Comparison_A_minus_B": name, "Metric": metric,
                        "Estimate": point[j], "CI_Lower": low, "CI_Upper": high,
                        "Valid_Bootstraps": valid, "Matched_N": len(f),
                        "Calendar_Days": len(blocks), "Observed_Events": int(truth.sum())})
    return records


def event_summary(g, model_columns, thresholds, metadata):
    # One common target sample for every model being ranked in this group.
    valid = g.dropna(subset=["Actual_PM10", *model_columns])
    for threshold in thresholds:
        for model in model_columns:
            if valid.empty:
                continue
            result = _evaluate_group(
                valid, "Actual_PM10", model, threshold, "Day",
                [*metadata.values(), model, threshold], calculate_ci=True,
            )
            yield {**metadata, "Model": model.removeprefix("Pred_").removesuffix("_right"),
                   "Threshold_ug_m3": threshold, **result}


def excel_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, str):
        return value[:32767]
    return value


# Input compatibility and comparisons using the submitted forecasts.


def find_inputs(folder):
    station_paths = {station: folder / f"{station}_Station_Data.xlsx" for station in NAMES}
    missing = [path.name for path in station_paths.values() if not path.is_file()]
    if missing:
        joined = "\n  ".join(missing)
        raise FileNotFoundError(f"Missing station workbooks:\n  {joined}\nFolder: {folder}")
    forecast_folders = (folder, folder / "reference_inputs")
    ml_candidates = (
        (directory / filename, sheet)
        for directory in forecast_folders
        for filename, sheet in ML_FILES
    )
    ml_input = next(((path, sheet) for path, sheet in ml_candidates if path.is_file()), None)
    if ml_input is None:
        joined = "\n  ".join(filename for filename, _ in ML_FILES)
        raise FileNotFoundError(
            f"One of these stored ML forecast workbooks is required:\n  {joined}"
            f"\nSearched {folder} and {forecast_folders[1]}."
        )
    ml_path, ml_sheet = ml_input
    sarimax_candidates = (directory / SARIMAX_FILE for directory in forecast_folders)
    sarimax_path = next((path for path in sarimax_candidates if path.is_file()), None)
    return station_paths, ml_path, ml_sheet, sarimax_path


def load_stations(paths):
    stations, records = {}, []
    for station, path in paths.items():
        print(f"Reading {path.name}", flush=True)
        frame, summary = load_and_clean_station(path)
        frame = frame.set_index("Timestamp")
        index = pd.date_range(frame.index[0], frame.index[-1], freq="h", name="Timestamp")
        stations[station] = frame.reindex(index)
        records.append({"Role": "Station data", "Station": NAMES[station], "File": path.name,
                        "Sheet": "First worksheet", "SHA256": file_sha256(path),
                        **summary, "Missing_clock_hours": len(index) - len(frame)})
    return stations, records


def load_predictions(path, sheet, prediction_columns):
    print(f"Reading {path.name} | {sheet}", flush=True)
    columns = [*KEYS, ACTUAL, *prediction_columns]
    try:
        records = pd.read_excel(path, sheet_name=sheet, engine="openpyxl", usecols=columns)
    except ValueError as exc:
        raise ValueError(f"{path.name} / {sheet}: {exc}") from exc
    if records.empty:
        raise ValueError(f"{path.name} / {sheet}: No forecast rows.")
    records["Station"] = records.Station.astype(str).str.strip().replace({"Aliağa": "Aliaga"})
    records["Horizon_h"] = pd.to_numeric(records.Horizon_h, errors="raise")
    for key in ("Issue_Time", "Target_Time"):
        records[key] = pd.to_datetime(records[key], errors="raise")
    if (records[KEYS].isna().any().any() or set(records.Station) != set(NAMES)
            or set(records.Horizon_h) != set(HORIZONS)):
        raise ValueError(f"{path.name}: Valid forecast keys are required for all three stations and four horizons.")
    if records.duplicated(KEYS).any():
        raise ValueError(f"{path.name}: Duplicate station, horizon, and timestamp keys.")
    delays = records.Target_Time - records.Issue_Time
    if not delays.eq(pd.to_timedelta(records.Horizon_h, unit="h")).all():
        raise ValueError(f"{path.name}: Target time must equal issue time plus the forecast horizon.")
    for col in [ACTUAL, *prediction_columns]:
        records[col] = pd.to_numeric(records[col], errors="raise")
    return records[columns]


def common_forecasts(stations, ml, sarimax):
    """Confirm the full sample of observed targets on the submitted common calendar."""
    groups, audit = {}, []
    for station, frame in stations.items():
        observed = frame[OBSERVED_TARGET]
        start = frame.index[-1] - pd.DateOffset(years=1)
        stop = frame.index[-1] - max(HORIZONS) * HOUR
        issue_grid = pd.date_range(start, stop, freq="h")
        if issue_grid.empty:
            raise ValueError(f"{NAMES[station]}: The common test calendar is empty.")
        for horizon in HORIZONS:
            target_grid = issue_grid + horizon * HOUR
            expected_actual = observed.reindex(target_grid).dropna()
            expected = pd.DatetimeIndex(expected_actual.index)
            old = ml.loc[ml.Station.eq(station) & ml.Horizon_h.eq(horizon)
                         & ml.Issue_Time.between(start, stop)].sort_values("Issue_Time").copy()
            realized = pd.DatetimeIndex(old.Target_Time)
            if not realized.equals(expected):
                missing = expected.difference(realized)
                unexpected = realized.difference(expected)
                raise ValueError(
                    f"{NAMES[station]} {horizon} h: Stored ML forecasts and station data disagree "
                    f"on the common test window. Missing targets: {len(missing)}. "
                    f"Unexpected targets: {len(unexpected)}. Use the workbooks from the study."
                )
            if old.empty or not np.allclose(old[ACTUAL], expected_actual, rtol=0.0, atol=1e-8):
                raise ValueError(f"{NAMES[station]} {horizon} h: Stored ML targets do not match measured PM₁₀.")
            if not np.isfinite(old[STORED_ML_COLUMNS].to_numpy(dtype=float)).all():
                raise ValueError(f"{NAMES[station]} {horizon} h: Stored ML forecasts contain missing values.")

            issue_times = pd.DatetimeIndex(old.Issue_Time)
            issue_pm = observed.reindex(issue_times).to_numpy(dtype=float)
            current_is_observed = np.isfinite(issue_pm)
            if not np.allclose(old.loc[current_is_observed, "Pred_Persistence"],
                               issue_pm[current_is_observed], rtol=0.0, atol=1e-8):
                raise ValueError(f"{NAMES[station]} {horizon} h: Stored persistence does not match PM₁₀ at measured issue hours.")
            old["Issue_PM10_Status"] = np.where(current_is_observed, "Observed", "Imputed")
            old["Observed_PM10_at_Issue"] = issue_pm
            old[LAST_OBS] = observed.ffill().reindex(issue_times).to_numpy(dtype=float)
            last_time = pd.Series(frame.index, index=frame.index).where(observed.notna()).ffill()
            elapsed = issue_times - pd.DatetimeIndex(last_time.reindex(issue_times))
            old["Last_Observed_Age_h"] = elapsed / HOUR
            if not np.isfinite(old[LAST_OBS].to_numpy(dtype=float)).all():
                raise ValueError(f"{NAMES[station]} {horizon} h: A forecast issue time has no PM₁₀ measurement at or before it.")

            if sarimax is not None:
                baseline = sarimax.loc[sarimax.Station.eq(station) & sarimax.Horizon_h.eq(horizon)
                                       & sarimax.Issue_Time.between(start, stop)].sort_values("Issue_Time")
                if (not pd.DatetimeIndex(baseline.Target_Time).equals(expected)
                        or not np.allclose(baseline[ACTUAL], expected_actual, rtol=0.0, atol=1e-8)
                        or not np.isfinite(baseline[SARIMAX].to_numpy(dtype=float)).all()):
                    raise ValueError(f"{NAMES[station]} {horizon} h: SARIMAX forecasts do not cover the same targets.")
                old = old.merge(baseline[[*KEYS, SARIMAX]], on=KEYS, validate="one_to_one", sort=False)
            groups[station, horizon] = old.reset_index(drop=True)
            missing_age = old.loc[~current_is_observed, "Last_Observed_Age_h"]
            audit.append({
                "Station": NAMES[station], "Horizon_h": horizon,
                "Common_Issue_Start": start, "Common_Issue_End": stop,
                "Common_Clock_Hours": len(issue_grid),
                "Unavailable_Target_Hours": len(issue_grid) - len(old),
                "Matched_Observed_Targets": len(old),
                "Observed_At_Issue": int(current_is_observed.sum()),
                "Imputed_At_Issue": int((~current_is_observed).sum()),
                "Imputed_At_Issue_Percent": (~current_is_observed).mean() * 100,
                "Missing_Issue_Median_Age_h": missing_age.median() if len(missing_age) else np.nan,
                "Missing_Issue_P95_Age_h": missing_age.quantile(.95) if len(missing_age) else np.nan,
                "Matches_Station_PM10": True, "SARIMAX_Included": sarimax is not None,
            })
    return groups, pd.DataFrame(audit)


def analyze_forecasts(groups, thresholds):
    hourly_errors, persistence_effects, hourly_events, daily_events, daily_rows = [], [], [], [], []
    for (station, horizon), group in groups.items():
        print(f"Evaluating stored forecasts: {NAMES[station]} | {horizon} h", flush=True)
        meta = {"Station": NAMES[station], "Horizon_h": horizon}
        columns = [*STORED_ML_COLUMNS, LAST_OBS]
        if SARIMAX in group:
            columns.append(SARIMAX)
        q95 = thresholds[station]
        subsets = [("All", group)]
        subsets.extend((status, group.loc[group.Issue_PM10_Status.eq(status)])
                       for status in ("Observed", "Imputed"))
        for status, rows in subsets:
            for col in columns:
                hourly_errors.append({
                    **meta, "Issue_PM10_Status": status, "Model": col.removeprefix("Pred_"),
                    **errors(rows[ACTUAL], rows[col]),
                })
            for change in pair_effect(rows, "Last_Observed minus AQAH_Persistence",
                                      LAST_OBS, "Pred_Persistence", q95, "Issue_Time"):
                persistence_effects.append({**meta, "Issue_PM10_Status": status,
                                            "Bootstrap_Day": "Issue calendar day",
                                            "Q95_ug_m3": q95, **change})
        paired = group.assign(Day=group.Target_Time.dt.normalize())
        hourly_events.extend(event_summary(paired, columns, [q95], meta))
        by_day = paired.groupby("Day", sort=True)
        daily = by_day[[ACTUAL, *columns]].mean()
        daily["Matched_Hours"] = by_day.size()
        daily["Meets_18h_Rule"] = daily.Matched_Hours.ge(MIN_DAILY_HOURS)
        daily = daily.reset_index().assign(**meta)
        daily_rows.append(daily[["Station", "Horizon_h", "Day", "Matched_Hours",
                                "Meets_18h_Rule", ACTUAL, *columns]])
        daily_events.extend(event_summary(daily.loc[daily.Meets_18h_Rule], columns,
                                          DAILY_THRESHOLDS, meta))
    return {
        "Hourly_Errors": pd.DataFrame(hourly_errors),
        "Persistence_Paired_Comparison": pd.DataFrame(persistence_effects),
        "Hourly_Q95": pd.DataFrame(hourly_events),
        "Daily_45_50": pd.DataFrame(daily_events),
        "Daily_Paired_Means": pd.concat(daily_rows, ignore_index=True),
    }


def station_tables(stations, thresholds):
    monthly, seasonal, annual = [], [], []
    for station, frame in stations.items():
        label, q95 = NAMES[station], thresholds[station]
        boundary = frame.index[-1] - pd.DateOffset(years=1)
        phase = np.where(frame.index < boundary, "Preholdout", "Holdout")
        # December belongs to the following DJF when a winter year is identified.
        diagnosed = frame.assign(
            Month=frame.index.strftime("%Y-%m"), Season=frame.index.month.map(SEASONS),
            Season_Year=frame.index.year + (frame.index.month == 12),
            Phase=phase, High_Q95=frame[OBSERVED_TARGET].ge(q95),
        )
        monthly.append(coverage(diagnosed, ["Phase", "Month"]).assign(Station=label, Q95_ug_m3=q95))
        seasonal.append(coverage(diagnosed, ["Phase", "Season_Year", "Season"]).assign(
            Station=label, Q95_ug_m3=q95))
        window_start = boundary
        window_stop = frame.index[-1] + HOUR
        for offset in range(8):
            covered = diagnosed.loc[(diagnosed.index >= window_start) & (diagnosed.index < window_stop)]
            period = "Holdout" if offset == 0 else f"Preholdout_minus_{offset}y"
            annual.append(coverage(covered.assign(Period=period), ["Period"]).assign(
                Station=label, Q95_ug_m3=q95, From_Time=covered.index[0],
                To_Time=covered.index[-1], Start_Clipped=covered.index[0] > window_start,
            ))
            if window_start <= frame.index[0]:
                break
            window_stop = window_start
            window_start = boundary - pd.DateOffset(years=offset + 1)

    menemen = stations["Menemen"]
    q95 = thresholds["Menemen"]
    boundary = menemen.index[-1] - pd.DateOffset(years=1)
    holdout = menemen.loc[boundary:, OBSERVED_TARGET]
    peak = holdout.idxmax()
    episodes = catalog(holdout, holdout.ge(q95))
    event = episodes.loc[episodes.Start.le(peak) & episodes.End.ge(peak)].copy()
    event = event.assign(Station="Menemen", Peak_Time=peak, Q95_ug_m3=q95)
    event["Peak_PM10_ug_m3"] = holdout.loc[peak]
    event["Window_Hours_Each_Side"] = 48
    window = pd.date_range(peak - 48 * HOUR, peak + 48 * HOUR, freq="h", name="Timestamp")
    neighbors = []
    weather = ["Temp", "Humidity", "Pressure", "Windspeed", "Winddirection"]
    for station, frame in stations.items():
        near = frame.reindex(window)[[OBSERVED_TARGET, *[var for var in weather if var in frame]]]
        near = near.assign(
            Station=NAMES[station], Hours_from_Menemen_Peak=(window - peak) / HOUR,
            Station_Q95_ug_m3=thresholds[station],
            PM10_Observed=near[OBSERVED_TARGET].notna(),
            Above_Station_Q95=near[OBSERVED_TARGET].ge(thresholds[station]).where(
                near[OBSERVED_TARGET].notna()),
        )
        neighbors.append(near.rename(columns={OBSERVED_TARGET: "Observed_PM10_ug_m3"}).reset_index())
    return {
        "Monthly_Missingness": pd.concat(monthly, ignore_index=True),
        "Seasonal_Missingness": pd.concat(seasonal, ignore_index=True),
        "Annual_Q95": pd.concat(annual, ignore_index=True),
        "Menemen_Peak_Event": event,
        "Menemen_Peak_Window": pd.concat(neighbors, ignore_index=True),
    }


# Bornova sensitivity study. Only the OOF imputer fit information changes.


def sensitivity_models():
    return OrderedDict([
        ("ExtraTrees", ExtraTreesRegressor(n_estimators=120, max_depth=16, min_samples_leaf=2,
                                           random_state=RANDOM_STATE, n_jobs=1)),
        ("XGBoost", XGBRegressor(n_estimators=180, max_depth=5, learning_rate=.05,
                                 subsample=.9, colsample_bytree=.9, tree_method="hist",
                                 objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=1)),
        ("LightGBM", LGBMRegressor(n_estimators=180, max_depth=6, num_leaves=31,
                                    learning_rate=.05, verbosity=-1,
                                    random_state=RANDOM_STATE, n_jobs=1)),
        ("HistGB", HistGradientBoostingRegressor(max_iter=150, max_depth=6,
                                                 learning_rate=.08, early_stopping=False,
                                                 random_state=RANDOM_STATE)),
    ])


def sensitivity_imputer():
    # Same algorithm family as the submitted Bornova imputer, with a fixed tree count.
    return ExtraTreesRegressor(n_estimators=100, min_samples_split=10, max_depth=10,
                               random_state=RANDOM_STATE, n_jobs=1)


def completed_stage(folder, name, expected_shape, calculate, message):
    """An atomic numeric checkpoint. Interruption leaves earlier stages readable."""
    path = folder / f"{name}.npz"
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as saved:
                values = saved["values"]
                audit = json.loads(saved["audit_json"].item())
            if values.shape != expected_shape or not np.isfinite(values).all():
                raise ValueError("Unexpected checkpoint shape or values.")
            if not isinstance(audit, list) or not all(isinstance(row, dict) for row in audit):
                raise ValueError("Invalid checkpoint audit records.")
        except (OSError, ValueError, TypeError, KeyError, EOFError):
            print(f"  Checkpoint could not be read. Recomputing {name}.", flush=True)
        else:
            print(f"  Reused checkpoint: {message}", flush=True)
            return values, audit

    print(f"  Started: {message}", flush=True)
    values, audit = calculate()
    if values.shape != expected_shape or not np.isfinite(values).all():
        raise ValueError(f"{message}: Unexpected prediction shape or values.")
    with TemporaryDirectory(dir=folder) as temp:
        stage_path = Path(temp) / path.name
        np.savez_compressed(stage_path, values=values, audit_json=json.dumps(audit))
        os.replace(stage_path, path)
    print(f"  Completed and saved: {message}", flush=True)
    return values, audit


def imputed_matrix(raw, fit_times, apply_times):
    predictors = [TARGET, *BASE_FEATURE_CANDIDATES]
    pollutant_inputs = predictors[:7]
    fit_rows = raw.loc[fit_times, predictors]
    state, audit = fit_multivariate_imputer_state(fit_rows, pollutant_inputs, sensitivity_imputer())
    complete = apply_multivariate_imputer_state(raw.loc[apply_times, predictors], state)
    complete.insert(0, "Timestamp", complete.index)
    complete = add_cyclic_time_wind_features(complete)
    return complete[[*predictors, *CYCLIC_FEATURE_CANDIDATES]].to_numpy(dtype=float), audit


def predict_trees(models, train_x, y, evaluation_x):
    # Using the same clipping convention in both arms and in final stacking.
    columns = []
    for name, template in models.items():
        model = clone(template)
        # LightGBM tracks column names even when fit with a NumPy array.
        if name == "LightGBM":
            columns_names = [TARGET, *BASE_FEATURE_CANDIDATES, *CYCLIC_FEATURE_CANDIDATES]
            training_values = pd.DataFrame(train_x, columns=columns_names)
            evaluation_values = pd.DataFrame(evaluation_x, columns=columns_names)
        else:
            training_values, evaluation_values = train_x, evaluation_x
        model.fit(training_values, y)
        columns.append(np.clip(model.predict(evaluation_values), 0.0, None))
    return np.column_stack(columns)


def train_sensitivity_horizon(raw, old, horizon, checkpoint_root, context):
    metadata = {"Station": "Bornova", "Horizon_h": horizon}
    test_origin = raw.index[-1] - pd.DateOffset(years=1)
    issue_times = raw.index[:-horizon]
    target_times = issue_times + horizon * HOUR
    y = raw.loc[target_times, OBSERVED_TARGET].to_numpy(dtype=float)
    eligible = (target_times < test_origin) & np.isfinite(y)
    issue_times, target_times, y = issue_times[eligible], target_times[eligible], y[eligible]
    test_times = pd.DatetimeIndex(old.Issue_Time)
    if len(issue_times) < MIN_MODEL_ROWS * (CV_SPLITS + 1) or test_times.empty:
        raise ValueError(f"Bornova {horizon} h: Insufficient data for the training and test split.")
    if target_times[-1] >= test_times[0]:
        raise ValueError(f"Bornova {horizon} h: The last training target overlaps the test issue period.")

    identification = hashlib.sha256(context.encode("utf-8"))
    identification.update(pd.util.hash_pandas_object(old[[*KEYS, ACTUAL]], index=False)
                          .to_numpy(dtype=np.uint64).tobytes())
    folder = checkpoint_root / identification.hexdigest()[:24] / f"Bornova_{horizon}h"
    folder.mkdir(parents=True, exist_ok=True)
    combined_times = issue_times.append(test_times)
    num_features = 1 + len(BASE_FEATURE_CANDIDATES) + len(CYCLIC_FEATURE_CANDIDATES)
    frozen, final_imputation = completed_stage(
        folder, "Shared_Final_Imputation", (len(combined_times), num_features),
        lambda: imputed_matrix(raw, issue_times, combined_times),
        f"Bornova {horizon} h | shared final imputation",
    )

    models = sensitivity_models()
    n_models = len(models)
    oof = np.full((len(issue_times), len(ARMS) * n_models), np.nan)
    imputation_audit = [{**metadata, "Stage": "Final and frozen OOF", "Fold": None,
                         "Imputer_Fit_First_Issue": issue_times[0],
                         "Imputer_Fit_Last_Issue": issue_times[-1],
                         "Imputer_Fit_Rows": len(issue_times), **row} for row in final_imputation]
    split_audit = []
    oof_scores = []
    time_series_cv = TimeSeriesSplit(n_splits=CV_SPLITS)
    for fold, (train, validation) in enumerate(time_series_cv.split(issue_times), start=1):
        first_issue = issue_times[validation[0]]
        purge_ok = target_times[train] < first_issue
        purge_rows = int((~purge_ok).sum())
        train = train[purge_ok]
        if len(train) < MIN_MODEL_ROWS or target_times[train[-1]] >= first_issue:
            raise ValueError(f"Bornova {horizon} h, outer fold {fold}: Training and validation times could not be separated.")

        def calculate_fold():
            fold_times = issue_times[train].append(issue_times[validation])
            specific, fold_audit = imputed_matrix(raw, issue_times[train], fold_times)
            shared_y = y[train]
            frozen_predictions = predict_trees(models, frozen[train], shared_y, frozen[validation])
            specific_predictions = predict_trees(models, specific[:len(train)], shared_y,
                                                  specific[len(train):])
            return np.column_stack((frozen_predictions, specific_predictions)), fold_audit

        predictions, fold_imputation = completed_stage(
            folder, f"Outer_Fold_{fold:02d}", (len(validation), len(ARMS) * n_models),
            calculate_fold, f"Bornova {horizon} h | outer fold {fold}/{CV_SPLITS}",
        )
        oof[validation] = predictions
        imputation_audit.extend(
            {**metadata, "Stage": "Fold-Specific OOF", "Fold": fold,
             "Imputer_Fit_First_Issue": issue_times[train[0]],
             "Imputer_Fit_Last_Issue": issue_times[train[-1]],
             "Imputer_Fit_Rows": len(train), **row} for row in fold_imputation
        )
        for arm, imputer_end in zip(ARMS, [issue_times[-1], issue_times[train[-1]]]):
            split_audit.append({
                **metadata, "Stage": "OOF", "Imputation": arm, "Fold": fold,
                "Training_First_Issue": issue_times[train[0]],
                "Training_Last_Issue": issue_times[train[-1]],
                "Training_Last_Target": target_times[train[-1]], "Evaluation_First_Issue": first_issue,
                "Evaluation_Last_Target": target_times[validation[-1]],
                "Target_Gap_h": (first_issue - target_times[train[-1]]) / HOUR,
                "Training_Targets_Strictly_Before_Evaluation": True,
                "Imputer_Last_Issue": imputer_end, "Imputer_Is_Past_Only": imputer_end < first_issue,
                "Purged_Training_Rows": purge_rows, "Training_Rows": len(train),
                "Evaluation_Rows": len(validation),
            })
        for j, arm in enumerate(ARMS):
            for m, model_name in enumerate(models):
                oof_scores.append({
                    **metadata, "Fold": fold, "Imputation": arm, "Model": model_name,
                    **errors(pd.Series(y[validation]), pd.Series(predictions[:, j * n_models + m])),
                })

    test_base, _ = completed_stage(
        folder, "Final_Trees", (len(test_times), n_models),
        lambda: (predict_trees(models, frozen[:len(issue_times)], y, frozen[len(issue_times):]), []),
        f"Bornova {horizon} h | shared final tree models",
    )
    scored = old[[*KEYS, ACTUAL, "Issue_PM10_Status"]].copy()
    scored[TREE_PREDICTIONS] = test_base
    usable_oof = np.isfinite(oof).all(axis=1)
    weights = []
    for j, arm in enumerate(ARMS):
        oof_base = oof[usable_oof, j * n_models:(j + 1) * n_models]
        stacker = Ridge(alpha=1.0).fit(oof_base, y[usable_oof])
        scored[STACK_COLUMNS[j]] = np.maximum(stacker.predict(test_base), 0.0)
        weights.append({**metadata, "Imputation": arm, "Ridge_Alpha": 1.0,
                        "Fit_OOF_Rows": len(oof_base), "Intercept": stacker.intercept_,
                        **dict(zip(models, stacker.coef_))})
        for m, model_name in enumerate(models):
            oof_scores.append({
                **metadata, "Fold": "Pooled", "Imputation": arm, "Model": model_name,
                **errors(pd.Series(y[usable_oof]), pd.Series(oof_base[:, m])),
            })
        split_audit.append({
            **metadata, "Stage": "Holdout", "Imputation": arm, "Fold": None,
            "Training_First_Issue": issue_times[0], "Training_Last_Issue": issue_times[-1],
            "Training_Last_Target": target_times[-1], "Evaluation_First_Issue": test_times[0],
            "Evaluation_Last_Target": scored.Target_Time.iloc[-1],
            "Target_Gap_h": (test_times[0] - target_times[-1]) / HOUR,
            "Training_Targets_Strictly_Before_Evaluation": True,
            "Imputer_Last_Issue": issue_times[-1], "Imputer_Is_Past_Only": True,
            "Purged_Training_Rows": int(((raw.index[:-horizon] < test_origin)
                                        & (raw.index[horizon:] >= test_origin)
                                        & raw[OBSERVED_TARGET].iloc[horizon:].notna().to_numpy()).sum()),
            "Training_Rows": len(issue_times), "Evaluation_Rows": len(test_times),
        })
    scored["Station"] = "Bornova"
    return scored, oof_scores, split_audit, imputation_audit, weights


def analyze_sensitivity(stations, groups, thresholds, output, script_sha, input_records, versions):
    bornova = stations["Bornova"]
    missing_columns = sorted(set(BASE_FEATURE_CANDIDATES) - set(bornova.columns))
    if missing_columns:
        raise ValueError(f"Missing Bornova forecast columns: {', '.join(missing_columns)}")
    weather = BASE_FEATURE_CANDIDATES[6:]
    if bornova[weather].isna().any().any():
        raise ValueError("The Bornova weather columns that were complete in the original study contain missing values.")
    bornova_sha = next(row["SHA256"] for row in input_records if row["Station"] == "Bornova")
    context = json.dumps([script_sha, bornova_sha, versions, platform.python_version(), platform.machine()],
                         sort_keys=True)
    predictions, validation, time_audit, imputation, weights = [], [], [], [], []
    test_metrics, test_effects = [], []
    q95 = thresholds["Bornova"]
    with threadpool_limits(limits=1):
        for horizon in SENSITIVITY_HORIZONS:
            group = groups["Bornova", horizon]
            scored, oof, times, imputer, coefs = train_sensitivity_horizon(
                bornova, group, horizon, output / "Checkpoints", context,
            )
            predictions.append(scored)
            validation.extend(oof)
            time_audit.extend(times)
            imputation.extend(imputer)
            weights.extend(coefs)
            for status in ("All", "Observed", "Imputed"):
                rows = scored if status == "All" else scored.loc[scored.Issue_PM10_Status.eq(status)]
                meta = {"Station": "Bornova", "Horizon_h": horizon,
                        "Issue_PM10_Status": status, "Q95_ug_m3": q95}
                for col in [*STACK_COLUMNS, *TREE_PREDICTIONS]:
                    hourly = _point_event_metrics(rows, ACTUAL, col, q95)
                    test_metrics.append({
                        **meta, "Model": col.removeprefix("Pred_"),
                        **errors(rows[ACTUAL], rows[col]),
                        "Observed_Q95_Events": hourly["Observed_Events"],
                        "Sensitivity": hourly["Sensitivity_Recall_POD"],
                        "CSI": hourly["Critical_Success_Index_CSI"],
                    })
                for change in pair_effect(rows, "Fold_Specific minus Frozen_Preholdout",
                                          STACK_COLUMNS[1], STACK_COLUMNS[0], q95, "Issue_Time"):
                    test_effects.append({**meta, "Bootstrap_Day": "Issue calendar day", **change})
    return {
        "Bornova_Sensitivity": pd.DataFrame(test_metrics),
        "Bornova_Paired_Differences": pd.DataFrame(test_effects),
        "Bornova_OOF_Validation": pd.DataFrame(validation),
        "Bornova_Timing_Audit": pd.DataFrame(time_audit),
        "Bornova_Imputation": pd.DataFrame(imputation),
        "Bornova_Stacking_Coefficients": pd.DataFrame(weights),
        "Bornova_Test_Predictions": pd.concat(predictions, ignore_index=True),
    }


# Workbook guide, settings, and atomic Excel export.


def workbook_guide(sarimax_available):
    notes = [
        (
            "Persistence baselines",
            "Hourly_Errors, Persistence_Paired_Comparison, Timestamp_Audit",
            "When issue-hour PM₁₀ is missing, original persistence carries forward its imputed "
            "value. Last_Observed uses the most recent measured PM₁₀ at or before the issue "
            "hour. Errors for measured and imputed issue hours are reported separately. "
            "Differences between these groups are descriptive.",
        ),
        (
            "PM\u2081\u2080 data availability",
            "Monthly_Missingness, Seasonal_Missingness",
            "Missing PM₁₀ is counted on a complete hourly grid by study period and calendar "
            "interval. Groups at the holdout boundaries may cover only part of an interval. In "
            "DJF, December is assigned to the following year in Season_Year.",
        ),
        (
            "Bornova imputation sensitivity",
            "Bornova_OOF_Validation, Bornova_Sensitivity, Bornova_Paired_Differences",
            "The 1- and 24-h Bornova experiments compare Frozen_Preholdout and Fold_Specific "
            "using the same four fixed-parameter tree models and Ridge(alpha=1). "
            "Frozen_Preholdout reuses the final imputer during outer validation, so it can draw "
            "on training inputs later than some fold origins. Fold_Specific fits the imputer on "
            "the time-purged training rows of the respective outer fold.",
        ),
        (
            "Bornova stacking",
            "Bornova_OOF_Validation, Bornova_Stacking_Coefficients, Bornova_Test_Predictions",
            "Out-of-fold (OOF) scores show the tree models' validation errors on the same outer "
            "folds. Both arms share the final imputer and tree predictions at holdout. The "
            "stacking differences arise from the ridge coefficients fitted to each arm's OOF "
            "tree predictions. These scores are for the fixed-parameter sensitivity experiment.",
        ),
        (
            "Forecast timing audit",
            "Bornova_Timing_Audit",
            "In the Bornova sensitivity experiment, the last training target strictly precedes "
            "the first evaluation issue time in each outer fold and at holdout. The audit also "
            "records each imputer's fit boundary. The original ML workflow used TimeSeriesSplit "
            "with gap = 0. The common test window begins at the target-time cutoff.",
        ),
        (
            "Menemen peak and annual events",
            "Annual_Q95, Menemen_Peak_Event, Menemen_Peak_Window",
            "Annual intervals count backward from the holdout start. The earliest interval may "
            "cover part of a year. The hourly Q95 rate uses measured hours as the denominator. "
            "The peak window shows PM₁₀ and meteorology at all three sites within ±48 h of the "
            "Menemen maximum. A missing measurement breaks a continuous exceedance run. "
            "Instrument validity and source attribution require independent evidence.",
        ),
        (
            "Hourly and daily exceedances",
            "Hourly_Q95, Daily_45_50, Daily_Paired_Means",
            "The four original trees, stacking, and the persistence variants are evaluated on "
            "the same measured target hours. Daily means group hourly forecasts by target day "
            "across issue times. At least 18 matched hourly pairs are required per day. Hourly "
            "and daily events use the ≥ threshold rule.",
        ),
        (
            "SARIMAX forecast source",
            "Input_Files, Run_Settings",
            "SARIMAX rows were matched to forecasts from the original convergence-controlled "
            "SARIMAX output."
            if sarimax_available
            else "ML and persistence comparisons are available when the SARIMAX workbook is omitted.",
        ),
        (
            "Reproducibility",
            "Run_Settings, Input_Files, Bornova_Imputation",
            "Fixed model settings, software versions, and SHA-256 checksums support "
            "reproducibility. Original model settings are recorded in the source forecast "
            "outputs and original analysis scripts.",
        ),
        (
            "Interpreting paired differences",
            "Persistence_Paired_Comparison, Bornova_Paired_Differences",
            "Differences are A minus B. Negative RMSE or MAE differences favor A. Positive CSI "
            "differences favor A. Paired differences use issue-day bootstrap blocks, and event "
            "metrics use target-day blocks. Undefined statistics are left blank.",
        ),
    ]
    return pd.DataFrame(notes, columns=["Topic", "Worksheets", "Description"])


def settings_table(ml_path, ml_sheet, sarimax_path, thresholds, script_sha, versions):
    records = {
        "Training_Scope": "Bornova only, 1 and 24 h, frozen vs fold-specific imputation",
        "Model_Selection": "Fixed hyperparameters; no search or holdout selection",
        "Shared_Test_Models": "Both arms share final imputer, base models and test hours",
        "OOF_Folds": CV_SPLITS,
        "OOF_Training_Target_Boundary": "Training target timestamp < first validation issue timestamp",
        "Final_Training_Target_Boundary": "Training target timestamp < common issue calendar start",
        "Final_Imputation_Training_Rows": "Exact issue-time rows used to train that horizon's trees",
        "Fold_Imputation_Training_Rows": "Exact purged issue-time rows used to train that fold's trees",
        "Imputation_Input_Order": ", ".join([TARGET, *BASE_FEATURE_CANDIDATES[:6]]),
        "Imputation_Feature_Missing_Treatment": "Training-median fill inside each target imputer",
        "Input_Features": ", ".join([TARGET, *BASE_FEATURE_CANDIDATES, *CYCLIC_FEATURE_CANDIDATES]),
        "Seed": RANDOM_STATE,
        "Bootstrap_Replicates": BOOTSTRAP_REPLICATES,
        "Bootstrap_Base_Seed": BOOTSTRAP_SEED,
        "Bootstrap_Interval_Percent": BOOTSTRAP_CI_PERCENT,
        "Event_Operator": ">=",
        "Hourly_Threshold_Fit": "95th percentile of measured PM10 strictly before station holdout",
        "Daily_Thresholds_ug_m3": ", ".join(f"{q:g}" for q in DAILY_THRESHOLDS),
        "Daily_Minimum_Paired_Hours": MIN_DAILY_HOURS,
        "Daily_Aggregation": "Mean of matched hourly concentration values by target calendar day",
        "Persistence_Original": "Contemporaneous PM10(t); fitted imputer fills missing PM10(t)",
        "Persistence_Last_Observed": "Most recent real PM10 measurement available at or before issue",
        "Submitted_ML_Forecast_Workbook": ml_path.name,
        "Submitted_ML_Forecast_Worksheet": ml_sheet,
        "Submitted_SARIMAX_Workbook": sarimax_path.name if sarimax_path else "Not supplied",
        "Python_Version": platform.python_version(),
        "Script_SHA256": script_sha,
    }
    for station, q95 in thresholds.items():
        records[f"{station}_Q95_ug_m3"] = q95
    records["Ridge"] = json.dumps(Ridge(alpha=1.0).get_params(), sort_keys=True)
    for model_name, model in sensitivity_models().items():
        records[f"New_{model_name}"] = json.dumps(model.get_params(), sort_keys=True)
    records["New_Bornova_Imputer"] = json.dumps(sensitivity_imputer().get_params(), sort_keys=True)
    records.update({f"Version_{package}": value for package, value in versions.items()})
    return pd.DataFrame(records.items(), columns=["Setting", "Value"])


def write_workbook(destination, tables):
    book = Workbook(write_only=True)
    title_fill = PatternFill("solid", fgColor="164558")
    title_font = Font(name="Calibri", color="FFFFFF", bold=True)
    for name, frame in tables.items():
        sheet = book.create_sheet(name)
        sheet.freeze_panes = "A2"
        if not len(frame.columns):
            sheet.append(["Insufficient matched data for this evaluation."])
            continue
        right = get_column_letter(len(frame.columns))
        sheet.auto_filter.ref = f"A1:{right}{len(frame) + 1}"
        header = []
        for j, col in enumerate(frame.columns, start=1):
            letter = get_column_letter(j)
            sample_width = max((len(str(value)) for value in frame[col].head(50)), default=0)
            sheet.column_dimensions[letter].width = min(60, max(12, len(col) + 2, sample_width + 2))
            cell = WriteOnlyCell(sheet, value=col)
            cell.fill = title_fill
            cell.font = title_font
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            header.append(cell)
        sheet.row_dimensions[1].height = 34
        sheet.append(header)

        for row_ix, row in enumerate(frame.itertuples(index=False, name=None), start=2):
            if name == "Read_Me":
                sheet.row_dimensions[row_ix].height = 76
                cells = []
                for value in row:
                    cell = WriteOnlyCell(sheet, value=excel_value(value))
                    cell.alignment = Alignment(wrap_text=True, vertical="center")
                    cells.append(cell)
                sheet.append(cells)
            else:
                sheet.append([excel_value(value) for value in row])
    with TemporaryDirectory(dir=destination.parent) as temp:
        candidate = Path(temp) / destination.name
        book.save(candidate)
        os.replace(candidate, destination)


def run_revision(folder):
    station_paths, ml_path, ml_sheet, sarimax_path = find_inputs(folder)
    output = folder / OUTPUT_DIR
    output.mkdir(exist_ok=True)
    script_sha = file_sha256(Path(__file__).resolve())
    versions = {package: version(package) for package in PACKAGES}
    try:
        lock = FileLock(output / "revision.lock")
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError("The revision script is already running in this folder.") from exc
    try:
        stations, inputs = load_stations(station_paths)
        ml = load_predictions(ml_path, ml_sheet, STORED_ML_COLUMNS)
        inputs.append({"Role": "Submitted ML forecasts", "File": ml_path.name,
                       "Sheet": ml_sheet, "SHA256": file_sha256(ml_path), "Raw_rows": len(ml)})
        sarimax = None
        if sarimax_path:
            sarimax = load_predictions(sarimax_path, "Test_Predictions", [SARIMAX])
            inputs.append({"Role": "Submitted SARIMAX forecasts", "File": sarimax_path.name,
                           "Sheet": "Test_Predictions", "SHA256": file_sha256(sarimax_path),
                           "Raw_rows": len(sarimax)})
        else:
            print("No SARIMAX workbook was supplied. Comparisons will use ML and persistence forecasts.", flush=True)
        groups, matching = common_forecasts(stations, ml, sarimax)
        thresholds = {station: station_q95(frame) for station, frame in stations.items()}
        del ml, sarimax
        tables = {
            "Read_Me": workbook_guide(sarimax_path is not None),
            "Run_Settings": settings_table(ml_path, ml_sheet, sarimax_path, thresholds, script_sha, versions),
            "Input_Files": pd.DataFrame(inputs),
            "Timestamp_Audit": matching,
        }
        tables.update(analyze_forecasts(groups, thresholds))
        tables.update(station_tables(stations, thresholds))
        print("Starting Bornova imputation sensitivity | 1 and 24 h | single process", flush=True)
        tables.update(analyze_sensitivity(stations, groups, thresholds, output, script_sha, inputs, versions))
        destination = output / OUTPUT_FILE
        try:
            write_workbook(destination, tables)
        except PermissionError as exc:
            raise PermissionError(
                f"Could not save the results workbook at {destination}. "
                "Close it if it is open in Excel. Rerunning the script will reuse completed fits."
            ) from exc
        print(f"Results saved to {destination}", flush=True)
    finally:
        lock.release()


if __name__ == "__main__":
    try:
        run_revision(Path(__file__).resolve().parent)
    except KeyboardInterrupt:
        print("Interrupted. Rerunning the script will reuse completed checkpoints.", flush=True)
