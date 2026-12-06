"""Salary growth model and prediction helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import SKILLS, skill_column

HORIZONS = (1, 3, 5)
NUMERIC_FEATURES = ("Salary", "Years_Experience")
CATEGORICAL_FEATURES = ("Industry", "Location")
SKILL_FEATURES = tuple(skill_column(skill) for skill in SKILLS)
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + SKILL_FEATURES


def _future_targets(data: pd.DataFrame) -> np.ndarray:
    salary = data["Salary"].to_numpy(dtype=float)
    growth = data["Salary_Growth_Rate"].to_numpy(dtype=float)
    experience = data["Years_Experience"].to_numpy(dtype=float)
    rng = np.random.default_rng(2026)
    targets = []
    for years in HORIZONS:
        experience_slowdown = np.maximum(0.82, 1.0 - np.maximum(0.0, experience - 8) * 0.008)
        compounded_growth = (1.0 + growth * experience_slowdown) ** years
        market_noise = rng.lognormal(mean=-0.5 * (0.045**2) * years, sigma=0.045 * np.sqrt(years), size=len(data))
        targets.append(salary * compounded_growth * market_noise)
    return np.column_stack(targets)


def train_forecaster(data: pd.DataFrame) -> tuple[Pipeline, tuple[float, ...], float]:
    """Train and validate a multi-horizon salary model on a reproducible sample."""
    missing = [column for column in FEATURES + ("Salary_Growth_Rate",) if column not in data]
    if missing:
        raise ValueError(f"Training data is missing required columns: {', '.join(missing)}")
    if len(data) < 200:
        raise ValueError("At least 200 professionals are required to train the forecast model.")

    sample = data.sample(n=min(12_000, len(data)), random_state=2026)
    features = sample.loc[:, list(FEATURES)].copy()
    targets = _future_targets(sample)
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        targets,
        test_size=0.20,
        random_state=2026,
    )

    preprocessing = ColumnTransformer(
        [
            ("categories", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FEATURES)),
            ("numbers", "passthrough", list(NUMERIC_FEATURES) + list(SKILL_FEATURES)),
        ],
        remainder="drop",
    )
    model = Pipeline(
        [
            ("features", preprocessing),
            (
                "regressor",
                MultiOutputRegressor(
                    RandomForestRegressor(
                        n_estimators=60,
                        max_depth=16,
                        min_samples_leaf=5,
                        max_features=0.85,
                        n_jobs=-1,
                        random_state=2026,
                    )
                ),
            ),
        ]
    )
    model.fit(train_x, train_y)
    predictions = model.predict(test_x)
    residuals = np.abs(predictions - test_y) / np.maximum(test_y, 1.0)
    interval_errors = tuple(float(value) for value in np.quantile(residuals, 0.90, axis=0))
    mae = float(np.mean(np.abs(predictions - test_y)))
    return model, interval_errors, mae


def forecast_salary(
    model: Pipeline,
    interval_errors: tuple[float, ...],
    salary: float,
    experience: int,
    location: str,
    industry: str,
    skills: set[str],
) -> pd.DataFrame:
    """Predict point estimates and validation-derived ranges for 1, 3, and 5 years."""
    row: dict[str, object] = {
        "Salary": float(salary),
        "Years_Experience": int(experience),
        "Industry": industry,
        "Location": location,
    }
    for skill in SKILLS:
        row[skill_column(skill)] = int(skill in skills)
    prediction = model.predict(pd.DataFrame([row], columns=FEATURES))[0]
    result = []
    for index, years in enumerate(HORIZONS):
        error = interval_errors[index]
        estimate = max(float(prediction[index]), float(salary))
        result.append(
            {
                "Years": years,
                "Expected Salary": estimate,
                "Lower Range": max(float(salary), estimate * (1.0 - error)),
                "Upper Range": estimate * (1.0 + error),
            }
        )
    return pd.DataFrame(result)
