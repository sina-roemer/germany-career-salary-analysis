"""Reusable analytics for dashboard views and data-grounded insights."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import SKILLS, skill_column

EXPERIENCE_BINS = [-1, 2, 5, 8, 11, 15]
EXPERIENCE_LABELS = ["0–2 years", "3–5 years", "6–8 years", "9–11 years", "12–15 years"]


def format_eur(value: float | int) -> str:
    return f"€{value:,.0f}"


def experience_band(values: pd.Series) -> pd.Categorical:
    return pd.cut(
        values,
        bins=EXPERIENCE_BINS,
        labels=EXPERIENCE_LABELS,
        include_lowest=True,
    )


def dashboard_kpis(data: pd.DataFrame) -> dict[str, float | int]:
    if data.empty:
        return {
            "professionals": 0,
            "average_salary": 0.0,
            "median_salary": 0.0,
            "average_growth": 0.0,
        }
    return {
        "professionals": int(data["Person_ID"].nunique()),
        "average_salary": float(data["Salary"].mean()),
        "median_salary": float(data["Salary"].median()),
        "average_growth": float(data["Salary_Growth_Rate"].mean()),
    }


def salary_by_experience(data: pd.DataFrame) -> pd.DataFrame:
    result = (
        data.groupby("Years_Experience", observed=True)["Salary"]
        .agg(Average="mean", Median="median", Professionals="count")
        .reset_index()
    )
    return result[result["Professionals"] >= 5]


def salary_by_category(data: pd.DataFrame, category: str) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame(columns=[category, "Average Salary", "Median Salary", "Professionals"])
    return (
        data.groupby(category, observed=True)["Salary"]
        .agg(**{"Average Salary": "mean", "Median Salary": "median", "Professionals": "count"})
        .reset_index()
        .sort_values("Average Salary", ascending=False)
    )


def salary_percentiles(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame(columns=["Percentile", "Salary"])
    percentiles = (10, 25, 50, 75, 90, 95)
    return pd.DataFrame(
        {
            "Percentile": [f"P{value}" for value in percentiles],
            "Salary": [data["Salary"].quantile(value / 100) for value in percentiles],
        }
    )


def industry_metrics(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame()
    result = (
        data.groupby("Industry", observed=True)
        .agg(
            Professionals=("Person_ID", "nunique"),
            Average_Salary=("Salary", "mean"),
            Salary_Growth=("Salary_Growth_Rate", "mean"),
            Promotion_Speed=("Promotion_Speed_Years", "mean"),
            Average_Tenure=("Average_Tenure_Years", "mean"),
            Career_Stability=("Career_Stability_Score", "mean"),
        )
        .reset_index()
    )
    return result.sort_values("Average_Salary", ascending=False)


def location_metrics(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if data.empty:
        return pd.DataFrame(), pd.DataFrame()
    work = data.assign(
        Cost_Adjusted_Salary=data["Salary"] / data["Cost_of_Living_Index"] * 100
    )
    state = (
        work.groupby(["State", "Region"], observed=True)
        .agg(
            Average_Salary=("Salary", "mean"),
            Adjusted_Salary=("Cost_Adjusted_Salary", "mean"),
            Professionals=("Person_ID", "nunique"),
            Cost_of_Living=("Cost_of_Living_Index", "mean"),
        )
        .reset_index()
    )
    city = (
        work.groupby(["City", "State", "Region", "Latitude", "Longitude"], observed=True)
        .agg(
            Average_Salary=("Salary", "mean"),
            Adjusted_Salary=("Cost_Adjusted_Salary", "mean"),
            Professionals=("Person_ID", "nunique"),
            Cost_of_Living=("Cost_of_Living_Index", "mean"),
        )
        .reset_index()
    )
    return state.sort_values("Average_Salary", ascending=False), city.sort_values(
        "Average_Salary",
        ascending=False,
    )


def skill_impact(data: pd.DataFrame) -> pd.DataFrame:
    """Estimate skill uplifts against peers in the same industry, experience band, and region."""
    if data.empty:
        return pd.DataFrame()

    work = data[["Industry", "Region", "Years_Experience", "Salary", "Salary_Growth_Rate", "Career_Start_Year"]].copy()
    work["Experience_Band"] = experience_band(work["Years_Experience"])
    peer_keys = ["Industry", "Region", "Experience_Band"]
    recent = work["Career_Start_Year"] >= 2021
    historical = work["Career_Start_Year"] <= 2018
    rows = []

    for skill in SKILLS:
        flag = skill_column(skill)
        if flag not in data:
            continue
        work[flag] = data[flag].astype(bool).to_numpy()
        grouped = (
            work.groupby(peer_keys + [flag], observed=True)
            .agg(
                Salary=("Salary", "mean"),
                Growth=("Salary_Growth_Rate", "mean"),
                Count=("Salary", "size"),
            )
            .reset_index()
        )
        present = grouped[grouped[flag]].drop(columns=[flag]).set_index(peer_keys)
        absent = grouped[~grouped[flag]].drop(columns=[flag]).set_index(peer_keys)
        paired = present.join(absent, lsuffix="_skill", rsuffix="_peer", how="inner")
        paired = paired[(paired["Count_skill"] >= 3) & (paired["Count_peer"] >= 3)]

        if paired.empty:
            salary_uplift = 0.0
            growth_advantage = 0.0
            sample_size = 0
        else:
            weights = np.minimum(paired["Count_skill"], paired["Count_peer"]).to_numpy()
            uplift = (paired["Salary_skill"] / paired["Salary_peer"] - 1.0).to_numpy()
            growth_difference = (paired["Growth_skill"] - paired["Growth_peer"]).to_numpy()
            salary_uplift = float(np.average(uplift, weights=weights))
            growth_advantage = float(np.average(growth_difference, weights=weights))
            sample_size = int(paired["Count_skill"].sum())

        popularity = float(data[flag].mean() * 100)
        recent_rate = float(data.loc[recent, flag].mean()) if recent.any() else popularity / 100
        historical_rate = float(data.loc[historical, flag].mean()) if historical.any() else popularity / 100
        demand_trend = (recent_rate / historical_rate - 1.0) * 100 if historical_rate else 0.0
        rows.append(
            {
                "Skill": skill,
                "Salary_Uplift_Pct": salary_uplift * 100,
                "Growth_Advantage_Pp": growth_advantage * 100,
                "Popularity_Pct": popularity,
                "Demand_Trend_Pct": demand_trend,
                "Sample_Size": sample_size,
            }
        )
    return pd.DataFrame(rows).sort_values("Growth_Advantage_Pp", ascending=False)


def executive_insights(data: pd.DataFrame, skills: pd.DataFrame | None = None) -> list[str]:
    if data.empty:
        return ["No professionals match the selected filters. Expand the filters to see market patterns."]

    if skills is None or skills.empty:
        skills = skill_impact(data)

    insights: list[str] = []
    positive = skills[skills["Sample_Size"] > 0].sort_values("Salary_Uplift_Pct", ascending=False)
    if not positive.empty:
        leader = positive.iloc[0]
        insights.append(
            f"Within comparable industry, experience, and region groups, professionals reporting "
            f"{leader['Skill']} show an estimated {leader['Salary_Uplift_Pct']:.1f}% salary difference "
            f"and {leader['Growth_Advantage_Pp']:.2f} percentage-point annual growth difference."
        )

    by_industry = industry_metrics(data)
    if not by_industry.empty:
        fastest = by_industry.sort_values("Salary_Growth", ascending=False).iloc[0]
        highest = by_industry.iloc[0]
        insights.append(
            f"{fastest['Industry']} leads average annual salary growth at {fastest['Salary_Growth']:.1%}; "
            f"{highest['Industry']} has the highest average salary at {format_eur(highest['Average_Salary'])}."
        )

    location = salary_by_category(data, "Region")
    if not location.empty:
        leading = location.iloc[0]
        insights.append(
            f"{leading['Region']} has the highest average nominal salary in the current selection "
            f"({format_eur(leading['Average Salary'])}); compare cost-adjusted pay in Geographic Analysis."
        )
    return insights
