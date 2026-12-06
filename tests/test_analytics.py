import numpy as np

from career_analytics.analytics import dashboard_kpis, executive_insights, format_eur, skill_impact
from career_analytics.data import COMPANY_TYPES, GERMAN_STATES, INDUSTRIES, LOCATIONS, generate_professionals
from career_analytics.forecast import forecast_salary, train_forecaster


def test_synthetic_dataset_meets_requested_scale_and_coverage():
    data = generate_professionals()

    assert len(data) == 100_000
    assert data["Person_ID"].nunique() == 100_000
    assert data["Company"].nunique() == 600
    assert data["City"].nunique() == 50
    assert data["Industry"].nunique() == 20
    assert data["Country"].unique().tolist() == ["Germany"]
    assert data["Country_ISO"].unique().tolist() == ["DEU"]
    assert set(data["State"].unique()) == set(GERMAN_STATES)
    assert set(data["Industry"].unique()) == set(INDUSTRIES)
    assert set(data["Company_Type"].unique()) == set(COMPANY_TYPES)
    assert {location[0] for location in LOCATIONS} == set(data["City"].unique())
    assert data["Cost_of_Living_Index"].between(90, 130).all()
    assert data["Career_Start_Year"].min() >= 2011
    assert data["Career_Start_Year"].max() <= 2026
    assert data["Salary"].between(22_000, 420_000).all()


def test_generator_is_reproducible_for_a_fixed_seed():
    first = generate_professionals(size=80, seed=19)
    second = generate_professionals(size=80, seed=19)

    assert first["Salary"].equals(second["Salary"])
    assert first["Skills"].equals(second["Skills"])


def test_currency_formatting_uses_english_number_conventions():
    assert format_eur(63_466.858) == "€63,467"


def test_peer_skill_insights_and_dashboard_metrics_are_finite():
    data = generate_professionals(size=4_000, seed=13)

    results = skill_impact(data)
    metrics = dashboard_kpis(data)
    insights = executive_insights(data, results)

    assert len(results) > 0
    assert np.isfinite(results["Salary_Uplift_Pct"]).all()
    assert np.isfinite(results["Growth_Advantage_Pp"]).all()
    assert metrics["professionals"] == 4_000
    assert metrics["average_salary"] > 0
    assert insights


def test_forecast_returns_positive_estimates_and_calibrated_ranges():
    data = generate_professionals(size=1_000, seed=31)
    model, interval_errors, mae = train_forecaster(data)

    projection = forecast_salary(
        model,
        interval_errors,
        salary=65_000,
        experience=6,
        location="Munich",
        industry="Technology & Software",
        skills={"Python", "SQL"},
    )

    assert projection["Years"].tolist() == [1, 3, 5]
    assert projection["Expected Salary"].gt(0).all()
    assert (projection["Lower Range"] <= projection["Expected Salary"]).all()
    assert (projection["Expected Salary"] <= projection["Upper Range"]).all()
    assert np.isfinite(mae)
