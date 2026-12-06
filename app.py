from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from openai import OpenAIError

from career_analytics.advisor import ask_advisor, configured_api_key
from career_analytics.analytics import (
    dashboard_kpis,
    executive_insights,
    format_eur,
    industry_metrics,
    location_metrics,
    salary_by_category,
    salary_by_experience,
    salary_percentiles,
    skill_impact,
)
from career_analytics.data import (
    CAREER_LEVELS,
    COMPANY_TYPES,
    EDUCATION_LEVELS,
    GERMAN_STATES,
    INDUSTRIES,
    LOCATIONS,
    ROLE_PATHS,
    SKILLS,
    generate_professionals,
    skill_column,
)
from career_analytics.forecast import FEATURES, HORIZONS, forecast_salary, train_forecaster

st.set_page_config(
    page_title="Career Path Analytics",
    page_icon="↗",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = (
    "Executive Dashboard",
    "Salary Analytics",
    "Career Path Explorer",
    "Skill Impact",
    "Geographic Analysis",
    "Industry Comparison",
    "Career Growth Forecast",
    "AI Career Advisor",
    "Insights Engine",
    "Data & Methodology",
)


@st.cache_data(show_spinner=False)
def cached_skill_impact(data: pd.DataFrame) -> pd.DataFrame:
    return skill_impact(data)


@st.cache_resource(show_spinner="Training the salary forecast model…")
def cached_forecaster(training_data: pd.DataFrame):
    return train_forecaster(training_data)


def _style() -> None:
    dark = st.session_state.get("display_mode", "Dark") == "Dark"
    background = "#0b1220" if dark else "#f5f7fb"
    sidebar = "#101a2b" if dark else "#ffffff"
    surface = "#131f33" if dark else "#ffffff"
    text = "#e7edf7" if dark else "#182334"
    muted = "#9cabc0" if dark else "#65758b"
    accent = "#53d6c6"
    st.markdown(
        f"""
        <style>
        .stApp {{ background: {background}; color: {text}; }}
        section[data-testid="stSidebar"] {{ background: {sidebar}; border-right: 1px solid {'#22324a' if dark else '#e5eaf2'}; }}
        .block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }}
        h1, h2, h3 {{ letter-spacing: -0.035em; }}
        [data-testid="stMetric"] {{
            background: {surface}; border: 1px solid {'#26374f' if dark else '#e5eaf2'};
            padding: 1.05rem 1.15rem; border-radius: 14px;
        }}
        [data-testid="stMetricLabel"] p {{ color: {muted}; font-size: .82rem; }}
        [data-testid="stMetricValue"] {{ color: {text}; font-size: 1.65rem; }}
        [data-testid="stCaptionContainer"] {{ color: {muted}; }}
        .hero-kicker {{ color: {accent}; text-transform: uppercase; letter-spacing: .14em; font-weight: 700; font-size: .72rem; }}
        .hero-copy {{ color: {muted}; max-width: 850px; font-size: 1.02rem; line-height: 1.6; }}
        .section-label {{ color: {muted}; text-transform: uppercase; letter-spacing: .11em; font-size: .72rem; font-weight: 700; }}
        div[data-testid="stForm"] {{ border-color: {'#26374f' if dark else '#e5eaf2'}; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _plot_theme() -> str:
    return "plotly_dark" if st.session_state.get("display_mode", "Dark") == "Dark" else "plotly_white"


def _show_plot(figure: go.Figure) -> None:
    figure.update_layout(
        template=_plot_theme(),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=42, b=12),
        font=dict(family="Inter, ui-sans-serif, system-ui", size=12),
        legend_title_text="",
    )
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})


def _money_axis(figure: go.Figure, axis: str = "y") -> None:
    getattr(figure.layout, f"{axis}axis").update(tickprefix="€", tickformat=",.0f")


def _skill_input(data: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "Industry",
        "Region",
        "Years_Experience",
        "Salary",
        "Salary_Growth_Rate",
        "Career_Start_Year",
        *[skill_column(skill) for skill in SKILLS],
    ]
    return data.loc[:, columns].copy()


def _forecast_input(data: pd.DataFrame) -> pd.DataFrame:
    return data.loc[:, [*FEATURES, "Salary_Growth_Rate"]].copy()


def _top_lists(data: pd.DataFrame) -> None:
    left, right = st.columns(2)
    with left:
        st.markdown('<p class="section-label">Highest paying industries</p>', unsafe_allow_html=True)
        industries = salary_by_category(data, "Industry").head(5).sort_values("Average Salary")
        if not industries.empty:
            figure = px.bar(
                industries,
                x="Average Salary",
                y="Industry",
                orientation="h",
                text="Average Salary",
                color="Average Salary",
                color_continuous_scale=["#277f91", "#53d6c6"],
            )
            figure.update_traces(texttemplate="€%{x:,.0f}", textposition="outside", cliponaxis=False)
            _money_axis(figure, "x")
            figure.update_layout(height=310, coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
            _show_plot(figure)
    with right:
        st.markdown('<p class="section-label">Highest paying locations</p>', unsafe_allow_html=True)
        locations = salary_by_category(data, "City").head(5).sort_values("Average Salary")
        if not locations.empty:
            figure = px.bar(
                locations,
                x="Average Salary",
                y="City",
                orientation="h",
                color="Average Salary",
                color_continuous_scale=["#4b68a8", "#9c8cff"],
            )
            _money_axis(figure, "x")
            figure.update_layout(height=310, coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
            _show_plot(figure)


def render_dashboard(data: pd.DataFrame, skills: pd.DataFrame) -> None:
    metrics = dashboard_kpis(data)
    cards = st.columns(4)
    cards[0].metric("Professionals analyzed", f"{metrics['professionals']:,}")
    cards[1].metric("Average gross salary", format_eur(metrics["average_salary"]))
    cards[2].metric("Median gross salary", format_eur(metrics["median_salary"]))
    cards[3].metric("Average annual growth", f"{metrics['average_growth']:.1%}")
    st.markdown("")
    _top_lists(data)
    if not skills.empty:
        leaders = skills.head(5).sort_values("Growth_Advantage_Pp")
        figure = px.bar(
            leaders,
            x="Growth_Advantage_Pp",
            y="Skill",
            orientation="h",
            color="Growth_Advantage_Pp",
            color_continuous_scale="Teal",
            title="Top growing skill signals · matched peers",
            labels={"Growth_Advantage_Pp": "Annual growth difference (percentage points)"},
        )
        figure.update_layout(coloraxis_showscale=False, xaxis_title="Growth difference (percentage points)", yaxis_title=None, height=320)
        _show_plot(figure)

    st.markdown("### Germany market signals")
    for insight in executive_insights(data, skills):
        st.markdown(f"- {insight}")
    st.caption("All figures are synthetic Germany-focused examples, not current salary benchmarks or compensation advice.")


def render_salary_analytics(data: pd.DataFrame) -> None:
    st.subheader("Compensation patterns")
    st.caption("Explore how compensation varies across experience, credentials, sector, and employer type.")
    experience = salary_by_experience(data)
    if not experience.empty:
        figure = go.Figure()
        figure.add_trace(go.Scatter(x=experience["Years_Experience"], y=experience["Average"], name="Average", mode="lines+markers"))
        figure.add_trace(go.Scatter(x=experience["Years_Experience"], y=experience["Median"], name="Median", mode="lines+markers"))
        figure.update_layout(title="Salary vs. years of experience", xaxis_title="Years of experience", yaxis_title="Annual salary")
        _money_axis(figure)
        _show_plot(figure)

    first, second = st.columns(2)
    with first:
        category = salary_by_category(data, "Industry").sort_values("Average Salary")
        figure = px.bar(category, x="Average Salary", y="Industry", orientation="h", title="Salary by industry", color="Average Salary", color_continuous_scale="Teal")
        _money_axis(figure, "x")
        figure.update_layout(coloraxis_showscale=False, xaxis_title="Average annual salary", yaxis_title=None, height=570)
        _show_plot(figure)
    with second:
        category = salary_by_category(data, "City").head(18).sort_values("Average Salary")
        figure = px.bar(category, x="Average Salary", y="City", orientation="h", title="Salary by location · top 18", color="Average Salary", color_continuous_scale="Purples")
        _money_axis(figure, "x")
        figure.update_layout(coloraxis_showscale=False, xaxis_title="Average annual salary", yaxis_title=None, height=570)
        _show_plot(figure)

    left, right = st.columns(2)
    with left:
        figure = px.box(
            data,
            x="Education",
            y="Salary",
            color="Education",
            category_orders={"Education": list(EDUCATION_LEVELS)},
            title="Salary by education level",
            points=False,
        )
        _money_axis(figure)
        figure.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Annual salary")
        _show_plot(figure)
    with right:
        figure = px.box(data, x="Company_Type", y="Salary", color="Company_Type", title="Salary by company type", points=False)
        _money_axis(figure)
        figure.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Annual salary")
        _show_plot(figure)

    left, right = st.columns(2)
    with left:
        percentiles = salary_percentiles(data)
        figure = px.bar(percentiles, x="Percentile", y="Salary", title="Salary percentiles", color="Salary", color_continuous_scale="Teal")
        _money_axis(figure)
        figure.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title="Annual salary")
        _show_plot(figure)
    with right:
        figure = px.histogram(data, x="Salary", nbins=45, title="Compensation distribution", color_discrete_sequence=["#53d6c6"])
        _money_axis(figure)
        figure.update_layout(xaxis_title="Annual salary", yaxis_title="Professionals")
        _show_plot(figure)


def render_career_explorer(all_data: pd.DataFrame) -> None:
    st.subheader("Career Path Explorer")
    st.caption("Explore a representative progression and observed compensation at each career stage.")
    controls = st.columns(3)
    industry = controls[0].selectbox("Industry", INDUSTRIES, key="path_industry")
    level = controls[1].selectbox("Experience level", CAREER_LEVELS, index=0, key="path_level")
    level_index = CAREER_LEVELS.index(level)
    role_options = [
        f"{family} — {path[level_index]}"
        for family, path in ROLE_PATHS.items()
    ]
    selection = controls[2].selectbox("Current role", role_options, key="path_role")
    family, current_role = selection.split(" — ", maxsplit=1)
    path = ROLE_PATHS[family]

    matching = all_data[(all_data["Industry"] == industry) & (all_data["Role_Family"] == family)]
    if matching.empty:
        matching = all_data[all_data["Role_Family"] == family]

    steps = []
    elapsed = 0.0
    for stage in range(level_index, len(path)):
        stage_records = matching[matching["Career_Level_Index"] == stage]
        if stage_records.empty:
            salary = (
                float(matching[matching["Career_Level_Index"] == level_index]["Salary"].median())
                if stage == level_index
                else np.nan
            )
            promotion_time = 3.5
        else:
            salary = float(stage_records["Salary"].mean())
            promotion_time = float(stage_records["Promotion_Speed_Years"].mean())
        if stage > level_index:
            elapsed += promotion_time
        steps.append(
            {
                "Career stage": path[stage],
                "Typical timing": "Now" if stage == level_index else f"~{elapsed:.1f} years",
                "Years from now": elapsed,
                "Average salary": salary,
                "Transition estimate": "Current stage" if stage == level_index else f"~{promotion_time:.1f} years",
            }
        )

    table = pd.DataFrame(steps)
    if current_role != path[level_index]:
        st.info(f"Showing the {family} progression from the selected {level} stage.")
    if len(table) > 1:
        figure = px.line(
            table,
            x="Years from now",
            y="Average salary",
            markers=True,
            text="Career stage",
            title=f"{family} progression · {industry}",
        )
        figure.update_traces(line_color="#53d6c6", marker_size=11, textposition="top center")
        figure.update_layout(xaxis_title="Indicative years from current stage", yaxis_title="Observed average salary")
        _money_axis(figure)
        _show_plot(figure)
    st.dataframe(
        table[["Career stage", "Typical timing", "Transition estimate", "Average salary"]].style.format(
            {"Average salary": "€{:,.0f}"},
            thousands=",",
            decimal=".",
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption("Timing is an observed synthetic average, not a promise or a personalized promotion prediction.")


def render_skill_impact(data: pd.DataFrame, skills: pd.DataFrame) -> None:
    st.subheader("Skill Impact Analysis")
    st.caption("Salary differences are matched within industry, experience band, and region to reduce obvious mix effects.")
    if skills.empty:
        st.info("There is not enough data in this selection to compare skills.")
        return
    bar_data = skills.sort_values("Growth_Advantage_Pp", ascending=True)
    figure = px.bar(
        bar_data,
        x="Growth_Advantage_Pp",
        y="Skill",
        orientation="h",
        color="Salary_Uplift_Pct",
        color_continuous_scale="Teal",
        title="Annual growth difference among matched peers",
        hover_data=["Salary_Uplift_Pct", "Popularity_Pct", "Demand_Trend_Pct", "Sample_Size"],
        labels={
            "Growth_Advantage_Pp": "Annual growth difference (percentage points)",
            "Salary_Uplift_Pct": "Matched salary difference (%)",
            "Popularity_Pct": "Skill popularity (%)",
            "Demand_Trend_Pct": "Career-cohort prevalence change (%)",
            "Sample_Size": "Matched professionals",
        },
    )
    figure.update_layout(xaxis_title="Growth difference (percentage points)", yaxis_title=None, height=640)
    _show_plot(figure)
    display = skills.rename(
        columns={
            "Salary_Uplift_Pct": "Matched salary difference (%)",
            "Growth_Advantage_Pp": "Annual growth difference (pp)",
            "Popularity_Pct": "Skill popularity (%)",
            "Demand_Trend_Pct": "Career-cohort prevalence change (%)",
            "Sample_Size": "Matched professionals",
        }
    )
    st.dataframe(
        display.style.format(
            {
                "Matched salary difference (%)": "{:+.1f}%",
                "Annual growth difference (pp)": "{:+.2f}",
                "Skill popularity (%)": "{:.1f}%",
                "Career-cohort prevalence change (%)": "{:+.1f}%",
                "Matched professionals": "{:,.0f}",
            },
            thousands=",",
            decimal=".",
        ),
        width="stretch",
        hide_index=True,
    )


def render_geography(data: pd.DataFrame) -> None:
    st.subheader("Germany Geographic Analysis")
    st.caption("Compare gross salaries across German cities and federal states. Cost-of-living figures are synthetic indices (Germany = 100).")
    states, cities = location_metrics(data)
    if states.empty:
        st.info("No locations match the selected filters.")
        return
    map_tab, state_tab, city_tab = st.tabs(["Germany city map", "Federal states", "City comparison"])
    with map_tab:
        figure = px.scatter_geo(
            cities,
            lat="Latitude",
            lon="Longitude",
            color="Average_Salary",
            size="Professionals",
            hover_name="City",
            hover_data={"State": True, "Average_Salary": ":,.0f", "Adjusted_Salary": ":,.0f", "Professionals": ":,"},
            color_continuous_scale="Teal",
            projection="mercator",
            center={"lat": 51.15, "lon": 10.45},
            fitbounds="locations",
            title="Average gross salary by city",
            labels={"Average_Salary": "Average salary (EUR)", "Adjusted_Salary": "Cost-adjusted salary (EUR)"},
        )
        figure.update_geos(showcountries=True, countrycolor="#52647a", showland=True)
        _show_plot(figure)
        st.caption("City markers show modeled compensation in euros. Location and cost-of-living values are synthetic.")
    with state_tab:
        map_metric = st.radio("Compare", ["Average salary", "Cost-adjusted salary"], horizontal=True)
        salary_column = "Average_Salary" if map_metric == "Average salary" else "Adjusted_Salary"
        figure = px.scatter_geo(
            cities,
            lat="Latitude",
            lon="Longitude",
            color=salary_column,
            size="Professionals",
            hover_name="City",
            hover_data={"State": True, salary_column: ":,.0f"},
            color_continuous_scale="Teal",
            projection="mercator",
            center={"lat": 51.15, "lon": 10.45},
            fitbounds="locations",
            title=f"{map_metric} by city",
            labels={salary_column: f"{map_metric} (EUR)"},
        )
        _show_plot(figure)
        state_figure = px.bar(
            states.sort_values(salary_column),
            x=salary_column,
            y="State",
            orientation="h",
            color=salary_column,
            color_continuous_scale="Teal",
            title=f"{map_metric} by federal state",
            labels={salary_column: f"{map_metric} (EUR)", "State": "Federal state"},
        )
        _money_axis(state_figure, "x")
        state_figure.update_layout(coloraxis_showscale=False, yaxis_title=None, height=610)
        _show_plot(state_figure)
    with city_tab:
        display = cities.rename(
            columns={
                "State": "Federal state",
                "Average_Salary": "Average salary",
                "Adjusted_Salary": "Cost-adjusted salary",
                "Professionals": "Professionals",
                "Cost_of_Living": "Cost-of-living index (Germany = 100)",
            }
        )
        st.dataframe(
            display[["City", "Federal state", "Region", "Average salary", "Cost-adjusted salary", "Cost-of-living index (Germany = 100)", "Professionals"]].style.format(
                {
                    "Average salary": "€{:,.0f}",
                    "Cost-adjusted salary": "€{:,.0f}",
                    "Cost-of-living index (Germany = 100)": "{:.0f}",
                    "Professionals": "{:,.0f}",
                },
                thousands=",",
                decimal=".",
            ),
            width="stretch",
            hide_index=True,
        )


def render_industries(data: pd.DataFrame) -> None:
    st.subheader("Industry Comparison")
    st.caption("Compare compensation growth, promotion pace, tenure, and a synthetic stability indicator.")
    metrics = industry_metrics(data)
    if metrics.empty:
        st.info("No industries match the selected filters.")
        return
    first, second = st.columns(2)
    with first:
        figure = px.scatter(
            metrics,
            x="Salary_Growth",
            y="Average_Salary",
            size="Professionals",
            color="Industry",
            hover_data=["Promotion_Speed", "Average_Tenure", "Career_Stability"],
            title="Compensation growth vs. average salary",
            labels={"Salary_Growth": "Average annual growth", "Average_Salary": "Average annual salary"},
        )
        figure.update_xaxes(tickformat=".0%")
        _money_axis(figure)
        _show_plot(figure)
    with second:
        figure = px.bar(
            metrics.sort_values("Salary_Growth"),
            x="Salary_Growth",
            y="Industry",
            orientation="h",
            color="Career_Stability",
            color_continuous_scale="Teal",
            title="Average annual salary growth",
            labels={"Salary_Growth": "Annual growth", "Career_Stability": "Stability"},
        )
        figure.update_xaxes(tickformat=".0%")
        figure.update_layout(yaxis_title=None, height=540)
        _show_plot(figure)
    display = metrics.rename(
        columns={
            "Industry": "Industry",
            "Professionals": "Professionals",
            "Average_Salary": "Average salary",
            "Salary_Growth": "Annual salary growth",
            "Promotion_Speed": "Promotion pace (years)",
            "Average_Tenure": "Average tenure (years)",
            "Career_Stability": "Career stability score",
        }
    )
    st.dataframe(
        display.style.format(
            {
                "Professionals": "{:,.0f}",
                "Average salary": "€{:,.0f}",
                "Annual salary growth": "{:.1%}",
                "Promotion pace (years)": "{:.1f}",
                "Average tenure (years)": "{:.1f}",
                "Career stability score": "{:.0%}",
            },
            thousands=",",
            decimal=".",
        ),
        width="stretch",
        hide_index=True,
    )


def render_forecast(data: pd.DataFrame) -> None:
    st.subheader("Career Growth Forecast")
    st.caption("Model-based scenario estimates, trained on synthetic careers. Use ranges as directional, not guaranteed.")
    city_options = sorted({location[0] for location in LOCATIONS})
    with st.form("forecast_form"):
        first, second, third = st.columns(3)
        salary = first.number_input("Current annual gross salary (EUR)", min_value=20_000, max_value=500_000, value=60_000, step=2_500)
        experience = second.slider("Years of experience", min_value=0, max_value=15, value=5)
        location = third.selectbox("Location", city_options, index=city_options.index("Munich"))
        industry = first.selectbox("Industry", INDUSTRIES, index=INDUSTRIES.index("Technology & Software"))
        chosen_skills = second.multiselect("Skills", SKILLS, default=["Python", "SAP", "Data Analytics"])
        submitted = st.form_submit_button("Generate forecast", type="primary")

    if submitted:
        training_data = _forecast_input(data)
        try:
            model, errors, mae = cached_forecaster(training_data)
            projection = forecast_salary(
                model,
                errors,
                salary,
                experience,
                location,
                industry,
                set(chosen_skills),
            )
        except (ValueError, RuntimeError) as error:
            st.error(f"Could not generate the forecast: {error}")
            return

        st.metric("Model validation MAE", format_eur(mae), help="Mean absolute error on a held-out synthetic sample.")
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=list(HORIZONS) + list(HORIZONS[::-1]),
                y=projection["Upper Range"].tolist() + projection["Lower Range"].tolist()[::-1],
                fill="toself",
                fillcolor="rgba(83, 214, 198, 0.16)",
                line=dict(color="rgba(0,0,0,0)"),
                name="90% validation range",
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=projection["Years"],
                y=projection["Expected Salary"],
                mode="lines+markers",
                name="Expected salary",
                line=dict(color="#53d6c6", width=3),
                marker=dict(size=10),
            )
        )
        figure.update_layout(title="Illustrative salary trajectory", xaxis_title="Years from today", yaxis_title="Annual salary")
        _money_axis(figure)
        _show_plot(figure)
        st.dataframe(
            projection.rename(
                columns={
                    "Years": "Years from now",
                    "Expected Salary": "Expected salary",
                    "Lower Range": "Lower estimate",
                    "Upper Range": "Upper estimate",
                }
            ).style.format(
                {
                    "Expected salary": "€{:,.0f}",
                    "Lower estimate": "€{:,.0f}",
                    "Upper estimate": "€{:,.0f}",
                },
                thousands=",",
                decimal=".",
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption("Prediction ranges are based on held-out model residuals and do not account for individual negotiation or job changes.")


def render_advisor(data: pd.DataFrame, skills: pd.DataFrame, api_key: str | None) -> None:
    st.subheader("AI Career Advisor")
    st.caption("Ask a career question grounded in the currently selected dashboard sample.")
    if not api_key:
        st.warning(
            "AI advice is not enabled. Add `OPENAI_API_KEY` to your environment or Streamlit secrets to connect the OpenAI API."
        )
    kpis = dashboard_kpis(data)
    top_skills = skills.head(5).to_dict("records") if not skills.empty else []
    top_industries = industry_metrics(data).head(5).to_dict("records")
    context = (
        f"Professionals in filtered sample: {kpis['professionals']:,}. "
        f"Average gross salary: {format_eur(kpis['average_salary'])}. "
        f"Median gross salary: {format_eur(kpis['median_salary'])}. "
        f"Average annual salary growth: {kpis['average_growth']:.1%}. "
        f"Skill comparisons (estimated, matched peers): {top_skills}. "
        "Skill prevalence change compares synthetic career-start cohorts; it is not job-posting demand. "
        f"Industry summary: {top_industries}. "
        "This is synthetic, illustrative data, not a representative labor-market survey."
    )
    with st.form("advisor_form"):
        question = st.text_area(
            "What would you like to explore?",
            placeholder="Which skills could improve my options for moving from consulting into technology?",
            max_chars=1200,
        )
        submitted = st.form_submit_button("Ask the advisor", type="primary", disabled=not api_key)
    if submitted and api_key:
        try:
            answer = ask_advisor(question, context, api_key)
            st.session_state.setdefault("advisor_history", []).append((question, answer))
        except OpenAIError as error:
            st.error(f"The OpenAI request failed: {error}")
        except (RuntimeError, ValueError) as error:
            st.error(f"Could not generate advice: {error}")

    for prior_question, answer in reversed(st.session_state.get("advisor_history", [])):
        with st.chat_message("user"):
            st.markdown(prior_question)
        with st.chat_message("assistant"):
            st.markdown(answer)


def render_insights(data: pd.DataFrame, skills: pd.DataFrame) -> None:
    st.subheader("Insights Engine")
    st.caption("Concise, automatically generated observations from the current filters.")
    st.markdown("### Executive summary")
    for index, insight in enumerate(executive_insights(data, skills), start=1):
        st.markdown(f"**{index:02d}** &nbsp; {insight}", unsafe_allow_html=True)
    st.markdown("### Skill momentum signals")
    if not skills.empty:
        leading = skills.head(5)
        figure = px.scatter(
            leading,
            x="Popularity_Pct",
            y="Growth_Advantage_Pp",
            size="Salary_Uplift_Pct",
            color="Skill",
            hover_data=["Demand_Trend_Pct", "Sample_Size"],
            title="Skill prevalence vs. matched annual growth difference",
        )
        figure.update_layout(xaxis_title="Popularity in filtered sample (%)", yaxis_title="Growth difference (percentage points)")
        _show_plot(figure)
    st.info("Cohort skill prevalence is a synthetic signal, not observed job-posting demand. All insights are illustrative, not causal findings.")


def render_data_methodology() -> None:
    st.subheader("Data & Methodology")
    st.error(
        "This application uses only synthetic data generated by career_analytics/data.py. "
        "It does not contain observed German salary or employment records."
    )
    st.markdown(
        """
        **Scope:** 100,000 reproducible synthetic professional snapshots, generated with seed 42;
        600 fictional companies; 20 Germany-relevant industries; 50 cities across all 16 federal states;
        and 0–15 years of experience. Each row is a modeled snapshot, not an individual career history.

        **Source and refresh:** No external dataset is loaded, downloaded, or refreshed. The source is
        the documented generator in `career_analytics/data.py`; its assumptions and fixed parameters
        are visible in code. Compensation is modeled annual gross salary in EUR. The city-level
        cost-of-living index is synthetic and normalized to Germany = 100.
        """
    )
    st.markdown("#### Definitions")
    st.markdown(
        """
        - **Salary:** generated annual gross compensation; not reported, surveyed, or inflation-adjusted.
        - **Experience:** integer years in the generator's cross-section; not verified tenure.
        - **Skill salary difference:** salary ratios for skill holders versus non-holders, paired within
          industry, experience band, and macro-region; it is an association in synthetic data, not a
          causal effect or a return on training.
        - **Career-cohort prevalence change:** the share of generated profiles with a skill among
          career starts from 2021 onward versus starts through 2018; not job-posting demand over time.
        - **Promotion speed, tenure, stability, and forecast:** generator-defined or model-generated
          scenario measures; not observed outcomes or personalized predictions.
        - **Cost-adjusted salary:** salary divided by the synthetic city index and multiplied by 100.
          It is a demonstrator, not a purchasing-power or living-cost estimate.
        """
    )
    st.warning(
        "The generator intentionally encodes relationships between experience, skills, industry, "
        "location, education, employer type, and salary. Group differences therefore describe the "
        "generator's assumptions and random variation—not Germany's labor market. Do not use the "
        "results for salary negotiation, hiring, or career decisions without validated external data."
    )


def main() -> None:
    _style()
    with st.sidebar:
        st.markdown('<p class="hero-kicker">Labor market intelligence</p>', unsafe_allow_html=True)
        st.title("Career Path\nAnalytics")
        page = st.radio("Workspace", PAGES, label_visibility="collapsed")
        st.divider()
        st.selectbox("Display mode", ["Dark", "Light"], key="display_mode")
        st.markdown("#### Filters")
        selected_industries = st.multiselect("Industry", INDUSTRIES, default=list(INDUSTRIES))
        selected_regions = st.multiselect(
            "German region",
            ["Central Germany", "East Germany", "North Germany", "South Germany", "West Germany"],
            default=["Central Germany", "East Germany", "North Germany", "South Germany", "West Germany"],
        )
        selected_states = st.multiselect("Federal state", GERMAN_STATES, default=list(GERMAN_STATES))
        selected_company_types = st.multiselect("Employer type", COMPANY_TYPES, default=list(COMPANY_TYPES))
        experience_range = st.slider("Years of experience", 0, 15, (0, 15))

    data = generate_professionals()
    filtered = data[
        data["Industry"].isin(selected_industries)
        & data["Region"].isin(selected_regions)
        & data["State"].isin(selected_states)
        & data["Company_Type"].isin(selected_company_types)
        & data["Years_Experience"].between(experience_range[0], experience_range[1])
    ]
    if filtered.empty:
        st.title("Career Path Analytics")
        st.warning("No professionals match the selected filters. Select at least one industry, region, company type, and experience level.")
        return

    st.markdown('<p class="hero-kicker">Career intelligence · Germany · synthetic market sample</p>', unsafe_allow_html=True)
    st.title(page)
    st.markdown(
        '<p class="hero-copy">Understand how experience, skills, industry, and location shape compensation and career progression.</p>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"{len(filtered):,} professionals · {filtered['Industry'].nunique()} industries · "
        f"{filtered['City'].nunique()} cities · {filtered['State'].nunique()} federal states · gross salary in EUR"
    )

    skill_pages = {
        "Executive Dashboard",
        "Skill Impact",
        "AI Career Advisor",
        "Insights Engine",
    }
    skills = (
        cached_skill_impact(_skill_input(filtered))
        if page in skill_pages
        else pd.DataFrame()
    )

    if page == "Executive Dashboard":
        render_dashboard(filtered, skills)
    elif page == "Salary Analytics":
        render_salary_analytics(filtered)
    elif page == "Career Path Explorer":
        render_career_explorer(data)
    elif page == "Skill Impact":
        render_skill_impact(filtered, skills)
    elif page == "Geographic Analysis":
        render_geography(filtered)
    elif page == "Industry Comparison":
        render_industries(filtered)
    elif page == "Career Growth Forecast":
        render_forecast(data)
    elif page == "AI Career Advisor":
        render_advisor(filtered, skills, configured_api_key())
    elif page == "Insights Engine":
        render_insights(filtered, skills)
    elif page == "Data & Methodology":
        render_data_methodology()


if __name__ == "__main__":
    main()
