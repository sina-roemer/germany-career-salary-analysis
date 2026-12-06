# Career Path Analytics

An English-language Streamlit portfolio project for exploring how experience, skills, industry, and location relate to career development and salary in Germany.

**Public repository:** [https://github.com/sina-roemer/germany-career-salary-analysis](https://github.com/sina-roemer/germany-career-salary-analysis)

> **Data transparency:** This project does not use real salaries, job postings, employee records, or any external labor-market dataset. Its 100,000 professional profiles are synthetic and generated deterministically by [`career_analytics/data.py`](career_analytics/data.py). Salary and career patterns are illustrative properties of the generator, not findings about Germany's labor market.

## Portfolio work sample

- [Three-page PDF portfolio](outputs/work_sample.pdf)
- [Paste-ready application description](outputs/application_description.txt)
- [Reproducible sample metrics](outputs/analysis_metrics.json)
- [Platform, code, and SQL screenshots](outputs/portfolio_assets/)

The PDF includes actual platform screenshots, the chart implementation, and an executed SQLite query. Its headline comparison is calculated from the same seed-42 sample and analytics functions used by the app: median modeled gross salary is EUR 27,700 at 0 years of experience and EUR 112,300 at 15 years (+305%). This relationship is deliberately encoded in the synthetic salary formula. It is not an observed return to experience or a real-world estimate.

## Explore the platform

Run the app to filter and compare:

- Gross salary distributions by years of experience, industry, city, education, and employer type.
- German city and federal-state salary comparisons, including a clearly marked synthetic cost index.
- Skill-holder and peer comparisons matched by industry, experience band, and macro-region.
- Industry summaries and illustrative career paths.
- Synthetic-data forecasts and generated executive summaries.
- A dedicated **Data & Methodology** page explaining assumptions and limitations.

The skill, location, career, and forecast views are demonstrations. Their underlying measures must not be interpreted as causal effects, real compensation benchmarks, job-posting demand, or validated career predictions.

## Data source, scope, and definitions

### Source and loading

The sole data source is the deterministic generator in `career_analytics/data.py`. No data file needs to be downloaded: the app generates the dataset in memory with seed `42` and caches it during a Streamlit session. Use `generate_professionals(size=..., seed=...)` to create a different reproducible synthetic sample. The generator is the source of the values and of its documented taxonomies; it is not an external evidence source.

The default sample contains 100,000 rows, 600 fictional companies, 20 Germany-relevant industry labels, 50 German cities, all 16 federal states, five broad synthetic regions, and integer experience values from 0 to 15. Each row represents a modeled professional snapshot. Career start years are derived from experience and the generator's fixed 2026 reference year; rows are not linked longitudinal histories.

### Field definitions

| Fields | Definition in this project |
| --- | --- |
| `Person_ID` | Generated row identifier; not a real or pseudonymized person. |
| `Industry`, `Company`, `Company_Type` | Generator-assigned industry category, fictional company name, and synthetic employer category. |
| `Location`, `City`, `State`, `Region`, `Country`, `Country_ISO` | Generated German geography. City coordinates are fixed in the generator. |
| `Education` | One generated education category from the Germany-oriented taxonomy; not a verified qualification. |
| `Skills` and `has_skill_*` | Generated skills list and matching boolean feature columns; not extracted from CVs or job ads. |
| `Years_Experience`, `Career_Level`, `Career_Level_Index`, `Current_Role`, `Previous_Role`, `Role_Family` | Generator-defined experience, level, and role labels; not verified career histories. |
| `Salary` | Modeled annual gross salary in EUR, clipped to EUR 22,000–420,000 and rounded to EUR 100. Not observed, net, or inflation-adjusted pay. |
| `Salary_Growth_Rate` | Generator-defined annual growth parameter with random variation; not measured individual wage growth. |
| `Promotion_Date`, `Promotion_Speed_Years` | Generated promotion timing and modeled average speed; not recorded promotion events. |
| `Average_Tenure_Years`, `Career_Stability_Score` | Generator-defined illustrative indicators; not observed tenure or employment stability. |
| `Cost_of_Living_Index` | Fictional city index, normalized around Germany = 100. It is not sourced price, rent, purchasing-power, or cost-of-living data. |
| `Latitude`, `Longitude` | Static city coordinates used to place map markers. |

### Analytical definitions

- **Experience salary chart:** arithmetic mean and median of generated `Salary` at each integer `Years_Experience`.
- **Skill salary difference:** within each industry × macro-region × experience-band subgroup with at least three skill holders and three non-holders, compare their mean salaries. Average the subgroup percentage differences using the smaller side's sample count as its weight. This descriptive matched association does not control for all covariates and does not estimate a causal skill premium.
- **Skill growth difference:** apply the same subgroup matching and weights to the generated `Salary_Growth_Rate`.
- **Career-cohort prevalence change:** compare generated skill prevalence for profiles whose generated career start is 2021 or later against starts through 2018. It is a generator-cohort comparison, not hiring demand over time.
- **Cost-adjusted salary:** divide generated salary by the synthetic city index and multiply by 100. It is a demo calculation, not purchasing-power parity.
- **Forecast:** a scikit-learn model trained and validated on generated profiles and generated future targets. Its test error and range describe that synthetic setup only.

### Limitations and responsible interpretation

The salary formula intentionally includes experience, career level, industry, location, education, employer type, skills, and random variation. Consequently, observed patterns reflect specified assumptions plus randomness. The cross-section cannot establish what happens to an individual over time, whether skills cause higher pay, or whether the results represent workers or vacancies in Germany. The synthetic location index, tenure, promotion, stability, and forecast measures are not evidence. Use the app to explore analytical methods and formulate questions; replace the generator with documented, licensed, validated data before making market or people decisions.

## Project structure

```text
CareerPathAnalytics/
├── app.py
├── career_analytics/
│   ├── advisor.py
│   ├── analytics.py
│   ├── data.py
│   └── forecast.py
├── scripts/
│   ├── build_portfolio_pdf.py
│   └── build_work_sample.py
├── outputs/
│   ├── analysis_metrics.json
│   ├── application_description.txt
│   ├── portfolio_assets/
│   └── work_sample.pdf
├── tests/
├── requirements.txt
└── README.md
```

## Run locally

Requires Python 3.10 or later.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

To regenerate the three-page PDF and its SQL/code visuals, first run the Streamlit app and save a dashboard screenshot and salary-by-experience chart in `outputs/portfolio_assets/`. Then run:

```powershell
python scripts/build_portfolio_pdf.py
```

The portfolio PDF builder uses Pillow and Microsoft Edge (headless print-to-PDF). To regenerate the optional one-page brief as `outputs/work_sample_brief.pdf`, plus the application text and exact seed-42 metrics, run `python scripts/build_work_sample.py`. Run tests with `pip install -r requirements-dev.txt` followed by `pytest`.

## Optional OpenAI advisor

All analysis pages run without an API key. To enable the optional advisor, set `OPENAI_API_KEY` in the environment or in the ignored `.streamlit/secrets.toml`. The advisor receives the user's question and aggregate dashboard context. Do not enter sensitive personal information.

## Roadmap

- Replace synthetic inputs with a documented, licensed Germany-focused dataset and repeatable ingestion process.
- Add subgroup confidence intervals and minimum-sample controls.
- Validate role transitions with genuine longitudinal career records.
- Replace the fictional cost index with a cited and methodologically comparable source.
- Validate forecast calibration against real held-out career outcomes.
- Ground AI responses in cited, verifiable labor-market sources.
