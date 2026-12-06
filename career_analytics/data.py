"""Deterministic synthetic German labor-market data for Career Path Analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

INDUSTRIES = (
    "Technology & Software",
    "Management Consulting",
    "Banking & Finance",
    "Healthcare",
    "Automotive",
    "Mechanical Engineering",
    "Industrial Manufacturing",
    "Chemicals & Pharmaceuticals",
    "Energy & Utilities",
    "Consumer Goods",
    "Retail & E-commerce",
    "Logistics & Supply Chain",
    "Telecommunications",
    "Insurance",
    "Public Sector",
    "Education & Research",
    "Media & Entertainment",
    "Construction & Real Estate",
    "Startups & Scale-ups",
    "Hospitality & Tourism",
)

SKILLS = (
    "SQL",
    "Python",
    "Data Analytics",
    "Product Management",
    "AI / Machine Learning",
    "Strategy",
    "Consulting",
    "Cloud Computing",
    "Communication",
    "Financial Modeling",
    "Leadership",
    "Project Management",
    "Excel",
    "Cybersecurity",
    "Sales",
    "Marketing",
    "Healthcare Operations",
    "Supply Chain",
    "UX Design",
    "Research",
    "SAP",
    "German Language",
    "English",
    "Embedded Systems",
    "Industrial Automation",
    "Regulatory Affairs",
)

LOCATIONS = (
    ("Berlin", "Berlin", "East Germany", 52.5200, 13.4050, 112, 1.05),
    ("Hamburg", "Hamburg", "North Germany", 53.5511, 9.9937, 116, 1.08),
    ("Munich", "Bayern", "South Germany", 48.1351, 11.5820, 130, 1.18),
    ("Cologne", "Nordrhein-Westfalen", "West Germany", 50.9375, 6.9603, 115, 1.06),
    ("Frankfurt am Main", "Hessen", "Central Germany", 50.1109, 8.6821, 122, 1.17),
    ("Stuttgart", "Baden-Württemberg", "South Germany", 48.7758, 9.1829, 122, 1.16),
    ("Düsseldorf", "Nordrhein-Westfalen", "West Germany", 51.2277, 6.7735, 117, 1.12),
    ("Leipzig", "Sachsen", "East Germany", 51.3397, 12.3731, 98, 0.93),
    ("Dortmund", "Nordrhein-Westfalen", "West Germany", 51.5136, 7.4653, 103, 0.97),
    ("Essen", "Nordrhein-Westfalen", "West Germany", 51.4556, 7.0116, 103, 0.99),
    ("Bremen", "Bremen", "North Germany", 53.0793, 8.8017, 105, 1.00),
    ("Dresden", "Sachsen", "East Germany", 51.0504, 13.7373, 100, 0.96),
    ("Hanover", "Niedersachsen", "North Germany", 52.3759, 9.7320, 107, 1.03),
    ("Nuremberg", "Bayern", "South Germany", 49.4521, 11.0767, 110, 1.05),
    ("Duisburg", "Nordrhein-Westfalen", "West Germany", 51.4344, 6.7623, 99, 0.94),
    ("Bochum", "Nordrhein-Westfalen", "West Germany", 51.4818, 7.2162, 100, 0.95),
    ("Wuppertal", "Nordrhein-Westfalen", "West Germany", 51.2562, 7.1508, 101, 0.96),
    ("Bielefeld", "Nordrhein-Westfalen", "West Germany", 52.0302, 8.5325, 102, 0.98),
    ("Bonn", "Nordrhein-Westfalen", "West Germany", 50.7374, 7.0982, 111, 1.05),
    ("Münster", "Nordrhein-Westfalen", "West Germany", 51.9607, 7.6261, 111, 1.04),
    ("Karlsruhe", "Baden-Württemberg", "South Germany", 49.0069, 8.4037, 111, 1.08),
    ("Mannheim", "Baden-Württemberg", "South Germany", 49.4875, 8.4660, 110, 1.07),
    ("Augsburg", "Bayern", "South Germany", 48.3705, 10.8978, 109, 1.02),
    ("Wiesbaden", "Hessen", "Central Germany", 50.0826, 8.2410, 115, 1.08),
    ("Gelsenkirchen", "Nordrhein-Westfalen", "West Germany", 51.5177, 7.0857, 95, 0.91),
    ("Mönchengladbach", "Nordrhein-Westfalen", "West Germany", 51.1805, 6.4428, 102, 0.97),
    ("Braunschweig", "Niedersachsen", "North Germany", 52.2689, 10.5268, 104, 1.00),
    ("Chemnitz", "Sachsen", "East Germany", 50.8278, 12.9214, 92, 0.91),
    ("Kiel", "Schleswig-Holstein", "North Germany", 54.3233, 10.1228, 109, 1.02),
    ("Aachen", "Nordrhein-Westfalen", "West Germany", 50.7753, 6.0839, 107, 1.01),
    ("Halle (Saale)", "Sachsen-Anhalt", "East Germany", 51.4969, 11.9688, 93, 0.90),
    ("Magdeburg", "Sachsen-Anhalt", "East Germany", 52.1205, 11.6276, 94, 0.92),
    ("Freiburg im Breisgau", "Baden-Württemberg", "South Germany", 47.9990, 7.8421, 118, 1.08),
    ("Krefeld", "Nordrhein-Westfalen", "West Germany", 51.3388, 6.5853, 103, 0.97),
    ("Lübeck", "Schleswig-Holstein", "North Germany", 53.8655, 10.6866, 106, 1.00),
    ("Oberhausen", "Nordrhein-Westfalen", "West Germany", 51.4963, 6.8638, 99, 0.94),
    ("Erfurt", "Thüringen", "East Germany", 50.9848, 11.0299, 101, 0.97),
    ("Mainz", "Rheinland-Pfalz", "West Germany", 49.9929, 8.2473, 114, 1.07),
    ("Rostock", "Mecklenburg-Vorpommern", "North Germany", 54.0924, 12.0991, 105, 0.98),
    ("Kassel", "Hessen", "Central Germany", 51.3127, 9.4797, 105, 1.00),
    ("Hagen", "Nordrhein-Westfalen", "West Germany", 51.3671, 7.4633, 98, 0.93),
    ("Saarbrücken", "Saarland", "West Germany", 49.2402, 6.9969, 103, 0.97),
    ("Potsdam", "Brandenburg", "East Germany", 52.3906, 13.0645, 116, 1.04),
    ("Oldenburg", "Niedersachsen", "North Germany", 53.1435, 8.2146, 105, 0.99),
    ("Leverkusen", "Nordrhein-Westfalen", "West Germany", 51.0459, 7.0192, 110, 1.05),
    ("Osnabrück", "Niedersachsen", "North Germany", 52.2799, 8.0472, 103, 0.98),
    ("Solingen", "Nordrhein-Westfalen", "West Germany", 51.1652, 7.0671, 101, 0.96),
    ("Heidelberg", "Baden-Württemberg", "South Germany", 49.3988, 8.6724, 119, 1.10),
    ("Darmstadt", "Hessen", "Central Germany", 49.8728, 8.6512, 116, 1.12),
    ("Regensburg", "Bayern", "South Germany", 49.0134, 12.1016, 108, 1.04),
)

GERMAN_STATES = (
    "Baden-Württemberg",
    "Bayern",
    "Berlin",
    "Brandenburg",
    "Bremen",
    "Hamburg",
    "Hessen",
    "Mecklenburg-Vorpommern",
    "Niedersachsen",
    "Nordrhein-Westfalen",
    "Rheinland-Pfalz",
    "Saarland",
    "Sachsen",
    "Sachsen-Anhalt",
    "Schleswig-Holstein",
    "Thüringen",
)

ROLE_PATHS = {
    "Business": ("Business Analyst", "Senior Analyst", "Manager", "Senior Manager", "Director"),
    "Technology": (
        "Software Engineer",
        "Senior Software Engineer",
        "Engineering Manager",
        "Senior Engineering Manager",
        "Director of Engineering",
    ),
    "Data": ("Data Analyst", "Senior Data Analyst", "Analytics Manager", "Senior Analytics Manager", "Director of Analytics"),
    "Consulting": ("Consultant", "Senior Consultant", "Manager", "Principal", "Partner"),
    "Product": (
        "Associate Product Manager",
        "Product Manager",
        "Senior Product Manager",
        "Director of Product",
        "VP of Product",
    ),
    "Finance": (
        "Financial Analyst",
        "Senior Financial Analyst",
        "Finance Manager",
        "Senior Finance Manager",
        "Director of Finance",
    ),
    "Sales": ("Sales Representative", "Account Executive", "Sales Manager", "Director of Sales", "VP of Sales"),
    "Healthcare": (
        "Clinical Analyst",
        "Senior Clinical Analyst",
        "Operations Manager",
        "Senior Operations Manager",
        "Director of Operations",
    ),
    "Marketing": ("Marketing Associate", "Marketing Specialist", "Marketing Manager", "Senior Marketing Manager", "Director of Marketing"),
}

INDUSTRY_FAMILIES = {
    "Technology & Software": ("Technology", "Data", "Product"),
    "Management Consulting": ("Consulting", "Business", "Data"),
    "Banking & Finance": ("Finance", "Business", "Data"),
    "Healthcare": ("Healthcare", "Business", "Data"),
    "Automotive": ("Technology", "Business", "Finance"),
    "Mechanical Engineering": ("Technology", "Business", "Data"),
    "Industrial Manufacturing": ("Technology", "Business", "Finance"),
    "Chemicals & Pharmaceuticals": ("Healthcare", "Data", "Sales"),
    "Energy & Utilities": ("Technology", "Business", "Finance"),
    "Consumer Goods": ("Marketing", "Business", "Sales"),
    "Retail & E-commerce": ("Sales", "Marketing", "Business"),
    "Logistics & Supply Chain": ("Business", "Technology", "Data"),
    "Telecommunications": ("Technology", "Sales", "Data"),
    "Insurance": ("Finance", "Data", "Business"),
    "Public Sector": ("Business", "Data", "Healthcare"),
    "Education & Research": ("Business", "Data", "Marketing"),
    "Media & Entertainment": ("Marketing", "Technology", "Data"),
    "Construction & Real Estate": ("Sales", "Finance", "Business"),
    "Startups & Scale-ups": ("Technology", "Product", "Sales", "Data"),
    "Hospitality & Tourism": ("Sales", "Marketing", "Business"),
}

INDUSTRY_GROWTH = {
    "Technology & Software": 0.064,
    "Management Consulting": 0.062,
    "Banking & Finance": 0.054,
    "Healthcare": 0.048,
    "Automotive": 0.046,
    "Mechanical Engineering": 0.047,
    "Industrial Manufacturing": 0.045,
    "Chemicals & Pharmaceuticals": 0.052,
    "Energy & Utilities": 0.050,
    "Consumer Goods": 0.043,
    "Retail & E-commerce": 0.044,
    "Logistics & Supply Chain": 0.047,
    "Telecommunications": 0.045,
    "Insurance": 0.046,
    "Public Sector": 0.038,
    "Education & Research": 0.040,
    "Media & Entertainment": 0.044,
    "Construction & Real Estate": 0.043,
    "Startups & Scale-ups": 0.059,
    "Hospitality & Tourism": 0.041,
}

INDUSTRY_PREMIUM = {name: 0.0 for name in INDUSTRIES}
INDUSTRY_PREMIUM.update(
    {
        "Technology & Software": 0.12,
        "Management Consulting": 0.10,
        "Banking & Finance": 0.11,
        "Chemicals & Pharmaceuticals": 0.09,
        "Startups & Scale-ups": 0.06,
        "Automotive": 0.08,
        "Mechanical Engineering": 0.07,
        "Industrial Manufacturing": 0.05,
    }
)

SKILL_PREMIUMS = {
    "SQL": 0.035,
    "Python": 0.055,
    "Data Analytics": 0.050,
    "Product Management": 0.060,
    "AI / Machine Learning": 0.085,
    "Strategy": 0.050,
    "Consulting": 0.045,
    "Cloud Computing": 0.060,
    "Communication": 0.025,
    "Financial Modeling": 0.045,
    "Leadership": 0.055,
    "Project Management": 0.035,
    "Excel": 0.018,
    "Cybersecurity": 0.060,
    "Sales": 0.035,
    "Marketing": 0.030,
    "Healthcare Operations": 0.035,
    "Supply Chain": 0.030,
    "UX Design": 0.035,
    "Research": 0.025,
    "SAP": 0.055,
    "German Language": 0.010,
    "English": 0.020,
    "Embedded Systems": 0.045,
    "Industrial Automation": 0.045,
    "Regulatory Affairs": 0.040,
}

SKILL_PROPENSITY = {
    "SQL": 0.27,
    "Python": 0.21,
    "Data Analytics": 0.23,
    "Product Management": 0.13,
    "AI / Machine Learning": 0.10,
    "Strategy": 0.15,
    "Consulting": 0.12,
    "Cloud Computing": 0.12,
    "Communication": 0.48,
    "Financial Modeling": 0.14,
    "Leadership": 0.22,
    "Project Management": 0.25,
    "Excel": 0.42,
    "Cybersecurity": 0.08,
    "Sales": 0.18,
    "Marketing": 0.14,
    "Healthcare Operations": 0.10,
    "Supply Chain": 0.12,
    "UX Design": 0.09,
    "Research": 0.15,
    "SAP": 0.16,
    "German Language": 0.84,
    "English": 0.56,
    "Embedded Systems": 0.08,
    "Industrial Automation": 0.11,
    "Regulatory Affairs": 0.08,
}

EDUCATION_LEVELS = (
    "Hauptschulabschluss",
    "Mittlere Reife",
    "Abitur / Fachhochschulreife",
    "Berufsausbildung",
    "Bachelor",
    "Master",
    "Diplom / Staatsexamen",
    "Promotion",
    "MBA",
)
EDUCATION_MULTIPLIERS = {
    "Hauptschulabschluss": 0.82,
    "Mittlere Reife": 0.88,
    "Abitur / Fachhochschulreife": 0.94,
    "Berufsausbildung": 0.98,
    "Bachelor": 1.00,
    "Master": 1.08,
    "Diplom / Staatsexamen": 1.10,
    "Promotion": 1.09,
    "MBA": 1.12,
}
COMPANY_TYPES = ("Mittelstand", "Large Enterprise", "Startup / Scale-up", "Public Sector", "Nonprofit")
CAREER_LEVELS = ("Entry", "Early Career", "Mid Career", "Senior", "Executive")
CURRENCY_SYMBOL = "€"
CURRENCY_CODE = "EUR"
GERMAN_COMPANY_PREFIXES = (
    "Nordstern",
    "Rheinblick",
    "Hansewerk",
    "Alpenblick",
    "Elbwerk",
    "Mainbogen",
    "Weserraum",
    "Bergquell",
    "Klarfeld",
    "Sonnenfels",
    "Morgenrot",
    "Waldheim",
)
GERMAN_COMPANY_SUFFIXES = (
    "Systems GmbH",
    "Industrie AG",
    "Digital GmbH",
    "Technik GmbH",
    "Holding SE",
    "Lösungen GmbH",
    "Werke KG",
    "Services GmbH",
)


def skill_column(skill: str) -> str:
    """Return a stable dataframe feature name for a skill."""
    slug = "".join(character.lower() if character.isalnum() else "_" for character in skill)
    return f"has_skill_{slug.strip('_')}"


@st.cache_data(show_spinner=False)
def generate_professionals(size: int = 100_000, seed: int = 42) -> pd.DataFrame:
    """Create a reproducible synthetic cross-section of professionals."""
    if size < 1:
        raise ValueError("size must be at least 1")

    rng = np.random.default_rng(seed)
    experience = rng.integers(0, 16, size=size)
    career_index = np.select(
        [experience < 3, experience < 6, experience < 9, experience < 12],
        [0, 1, 2, 3],
        default=4,
    ).astype(int)
    industries = rng.choice(INDUSTRIES, size=size)
    location_idx = rng.integers(0, len(LOCATIONS), size=size)
    company_idx = rng.integers(0, 600, size=size)
    company_types = rng.choice(COMPANY_TYPES, size=size, p=[0.35, 0.25, 0.15, 0.20, 0.05])
    education = rng.choice(
        EDUCATION_LEVELS,
        size=size,
        p=[0.04, 0.08, 0.17, 0.23, 0.18, 0.18, 0.07, 0.03, 0.02],
    )

    location_fields = np.asarray(LOCATIONS, dtype=object)[location_idx]
    city_names = location_fields[:, 0]
    states = location_fields[:, 1]
    regions = location_fields[:, 2]
    latitudes = location_fields[:, 3].astype(float)
    longitudes = location_fields[:, 4].astype(float)
    col_index = location_fields[:, 5].astype(float)
    location_pay = location_fields[:, 6].astype(float)

    families = np.empty(size, dtype=object)
    for industry, family_options in INDUSTRY_FAMILIES.items():
        mask = industries == industry
        families[mask] = rng.choice(family_options, size=int(mask.sum()))
    paths = [ROLE_PATHS[family] for family in families]
    roles = np.fromiter((paths[i][career_index[i]] for i in range(size)), dtype=object, count=size)
    previous_roles = np.fromiter(
        (
            paths[i][career_index[i] - 1] if career_index[i] > 0 else "Early-career entry"
            for i in range(size)
        ),
        dtype=object,
        count=size,
    )

    skill_flags: dict[str, np.ndarray] = {}
    skill_premium = np.zeros(size)
    for skill in SKILLS:
        probability = SKILL_PROPENSITY[skill] + np.where(career_index >= 2, 0.035, 0.0)
        if skill in ("SQL", "Python", "Data Analytics", "AI / Machine Learning", "Cloud Computing"):
            probability += np.isin(families, ("Technology", "Data", "Product")) * 0.20
            probability += np.isin(
                industries,
                (
                    "Technology & Software",
                    "Banking & Finance",
                    "Management Consulting",
                    "Startups & Scale-ups",
                ),
            ) * 0.04
        if skill == "Consulting":
            probability += np.isin(industries, ("Management Consulting", "Banking & Finance")) * 0.22
        if skill == "Healthcare Operations":
            probability += np.isin(industries, ("Healthcare", "Chemicals & Pharmaceuticals")) * 0.34
        if skill in ("Financial Modeling", "Excel"):
            probability += np.isin(families, ("Finance", "Business")) * 0.18
        if skill == "Sales":
            probability += np.isin(families, ("Sales", "Marketing")) * 0.22
        if skill == "Marketing":
            probability += np.isin(families, ("Marketing", "Product")) * 0.18
        if skill == "SAP":
            probability += np.isin(
                industries,
                (
                    "Automotive",
                    "Banking & Finance",
                    "Chemicals & Pharmaceuticals",
                    "Industrial Manufacturing",
                    "Logistics & Supply Chain",
                    "Management Consulting",
                    "Mechanical Engineering",
                ),
            ) * 0.28
        if skill == "Embedded Systems":
            probability += np.isin(industries, ("Automotive", "Mechanical Engineering", "Technology & Software")) * 0.30
        if skill == "Industrial Automation":
            probability += np.isin(
                industries,
                ("Automotive", "Industrial Manufacturing", "Mechanical Engineering"),
            ) * 0.36
        if skill == "Regulatory Affairs":
            probability += np.isin(industries, ("Banking & Finance", "Chemicals & Pharmaceuticals", "Healthcare")) * 0.24
        probability = np.clip(probability, 0.03, 0.90)
        has_skill = rng.random(size) < probability
        skill_flags[skill_column(skill)] = has_skill
        skill_premium += has_skill * SKILL_PREMIUMS[skill]

    skill_lists = [
        ", ".join(skill for skill in SKILLS if skill_flags[skill_column(skill)][index])
        for index in range(size)
    ]

    industry_premium = np.array([INDUSTRY_PREMIUM[value] for value in industries])
    industry_growth = np.array([INDUSTRY_GROWTH[value] for value in industries])
    education_factor = np.array([EDUCATION_MULTIPLIERS[value] for value in education])
    level_factor = np.array([0.88, 1.00, 1.18, 1.43, 1.74])[career_index]
    company_factor = np.select(
        [
            company_types == "Large Enterprise",
            company_types == "Startup / Scale-up",
            company_types == "Public Sector",
            company_types == "Nonprofit",
        ],
        [1.06, 1.02, 0.96, 0.92],
        default=1.0,
    )
    growth = (
        industry_growth
        + np.minimum(skill_premium * 0.20, 0.035)
        + np.maximum(0.0, 0.010 - experience * 0.0007)
        + rng.normal(0.0, 0.012, size=size)
    ).clip(0.02, 0.12)
    salary = (
        24_500
        * (1.047**experience)
        * level_factor
        * (1.0 + industry_premium)
        * location_pay
        * education_factor
        * company_factor
        * (1.0 + skill_premium)
        * rng.lognormal(mean=0.0, sigma=0.13, size=size)
    )
    salary = np.round(np.clip(salary, 22_000, 420_000) / 100.0) * 100

    career_start_year = 2026 - experience
    promotion_year = np.where(
        career_index == 0,
        career_start_year,
        2026 - rng.integers(1, 5, size=size),
    )
    promotion_year = np.maximum(promotion_year, career_start_year)
    promotion_speed = np.clip(
        4.25 - industry_growth * 10 + rng.normal(0.0, 0.8, size=size),
        1.5,
        6.0,
    )
    base_stability = np.select(
        [
            industries == "Public Sector",
            industries == "Healthcare",
            industries == "Startups & Scale-ups",
            industries == "Technology & Software",
            industries == "Management Consulting",
        ],
        [0.88, 0.78, 0.52, 0.66, 0.62],
        default=0.70,
    )
    stability = np.clip(base_stability + rng.normal(0.0, 0.10, size=size), 0.20, 0.99)
    average_tenure = np.clip(
        2.1 + stability * 3.7 + rng.normal(0.0, 0.8, size=size),
        1.0,
        10.0,
    )
    company_names = np.array(
        [
            f"{GERMAN_COMPANY_PREFIXES[number % len(GERMAN_COMPANY_PREFIXES)]} "
            f"{GERMAN_COMPANY_SUFFIXES[number % len(GERMAN_COMPANY_SUFFIXES)]} {number + 1:03d}"
            for number in range(600)
        ]
    )

    data = {
        "Person_ID": [f"CPA-{number:06d}" for number in range(1, size + 1)],
        "Industry": industries,
        "Company": company_names[company_idx],
        "Company_Type": company_types,
        "Location": city_names,
        "City": city_names,
        "Country": np.full(size, "Germany", dtype=object),
        "Country_ISO": np.full(size, "DEU", dtype=object),
        "Region": regions,
        "State": states,
        "Latitude": latitudes,
        "Longitude": longitudes,
        "Cost_of_Living_Index": col_index,
        "Education": education,
        "Skills": skill_lists,
        "Years_Experience": experience,
        "Current_Role": roles,
        "Previous_Role": previous_roles,
        "Salary": salary.astype(int),
        "Promotion_Date": pd.to_datetime(promotion_year.astype(str) + "-06-30"),
        "Career_Level": np.array(CAREER_LEVELS, dtype=object)[career_index],
        "Career_Level_Index": career_index,
        "Role_Family": families,
        "Promotion_Speed_Years": promotion_speed.round(1),
        "Average_Tenure_Years": average_tenure.round(1),
        "Career_Stability_Score": stability.round(3),
        "Salary_Growth_Rate": growth,
        "Career_Start_Year": career_start_year,
    }
    data.update(skill_flags)
    return pd.DataFrame(data)
