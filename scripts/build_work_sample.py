"""Build an optional one-page brief and data-derived application summary."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from career_analytics.analytics import dashboard_kpis, salary_by_category, salary_by_experience
from career_analytics.data import generate_professionals

OUTPUTS = ROOT / "outputs"
PAGE_WIDTH = 612
PAGE_HEIGHT = 792


def _number(value: float) -> str:
    return f"{value:,.0f}"


def _pdf_string(value: str) -> str:
    encoded = value.encode("cp1252")
    return "<" + encoded.hex().upper() + ">"


def _text(
    commands: list[str],
    x: float,
    y: float,
    value: str,
    size: float = 9,
    color: tuple[float, float, float] = (0.12, 0.18, 0.27),
    font: str = "F1",
) -> None:
    commands.extend(
        [
            f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg",
            f"BT /{font} {size:.1f} Tf {x:.1f} {y:.1f} Td {_pdf_string(value)} Tj ET",
        ]
    )


def _rect(
    commands: list[str],
    x: float,
    y: float,
    width: float,
    height: float,
    color: tuple[float, float, float],
) -> None:
    commands.extend(
        [
            f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg",
            f"{x:.1f} {y:.1f} {width:.1f} {height:.1f} re f",
        ]
    )


def _line(
    commands: list[str],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: tuple[float, float, float] = (0.24, 0.72, 0.67),
    width: float = 1.5,
) -> None:
    commands.extend(
        [
            f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG",
            f"{width:.1f} w",
            f"{x1:.1f} {y1:.1f} m {x2:.1f} {y2:.1f} l S",
        ]
    )


def _chart_experience(commands: list[str], salaries: pd.DataFrame) -> None:
    left, bottom, width, height = 60.0, 340.0, 238.0, 130.0
    _text(commands, left, 493, "Median modeled salary by experience", 10, font="F2")
    _text(commands, left, 480, "Gross annual EUR | synthetic sample", 7.5, (0.38, 0.44, 0.52))

    max_salary = 125_000.0
    for guide in (0, 50_000, 100_000):
        y = bottom + height * guide / max_salary
        _line(commands, left, y, left + width, y, (0.87, 0.90, 0.93), 0.6)
        _text(commands, left - 39, y - 2, f"{guide // 1000}k", 7, (0.38, 0.44, 0.52))

    values = salaries["Median"].to_list()
    years = salaries["Years_Experience"].to_list()
    points = [
        (left + width * year / 15, bottom + height * salary / max_salary)
        for year, salary in zip(years, values)
    ]
    for start, end in zip(points, points[1:]):
        _line(commands, start[0], start[1], end[0], end[1])
    for year in (0, 3, 6, 9, 12, 15):
        x = left + width * year / 15
        _text(commands, x - 3, bottom - 13, str(year), 7, (0.38, 0.44, 0.52))
    _text(commands, left + width / 2 - 22, bottom - 25, "Years of experience", 7.5, (0.38, 0.44, 0.52))

    first = salaries.loc[salaries["Years_Experience"] == 0, "Median"].iloc[0]
    last = salaries.loc[salaries["Years_Experience"] == 15, "Median"].iloc[0]
    _text(commands, points[0][0] + 5, points[0][1] + 7, f"EUR {_number(first)}", 7, (0.10, 0.46, 0.45))
    _text(commands, points[-1][0] - 61, points[-1][1] + 8, f"EUR {_number(last)}", 7, (0.10, 0.46, 0.45))


def _chart_industries(commands: list[str], industries: pd.DataFrame) -> None:
    left = 340.0
    _text(commands, left, 493, "Highest average salary by industry", 10, font="F2")
    _text(commands, left, 480, "Top 5 in the same generated sample", 7.5, (0.38, 0.44, 0.52))

    maximum = float(industries["Average Salary"].max())
    bar_x = left + 103
    bar_width = 119
    for index, (_, row) in enumerate(industries.sort_values("Average Salary").iterrows(), start=0):
        y = 455 - index * 24
        label = row.Industry
        if label == "Chemicals & Pharmaceuticals":
            label = "Chemicals & Pharma"
        elif label == "Technology & Software":
            label = "Technology & Software"
        elif len(label) > 19:
            label = label[:18] + "..."
        _text(commands, left, y + 4, label, 7.2, (0.23, 0.29, 0.37))
        value = float(row["Average Salary"])
        _rect(commands, bar_x, y, bar_width * value / maximum, 12, (0.24, 0.72, 0.67))
        _text(commands, bar_x + bar_width + 5, y + 3, f"{_number(value)}", 6.8, (0.23, 0.29, 0.37))


def _pdf_document(commands: list[str]) -> bytes:
    stream = "\n".join(commands).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
        ),
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")
    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


def build() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    data = generate_professionals(size=100_000, seed=42)
    kpis = dashboard_kpis(data)
    experience = salary_by_experience(data)
    industries = salary_by_category(data, "Industry").head(5)
    salary_at_zero = float(experience.loc[experience["Years_Experience"] == 0, "Median"].iloc[0])
    salary_at_fifteen = float(experience.loc[experience["Years_Experience"] == 15, "Median"].iloc[0])
    change_pct = (salary_at_fifteen / salary_at_zero - 1) * 100

    description = (
        f"Within this synthetic sample, median modeled gross salary is "
        f"EUR {_number(salary_at_fifteen)} after 15 years versus EUR "
        f"{_number(salary_at_zero)} at zero years - about {change_pct:.0f}% higher by design, "
        "not an observed market effect. The Streamlit platform filters 100,000 generated "
        "profiles across 20 industries, 50 German cities, 16 states, skills, and experience; it "
        "compares salary distributions and matched-peer skill differences. Transparent "
        "assumptions help frame segmentation questions, but without observed payroll or "
        "longitudinal data, results cannot support causal or market-wide conclusions."
    )
    word_count = len(re.findall(r"\b[\w€-]+\b", description))
    if not 50 <= word_count <= 80:
        raise ValueError(f"Application description must be 50-80 words; found {word_count}.")
    (OUTPUTS / "application_description.txt").write_text(description + "\n", encoding="utf-8")

    commands: list[str] = []
    _rect(commands, 0, 0, PAGE_WIDTH, PAGE_HEIGHT, (1.0, 1.0, 1.0))
    _rect(commands, 0, 690, PAGE_WIDTH, 102, (0.06, 0.10, 0.17))
    _text(commands, 42, 760, "GERMANY | CAREER & SALARY ANALYTICS", 8, (0.40, 0.86, 0.80), "F2")
    _text(commands, 42, 733, "Career Path Analytics", 23, (1.0, 1.0, 1.0), "F2")
    _text(commands, 42, 710, "A transparent, synthetic-data exploration platform", 11, (0.82, 0.87, 0.92))

    _rect(commands, 42, 594, 528, 76, (0.93, 0.97, 0.96))
    _text(commands, 56, 650, "KEY RESULT | GENERATED SAMPLE, NOT A MARKET ESTIMATE", 8, (0.10, 0.46, 0.45), "F2")
    _text(
        commands,
        56,
        628,
        f"Median modeled salary: EUR {_number(salary_at_fifteen)} at 15 years",
        12,
        (0.06, 0.10, 0.17),
        "F2",
    )
    _text(
        commands,
        56,
        609,
        f"versus EUR {_number(salary_at_zero)} at 0 years (+{change_pct:.0f}%). This experience pattern is built into the generator.",
        8.5,
        (0.23, 0.29, 0.37),
    )
    _text(
        commands,
        42,
        574,
        "QUESTION | How do experience and industry relate to modeled salary in this sample?",
        8.5,
        (0.23, 0.29, 0.37),
        "F2",
    )

    _chart_experience(commands, experience)
    _chart_industries(commands, industries)

    _line(commands, 42, 305, 570, 305, (0.87, 0.90, 0.93), 0.8)
    _text(commands, 42, 285, "DATA SOURCE & SCOPE", 8, (0.10, 0.46, 0.45), "F2")
    _text(
        commands,
        42,
        267,
        f"{kpis['professionals']:,} synthetic snapshots | 20 industries | 50 cities | 16 states | 600 fictional companies",
        8.5,
        (0.12, 0.18, 0.27),
    )
    _text(
        commands,
        42,
        250,
        "Source: career_analytics/data.py, fixed seed 42; no external labor-market dataset is used.",
        8.5,
        (0.12, 0.18, 0.27),
    )
    _text(
        commands,
        42,
        233,
        "Salary is modeled annual gross EUR; experience is a generated 0-15 year cross-section.",
        8.5,
        (0.12, 0.18, 0.27),
    )

    _rect(commands, 42, 112, 528, 95, (0.97, 0.97, 0.95))
    _text(commands, 56, 187, "INTERPRETATION & LIMITATION", 8, (0.69, 0.35, 0.15), "F2")
    _text(
        commands,
        56,
        168,
        "Salary, skills, industry, and location relationships are encoded by the generator.",
        8.5,
        (0.12, 0.18, 0.27),
    )
    _text(
        commands,
        56,
        151,
        "The figures demonstrate filters and comparisons; they are not observed German salaries,",
        8.5,
        (0.12, 0.18, 0.27),
    )
    _text(
        commands,
        56,
        134,
        "causal effects, or forecasts validated against real careers. Do not use for market decisions.",
        8.5,
        (0.12, 0.18, 0.27),
    )
    _text(
        commands,
        42,
        78,
        "Method: exact-year medians and industry means from the app's analytics functions; seed 42.",
        7.5,
        (0.38, 0.44, 0.52),
    )
    _text(
        commands,
        42,
        59,
        f"Sample mean salary EUR {_number(kpis['average_salary'])} | sample median EUR {_number(kpis['median_salary'])}.",
        7.5,
        (0.38, 0.44, 0.52),
    )
    pdf = _pdf_document(commands)
    if pdf.count(b"/Type /Page ") != 1:
        raise RuntimeError("The work sample PDF must contain exactly one page.")
    (OUTPUTS / "work_sample_brief.pdf").write_bytes(pdf)

    manifest = {
        "seed": 42,
        "professionals": int(kpis["professionals"]),
        "salary_at_zero_median_eur": int(salary_at_zero),
        "salary_at_fifteen_median_eur": int(salary_at_fifteen),
        "experience_median_change_percent": round(change_pct, 2),
        "average_salary_eur": round(float(kpis["average_salary"]), 2),
        "median_salary_eur": round(float(kpis["median_salary"]), 2),
        "top_industry_average_salaries_eur": [
            {"industry": row["Industry"], "average_salary": round(row["Average Salary"], 2)}
            for _, row in industries.iterrows()
        ],
        "application_description_words": word_count,
    }
    (OUTPUTS / "analysis_metrics.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    build()
