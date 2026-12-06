"""Build the three-page PDF portfolio and its reproducible SQL/code visuals."""

from __future__ import annotations

import io
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import tokenize

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
ASSETS = OUTPUTS / "portfolio_assets"
NAVY = "#0B1220"
PANEL = "#131F33"
TEXT = "#E7EDF7"
TEAL = "#53D6C6"
GRID = "#26374F"

SQL_QUERY = """SELECT Industry,
       COUNT(*) AS Professionals,
       ROUND(AVG(Salary), 0) AS Average_Gross_EUR
FROM professionals
GROUP BY Industry
ORDER BY Average_Gross_EUR DESC
LIMIT 5;"""


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    font_dir = Path(r"C:\Windows\Fonts")
    filenames = {
        "regular": "segoeui.ttf",
        "bold": "segoeuib.ttf",
        "mono": "consola.ttf",
        "mono_bold": "consolab.ttf",
    }
    return ImageFont.truetype(str(font_dir / filenames[name]), size)


def _draw_code_image(code: str, path: Path) -> None:
    lines = code.rstrip().splitlines()
    width = 1800
    header_height = 82
    line_height = 48
    height = header_height + len(lines) * line_height + 28
    image = Image.new("RGB", (width, height), NAVY)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=20, outline=GRID, width=2)
    draw.rounded_rectangle((0, 0, width - 1, header_height), radius=20, fill="#111A2A")
    draw.rectangle((0, header_height - 18, width, header_height), fill="#111A2A")
    draw.ellipse((30, 29, 46, 45), fill="#F16A62")
    draw.ellipse((58, 29, 74, 45), fill="#F3C969")
    draw.ellipse((86, 29, 102, 45), fill=TEAL)
    draw.text((132, 23), "career_analytics / analytics.py", font=_font("mono", 25), fill=TEXT)
    draw.text((width - 455, 28), "PANDAS  ·  GROUPBY", font=_font("bold", 18), fill=TEAL)

    text_font = _font("mono", 25)
    line_font = _font("mono", 20)
    color_map = {
        tokenize.NAME: TEXT,
        tokenize.OP: "#B7C7DA",
        tokenize.STRING: "#D8A5E8",
        tokenize.NUMBER: "#E6BD79",
        tokenize.COMMENT: "#72839A",
    }
    tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    by_line: dict[int, list[tokenize.TokenInfo]] = {}
    for token in tokens:
        if token.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT):
            by_line.setdefault(token.start[0], []).append(token)

    keyword_set = {"def", "return", "in"}
    for index, line in enumerate(lines, start=1):
        y = header_height + 12 + (index - 1) * line_height
        draw.text((34, y + 3), f"{index:02d}", font=line_font, fill="#64748B")
        for token in by_line.get(index, []):
            value = token.string
            color = color_map.get(token.type, TEXT)
            if token.type == tokenize.NAME and value in keyword_set:
                color = "#7CB8FF"
            elif token.type == tokenize.NAME and token.start[1] == 4 and value in {"result", "data"}:
                color = TEAL
            x = 102 + draw.textlength(line[: token.start[1]], font=text_font)
            draw.text((x, y), value, font=text_font, fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)


def _draw_sql_image(rows: list[tuple[str, int, float]], path: Path) -> None:
    width, height = 1800, 970
    image = Image.new("RGB", (width, height), NAVY)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=24, outline=GRID, width=2)
    draw.rounded_rectangle((0, 0, width - 1, 84), radius=24, fill="#111A2A")
    draw.rectangle((0, 62, width, 84), fill="#111A2A")
    draw.text((42, 22), "SQLite  /  IN-MEMORY SAMPLE", font=_font("bold", 25), fill=TEAL)
    draw.text((1220, 27), "100,000 GENERATED ROWS  ·  SEED 42", font=_font("regular", 19), fill="#9CABC0")

    code_font = _font("mono", 25)
    sql_lines = SQL_QUERY.splitlines()
    keyword_pattern = re.compile(
        r"(\bSELECT\b|\bCOUNT\b|\bAS\b|\bROUND\b|\bAVG\b|\bFROM\b|\bGROUP BY\b|\bORDER BY\b|\bDESC\b|\bLIMIT\b)",
        re.IGNORECASE,
    )
    char_width = 15
    for line_number, line in enumerate(sql_lines, start=1):
        y = 116 + (line_number - 1) * 43
        draw.text((42, y), f"{line_number:02d}", font=_font("mono", 19), fill="#64748B")
        x = 112
        for part in keyword_pattern.split(line):
            color = "#7CB8FF" if keyword_pattern.fullmatch(part) else TEXT
            draw.text((x, y), part, font=code_font, fill=color)
            x += len(part) * char_width

    separator_y = 399
    draw.line((42, separator_y, width - 42, separator_y), fill=GRID, width=2)
    draw.text((42, 423), "QUERY RESULT", font=_font("bold", 21), fill=TEAL)
    draw.text((1465, 424), f"{len(rows)} ROWS", font=_font("mono", 18), fill="#9CABC0")

    table_left = 42
    table_right = width - 42
    table_top = 468
    header_height = 56
    row_height = 78
    draw.rounded_rectangle(
        (table_left, table_top, table_right, table_top + header_height),
        radius=10,
        fill="#1A2940",
    )
    headers = [
        (table_left + 24, "INDUSTRY"),
        (table_left + 850, "PROFESSIONALS"),
        (table_left + 1190, "AVG GROSS SALARY (EUR)"),
    ]
    for x, label in headers:
        draw.text((x, table_top + 15), label, font=_font("bold", 18), fill="#AEBBD0")

    for index, (industry, count, average) in enumerate(rows):
        y = table_top + header_height + index * row_height
        if index % 2 == 0:
            draw.rectangle((table_left, y, table_right, y + row_height), fill="#0F1929")
        draw.text((table_left + 24, y + 21), industry, font=_font("regular", 23), fill=TEXT)
        draw.text((table_left + 850, y + 21), f"{count:,}", font=_font("mono", 22), fill=TEXT)
        draw.text((table_left + 1190, y + 21), f"EUR {average:,.0f}", font=_font("mono", 22), fill=TEXT)
    draw.text(
        (42, height - 48),
        "Executed on the app's deterministic synthetic sample; not observed German salary data.",
        font=_font("regular", 18),
        fill="#9CABC0",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)


def _read_code_excerpt() -> str:
    source = (ROOT / "career_analytics" / "analytics.py").read_text(encoding="utf-8")
    match = re.search(
        r"(?ms)^def salary_by_experience\(.*?(?=^def |\Z)",
        source,
    )
    if not match:
        raise RuntimeError("Could not locate salary_by_experience in analytics.py.")
    return match.group(0).rstrip()


def _make_images(data, industry_summary) -> dict[str, Path]:
    dashboard = ASSETS / "dashboard.png"
    chart = ASSETS / "salary_experience_chart.png"
    for image_path in (dashboard, chart):
        if not image_path.is_file():
            raise FileNotFoundError(f"Required live-app screenshot is missing: {image_path}")

    with Image.open(dashboard) as source:
        source = source.convert("RGB")
        left, top, right, bottom = 0, 120, source.width, min(560, source.height)
        if bottom <= top:
            raise RuntimeError("Dashboard screenshot is too small to crop.")
        source.crop((left, top, right, bottom)).save(
            ASSETS / "platform_dashboard.png",
            format="PNG",
            optimize=True,
        )

    connection = sqlite3.connect(":memory:")
    try:
        connection.execute(
            "CREATE TABLE professionals (Industry TEXT NOT NULL, Salary INTEGER NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO professionals (Industry, Salary) VALUES (?, ?)",
            ((str(industry), int(salary)) for industry, salary in data[["Industry", "Salary"]].itertuples(index=False, name=None)),
        )
        sql_rows = connection.execute(SQL_QUERY).fetchall()
    finally:
        connection.close()

    expected = [
        (row["Industry"], int(row["Professionals"]), float(row["Average_Salary"]))
        for _, row in industry_summary.head(5).iterrows()
    ]
    if len(sql_rows) != len(expected):
        raise AssertionError("The SQL query returned an unexpected number of industries.")
    for actual, expected_row in zip(sql_rows, expected):
        industry, count, average = actual
        expected_industry, expected_count, expected_average = expected_row
        if industry != expected_industry or count != expected_count or round(average) != round(expected_average):
            raise AssertionError(f"SQLite result does not match app analytics for {industry}.")

    code_path = ASSETS / "analytics_code.png"
    sql_path = ASSETS / "sql_analysis.png"
    _draw_code_image(_read_code_excerpt(), code_path)
    _draw_sql_image(sql_rows, sql_path)
    return {
        "dashboard": ASSETS / "platform_dashboard.png",
        "chart": chart,
        "code": code_path,
        "sql": sql_path,
    }


def _image_data_uri(image_path: Path) -> str:
    with Image.open(image_path) as source:
        buffer = io.BytesIO()
        source.convert("RGB").save(buffer, format="JPEG", quality=91, optimize=True)
    import base64

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _render_html(images: dict[str, Path], metrics: dict[str, float | int]) -> str:
    image = {key: _image_data_uri(value) for key, value in images.items()}
    zero = int(metrics["salary_at_zero_median_eur"])
    fifteen = int(metrics["salary_at_fifteen_median_eur"])
    delta = int(round(float(metrics["experience_median_change_percent"])))
    average = float(metrics["average_salary_eur"])
    median = float(metrics["median_salary_eur"])
    repository = "https://github.com/sina-roemer/germany-career-salary-analysis"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Career Path Analytics | Portfolio</title>
<style>
@page {{ size: A4 portrait; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: #e9edf3; color: #172235; font-family: "Segoe UI", Arial, sans-serif; }}
.page {{ position: relative; width: 210mm; height: 297mm; margin: 0 auto 8mm; padding: 15mm 15mm 17mm; overflow: hidden; background: #fff; page-break-after: always; }}
.page:last-child {{ page-break-after: auto; }}
.eyebrow {{ color: #228f88; font-size: 8pt; font-weight: 700; letter-spacing: 1.8px; text-transform: uppercase; }}
h1 {{ margin: 4mm 0 2mm; font-size: 29pt; letter-spacing: -.8px; line-height: 1.05; color: #0b1220; }}
h2 {{ margin: 2mm 0 3mm; font-size: 20pt; line-height: 1.15; color: #0b1220; }}
.subtitle {{ margin: 0 0 6mm; color: #5e6d82; font-size: 10pt; }}
.hero {{ background: #0b1220; color: #e7edf7; border-radius: 4mm; padding: 8mm 9mm 7mm; margin-bottom: 6mm; }}
.hero .eyebrow {{ color: #53d6c6; }}
.hero h1 {{ color: white; font-size: 28pt; margin-top: 3mm; }}
.hero p {{ margin: 2mm 0 0; color: #b7c3d4; font-size: 10pt; }}
.screen {{ width: 100%; height: auto; max-height: 63mm; object-fit: contain; object-position: center; border-radius: 3mm; border: 1px solid #dfe5ec; }}
.caption {{ color: #64748b; font-size: 8pt; line-height: 1.35; margin: 2mm 0 4mm; }}
.stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 3mm; margin: 4mm 0 4mm; }}
.stat {{ background: #f3f7fa; border: 1px solid #e4e9ef; border-radius: 3mm; padding: 4mm 3mm; min-height: 21mm; }}
.stat strong {{ display: block; color: #0b1220; font-size: 15pt; line-height: 1.1; }}
.stat span {{ display: block; margin-top: 1.5mm; color: #68778b; font-size: 7.5pt; }}
.notice {{ background: #eaf7f5; border-left: 1.2mm solid #2ca79e; border-radius: 1.5mm; color: #2d5860; padding: 3mm 4mm; font-size: 8pt; line-height: 1.35; }}
.visual {{ width: 100%; height: 111mm; object-fit: contain; object-position: center; display: block; border-radius: 3mm; background: #0b1220; }}
.result {{ margin: 3mm 0 2mm; padding: 4mm 5mm; border-radius: 3mm; background: #f1f8f6; color: #183c42; font-size: 9pt; line-height: 1.4; }}
.code {{ width: 100%; height: 49mm; object-fit: contain; object-position: center; display: block; border-radius: 3mm; background: #0b1220; }}
.sql {{ width: 100%; height: 96mm; object-fit: contain; display: block; border-radius: 3mm; background: #0b1220; }}
.method {{ margin-top: 5mm; padding: 4mm 5mm; border-radius: 3mm; background: #f5f7fa; color: #48566b; font-size: 8.5pt; line-height: 1.4; }}
.method strong {{ color: #162237; }}
.footer {{ position: absolute; left: 15mm; right: 15mm; bottom: 7mm; padding-top: 2mm; border-top: 0.3mm solid #e3e8ee; display: flex; justify-content: space-between; color: #748198; font-size: 7pt; }}
a {{ color: #277e79; text-decoration: none; }}
@media print {{
 html, body {{ background: white; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
 .page {{ margin: 0; }}
}}
</style>
</head>
<body>
<section class="page">
  <div class="hero">
    <div class="eyebrow">Portfolio · Germany · Streamlit</div>
    <h1>Career Path Analytics</h1>
    <p>Explore how experience, skills, industry and location relate to career and salary.</p>
  </div>
  <img class="screen" src="{image['dashboard']}" alt="Screenshot of the Career Path Analytics executive dashboard">
  <div class="caption">Executive dashboard · Live application view with filters and salary KPIs.</div>
  <div class="stats">
    <div class="stat"><strong>100,000</strong><span>synthetic profiles</span></div>
    <div class="stat"><strong>20</strong><span>industry categories</span></div>
    <div class="stat"><strong>50</strong><span>German cities</span></div>
    <div class="stat"><strong>16</strong><span>federal states</span></div>
  </div>
  <div class="result"><strong>Seed-42 sample:</strong> average gross salary EUR {average:,.0f} · median EUR {median:,.0f}.</div>
  <div class="notice"><strong>Data transparency:</strong> all profiles and compensation are synthetic, generated in <code>career_analytics/data.py</code>; no observed salary dataset is used.</div>
  <div class="footer"><span>Career Path Analytics · synthetic demonstration</span><span>01 / 03</span></div>
</section>
<section class="page">
  <div class="eyebrow">01 · Visual analysis</div>
  <h2>Salary by experience</h2>
  <div class="subtitle">Interactive mean and median comparison from the platform.</div>
  <img class="visual" src="{image['chart']}" alt="Plotly chart of salary by years of experience from the platform">
  <div class="caption">Platform visualization · Annual modeled gross salary in EUR, by integer years of experience.</div>
  <div class="result"><strong>Median in the generated sample:</strong> EUR {zero:,.0f} at 0 years and EUR {fifteen:,.0f} at 15 years (+{delta}%). The pattern is encoded in the synthetic generator.</div>
  <div class="eyebrow" style="margin-top:5mm;">02 · Code excerpt</div>
  <div class="caption" style="margin:1mm 0 2mm;">The app's Pandas aggregation for the experience chart.</div>
  <img class="code" src="{image['code']}" alt="Screenshot of the salary_by_experience Python implementation">
  <div class="footer"><span>Method source · career_analytics/analytics.py</span><span>02 / 03</span></div>
</section>
<section class="page">
  <div class="eyebrow">03 · SQL cross-check</div>
  <h2>Top-paying industry groups</h2>
  <div class="subtitle">A reproducible SQL aggregation against the same seed-42 sample.</div>
  <img class="sql" src="{image['sql']}" alt="Screenshot of SQL query and its actual SQLite result">
  <div class="caption">SQLite result · The query runs on an in-memory copy of the generated Industry and Salary columns; its top-five results are checked against the app's Pandas aggregation.</div>
  <div class="method"><strong>Scope and limitation.</strong> The generator creates 100,000 fictional snapshots across 20 industry labels, 50 German cities and 16 states. Salary, experience and their relationships are modeled assumptions, not observed German market data or causal effects.</div>
  <div class="method"><strong>Source code and reproducibility.</strong> Fixed seed 42 · <a href="{repository}">github.com/sina-roemer/germany-career-salary-analysis</a>.</div>
  <div class="footer"><span>Career Path Analytics · synthetic data only</span><span>03 / 03</span></div>
</section>
</body>
</html>"""


def _edge_executable() -> Path:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    found = shutil.which("msedge.exe")
    if found:
        return Path(found)
    raise FileNotFoundError("Microsoft Edge is required to render the portfolio PDF.")


def build() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    import sys

    sys.path.insert(0, str(ROOT))
    from career_analytics.analytics import dashboard_kpis, industry_metrics, salary_by_experience
    from career_analytics.data import generate_professionals

    data = generate_professionals(size=100_000, seed=42)
    experience = salary_by_experience(data)
    industries = industry_metrics(data)
    kpis = dashboard_kpis(data)
    first = float(experience.loc[experience["Years_Experience"] == 0, "Median"].iloc[0])
    last = float(experience.loc[experience["Years_Experience"] == 15, "Median"].iloc[0])
    metrics: dict[str, float | int] = {
        "salary_at_zero_median_eur": int(first),
        "salary_at_fifteen_median_eur": int(last),
        "experience_median_change_percent": (last / first - 1) * 100,
        "average_salary_eur": float(kpis["average_salary"]),
        "median_salary_eur": float(kpis["median_salary"]),
    }
    images = _make_images(data, industries)
    html = _render_html(images, metrics)

    with tempfile.TemporaryDirectory(prefix="career-portfolio-") as directory:
        html_path = Path(directory) / "portfolio.html"
        profile_path = Path(directory) / "edge-profile"
        html_path.write_text(html, encoding="utf-8")
        pdf_path = OUTPUTS / "work_sample.pdf"
        command = [
            str(_edge_executable()),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--no-first-run",
            "--no-default-browser-check",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile_path}",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=90)
        if result.returncode != 0 or not pdf_path.is_file():
            raise RuntimeError(f"Edge PDF rendering failed: {result.stderr or result.stdout}")

    pdf = (OUTPUTS / "work_sample.pdf").read_bytes()
    page_count = len(re.findall(rb"/Type\s*/Page\b", pdf))
    if page_count != 3:
        raise RuntimeError(f"Expected a three-page PDF; found {page_count} pages.")
    print(f"Built {OUTPUTS / 'work_sample.pdf'} ({page_count} pages, {len(pdf):,} bytes).")
    print("Validated SQLite industry results against the app's Pandas aggregation.")
    print(f"Seed-42 median: EUR {first:,.0f} at 0 years; EUR {last:,.0f} at 15 years.")


if __name__ == "__main__":
    build()
