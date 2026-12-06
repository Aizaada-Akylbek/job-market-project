# Forecasting the February Job Market for Data Roles

**An AI-Agent Pipeline for Skill, Salary, Location and Seasonal Demand Analysis**
Aizaada Akylbekova · DS 698 Final Project · M.S. Computer and Information Science (Data Science), Gannon University · December 2026

This is the final, frozen version of the project. Every number, table and figure in the
paper (`docs/Data_Science_698_Final_Project_Akylbekova.docx`) and the presentation
("Forecasting the February Job Market for Data Roles", 12 slides) is reproduced from the files in this folder.

## Problem statement

If I am job hunting in February, which signals from today's (December) job market can I trust,
and how should I adjust the ones I cannot?

1. **When to apply:** how much does the holiday slowdown change posting volume?
2. **What to prepare:** are skill, salary and work-type signals stable enough to carry into February?
3. **Where to look:** where are the jobs, and where is the flexibility?
4. **Can we trust the forecast:** which model predicts unseen days best, which fails, and why?

## Data

One source only: the project's own daily collection. No outside job-postings data is used.

| Item | Value |
|---|---|
| Source | Indeed, "Data Scientist" and "Data Analyst", posted in the last 24 hours, United States |
| Collector | Claude browser agent (prompts in `prompts/`) |
| Period | October 23 - December 2, 2026 (32 collection days, 71 daily files) |
| Records | 952 raw -> 806 unique jobs (396 Data Scientist, 410 Data Analyst) |
| Hold-out | Train Oct 23 - Nov 19, test Nov 20 - Dec 2 (12 collection days), fixed on Nov 20 |

`external/us-states.json` contains state boundary shapes, used only to draw the maps.

## Key results

- **Most accurate model:** historical mean and simple exponential smoothing (12-day hold-out, 7 models, 15 series).
- **Most error:** linear trend, Holt damped trend and naive. Daily samples (~28 postings) are dominated by sampling noise.
- **Seasonality:** new Data Scientist postings fell from 13.7 to 7.4 per day in Thanksgiving week (Nov 26-30); the best model's error rose from 11.0 to 13.9 points.
- **Skills:** no significant six-week trend after Benjamini-Hochberg correction; LLM / GenAI in 25.5% of postings.
- **Location:** CA and VA 87 postings each, NY 59, TX 53, WA 46; 66% of DC/VA/MD postings require citizenship or clearance vs. 12% elsewhere.
- **Scaling:** about 1,250 postings per period (about 4x current volume) to detect a 5-point change in a skill's share.

## How to reproduce

```bash
pip install -r requirements.txt

python src/run_pipeline.py        # 1. raw/ -> data/jobs.db, cleaning, validation, weekly summaries
python src/analysis_charts.py     # 2. time series, heat maps, maps, EDA statistics, skill trend tests
python src/holdout_final.py       # 3. fixed 12-day hold-out, noise floor, holiday tests
python src/flowchart.py           # 4. pipeline flow chart (Figure 12)

streamlit run src/dashboard.py    # optional: interactive dashboard at http://localhost:8501
```

Outputs: `reports/final/*.csv` (every number in the paper) and `reports/final/charts/*.png` (Figures 1-13).
Dashboard screenshots (Figures 14-15) are in `docs/screenshots/`.

**Important:** `raw/` must contain only the files from October 22 to December 2, 2026. The dashboard and
`run_pipeline.py` rebuild the database whenever `raw/` has a newer file, so adding later files
would change the results.

## Folder structure (Appendix F of the paper)

```
raw/                  Daily JSON files from the AI agent, Oct 22 - Dec 2 (private)
data/jobs.db          SQLite database rebuilt from raw/ (private)
external/             US state boundaries (GeoJSON), used only to draw the maps
prompts/              Versioned collector prompts and CHANGELOG.md
schema/               JSON schema of a daily file
src/                  All Python code (Table 7 of the paper)
reports/final/        Result tables (CSV) for the paper
reports/final/charts/ All figures in the paper
reports/weekly/, reports/*.html   Weekly summaries and HTML reports
evaluation/           Hand-labeling sheet and sample IDs for extraction accuracy
docs/                 Final paper, AI usage and ethics statement, dashboard screenshots
test/                 Early test files in older formats
```

## Code (Table 7 of the paper)

| File | Role |
|---|---|
| `src/validate.py` | Schema, value and duplicate checks for each daily file |
| `src/load_db.py` | Rebuilds `data/jobs.db` from `raw/` |
| `src/enrich.py` | Rule-based extraction: 37 skills, seniority, degree, years of experience |
| `src/clean.py` | Reposts, salary outliers (IQR), data-quality counts |
| `src/analysis_charts.py` | Time series, heat maps, maps, EDA statistics, skill trend tests |
| `src/holdout_final.py` | Fixed 12-day hold-out, noise floor, holiday tests |
| `src/forecast.py`, `src/forecast_holdout.py` | Earlier rolling back-test and first hold-out (kept for history) |
| `src/dashboard.py` | Streamlit dashboard |
| `src/run_pipeline.py` | Runs the pipeline steps in order |
| `src/weekly_summary.py`, `src/weekly_report.py` | Weekly summaries and HTML reports |
| `src/make_label_sheet.py` | Builds the hand-labeling sheet in `evaluation/` |
| `src/flowchart.py`, `src/style.py` | Pipeline figure and shared chart style |

Note: the dashboard's "Model comparison" table is a quick 4-day rolling back-test from `src/forecast.py`.
The model results reported in the paper come from the fixed 12-day hold-out in `src/holdout_final.py`.

## Use of AI and data ethics

See `docs/ai_usage_and_ethics.md`. The AI agent collects and extracts; code computes every number;
prompts are version-controlled. Raw postings and the database are private and are not published;
only code, aggregated statistics and charts are shared.
