"""Clean the loaded data and record data-quality numbers.

Usage:  python src/clean.py        (run after src/load_db.py; run_pipeline.py does both)

What it does
  1. Counts every data-quality problem from raw file to database (duplicates, missing values,
     inferred values, outliers) so the numbers can be reported in Chapters 2 and 4.
  2. Builds the table jobs_clean that the dashboard and the forecast use:
       - one row per unique job (duplicates by job_id were already dropped by load_db.py)
       - reposts removed: same title + company + location under a new job_id -> keep the first
       - salary outliers flagged (salary_outlier = 1) with the IQR rule, per role
       - salary_mid_year set to NULL for outliers in the column salary_clean
  3. Saves the numbers to:
       data/jobs.db  table data_quality (metric, value, pct, note)
       reports/data_quality.csv
       reports/data_quality.md

Nothing in raw/ is changed.
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
DB = ROOT / "data" / "jobs.db"
REPORTS = ROOT / "reports"
MIN_DESC_CHARS = 1000


def pct(n, d):
    return None if not d else round(100 * n / d, 1)


def raw_counts():
    """Count records straight from the raw files (before the database)."""
    files = sorted(RAW.glob("*.json"))
    total = old_format = within_file_dups = 0
    for path in files:
        try:
            jobs = json.loads(path.read_text(encoding="utf-8"))["jobs"]
        except Exception:
            continue
        total += len(jobs)
        if jobs and "job_id" not in jobs[0]:
            old_format += len(jobs)
            continue
        ids = [j.get("job_id") for j in jobs if j.get("job_id")]
        within_file_dups += len(ids) - len(set(ids))
    return len(files), total, old_format, within_file_dups


def iqr_bounds(s):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def main():
    con = sqlite3.connect(DB)
    jobs = pd.read_sql("SELECT * FROM jobs ORDER BY first_seen, job_id", con)
    sightings = pd.read_sql("SELECT * FROM sightings", con)
    runs = pd.read_sql("SELECT * FROM runs", con)

    n_files, n_raw, n_old, n_dup_file = raw_counts()
    n_sightings = len(sightings)
    n_unique = len(jobs)

    # same job seen again: on the same day (re-run of the agent) vs. a later day (still open)
    first_day = jobs.set_index("job_id")["first_seen"]
    s = sightings.copy()
    s["first_seen"] = s["job_id"].map(first_day)
    s = s.sort_values(["job_id", "date_collected", "file"])
    s["is_first"] = ~s.duplicated("job_id")
    repeats = s[~s["is_first"]]
    n_rep_same_day = int((repeats["date_collected"] == repeats["first_seen"]).sum())
    n_rep_later = int((repeats["date_collected"] != repeats["first_seen"]).sum())

    # reposts: same title + company + location under a different job_id
    key = (jobs["job_title"].str.lower().str.strip() + "|" + jobs["company"].str.lower().str.strip()
           + "|" + jobs["location"].str.lower().str.strip())
    jobs["is_repost"] = key.duplicated(keep="first").astype(int)
    n_repost = int(jobs["is_repost"].sum())

    clean = jobs[jobs["is_repost"] == 0].drop(columns="is_repost").copy()
    n_clean = len(clean)

    # salary outliers (IQR rule, per role, on the yearly midpoint)
    clean["salary_outlier"] = 0
    for role, grp in clean.groupby("search_term"):
        vals = grp["salary_mid_year"].dropna()
        if len(vals) < 8:
            continue
        lo, hi = iqr_bounds(vals)
        mask = (clean["search_term"] == role) & clean["salary_mid_year"].notna() & \
               ((clean["salary_mid_year"] < lo) | (clean["salary_mid_year"] > hi))
        clean.loc[mask, "salary_outlier"] = 1
    clean["salary_clean"] = clean["salary_mid_year"].where(clean["salary_outlier"] == 0)

    # missing / not stated values (on the clean table)
    n_no_salary = int(clean["salary_mid_year"].isna().sum())
    n_period_inferred = int(((clean["salary_period"].notna()) &
                             clean["job_id"].isin(_ids_with_null_period())).sum())
    n_outlier = int(clean["salary_outlier"].sum())
    h1b = clean["h1b_sponsorship"].value_counts()
    opt = clean["opt_cpt_accepted"].value_counts()
    clr = clean["citizenship_or_clearance_required"].value_counts()
    n_short = int((clean["description"].fillna("").str.len() < MIN_DESC_CHARS).sum())
    n_no_state = int((clean["state"] == "Unknown").sum())
    n_no_degree = int((clean["min_degree"] == "not stated").sum())
    n_no_years = int(clean["min_years_experience"].isna().sum())

    rows = [
        # stage, metric, value, base for %, note
        ("Raw", "Daily files collected", n_files, None, "one file per search per day"),
        ("Raw", "Job records in raw files", n_raw, None, "everything the AI agent saved"),
        ("Removed", "Old-format test records (no job_id)", n_old, n_raw, "first manual test run, 2026-10-22"),
        ("Removed", "Duplicate job_id inside one file", n_dup_file, n_raw, ""),
        ("Removed", "Same job collected again on the same day", n_rep_same_day, n_raw, "agent was re-run that day"),
        ("Removed", "Same job collected again on a later day", n_rep_later, n_raw, "posting still open; kept as a sighting"),
        ("Removed", "Reposted job (same title, company, location; new job_id)", n_repost, n_raw, "kept the first one"),
        ("Clean", "Unique jobs after cleaning", n_clean, n_raw, "table jobs_clean"),
        ("Missing", "No salary posted", n_no_salary, n_clean, "left empty, not guessed"),
        ("Fixed", "Salary period missing, inferred from salary text", n_period_inferred, n_clean,
         "e.g. '$45 an hour' -> hour"),
        ("Flagged", "Salary outliers (IQR rule, per role)", n_outlier, n_clean,
         "kept in table, excluded from salary charts"),
        ("Missing", "H-1B sponsorship not mentioned", int(h1b.get("not mentioned", 0)), n_clean, ""),
        ("Value", "H-1B sponsorship: yes", int(h1b.get("yes", 0)), n_clean, ""),
        ("Value", "H-1B sponsorship: no", int(h1b.get("no", 0)), n_clean, ""),
        ("Missing", "OPT/CPT not mentioned", int(opt.get("not mentioned", 0)), n_clean, ""),
        ("Value", "Citizenship or clearance required: yes", int(clr.get("yes", 0)), n_clean, ""),
        ("Missing", "State could not be read from location", n_no_state, n_clean, ""),
        ("Missing", "Degree requirement not stated", n_no_degree, n_clean, ""),
        ("Missing", "Years of experience not stated", n_no_years, n_clean, ""),
        ("Warning", f"Short description (< {MIN_DESC_CHARS} chars)", n_short, n_clean, "may be cut off"),
    ]
    dq = pd.DataFrame(rows, columns=["stage", "metric", "value", "base", "note"])
    dq["pct"] = [pct(v, b) if b else None for v, b in zip(dq["value"], dq["base"])]
    dq = dq.drop(columns="base")
    dq["computed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")

    # sanity check: raw = removed + clean
    accounted = n_old + n_dup_file + n_rep_same_day + n_rep_later + n_repost + n_clean
    if accounted != n_raw:
        print(f"WARNING: counts do not add up ({accounted} accounted vs {n_raw} raw records)")

    clean.to_sql("jobs_clean", con, if_exists="replace", index=False)
    dq.to_sql("data_quality", con, if_exists="replace", index=False)
    con.commit()
    con.close()

    REPORTS.mkdir(exist_ok=True)
    dq.to_csv(REPORTS / "data_quality.csv", index=False)
    write_markdown(dq, n_raw, n_clean, accounted == n_raw)

    print(f"Cleaned: {n_raw} raw records -> {n_clean} unique jobs (jobs_clean)")
    for _, r in dq.iterrows():
        p = f" ({r['pct']}%)" if pd.notna(r["pct"]) else ""
        print(f"  [{r['stage']:<7}] {r['metric']}: {r['value']}{p}")


def _ids_with_null_period():
    """job_ids whose raw record had a salary but salary_period = null."""
    ids = set()
    for path in RAW.glob("*.json"):
        try:
            for j in json.loads(path.read_text(encoding="utf-8"))["jobs"]:
                if j.get("job_id") and j.get("salary_period") is None and \
                        (j.get("salary_min") is not None or j.get("salary_max") is not None):
                    ids.add(j["job_id"])
        except Exception:
            continue
    return ids


def write_markdown(dq, n_raw, n_clean, balanced):
    lines = ["# Data quality report", "",
             f"Computed {dq['computed_at'].iloc[0]} by `src/clean.py` from `raw/` and `data/jobs.db`.", "",
             f"**{n_raw} raw records -> {n_clean} unique, clean jobs.** "
             + ("Every raw record is accounted for below." if balanced else "WARNING: counts do not add up."),
             "", "| Stage | Check | Count | % | Note |", "|---|---|---:|---:|---|"]
    for _, r in dq.iterrows():
        p = "" if pd.isna(r["pct"]) else f"{r['pct']}%"
        lines.append(f"| {r['stage']} | {r['metric']} | {r['value']} | {p} | {r['note']} |")
    lines += ["", "% for *Removed* rows is of all raw records; for the other rows it is of the clean jobs."]
    (REPORTS / "data_quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
