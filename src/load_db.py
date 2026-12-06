"""Load all valid daily files from raw/ into data/jobs.db (SQLite).

Usage:  python src/load_db.py

Tables
  sightings  one row per job per file it appeared in (keeps daily history)
  jobs       one row per unique job_id (first time seen) + enriched fields
  job_skills one row per (job_id, skill)
  runs       one row per daily file (counts, for checking missed days)

The database is rebuilt from scratch every run, so it always matches raw/.
"""
import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from enrich import extract_skills, min_degree, min_years, seniority  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
DB = ROOT / "data" / "jobs.db"

SCHEMA = """
CREATE TABLE runs (
  file TEXT PRIMARY KEY, date_collected TEXT, search_term TEXT,
  prompt_version TEXT, n_jobs INTEGER);
CREATE TABLE sightings (
  job_id TEXT, file TEXT, date_collected TEXT, search_term TEXT,
  PRIMARY KEY (job_id, file));
CREATE TABLE jobs (
  job_id TEXT PRIMARY KEY, first_seen TEXT, iso_year INTEGER, iso_week INTEGER, week_label TEXT,
  search_term TEXT, job_title TEXT, company TEXT, location TEXT, state TEXT, work_type TEXT,
  salary_text TEXT, salary_min REAL, salary_max REAL, salary_period TEXT, salary_mid_year REAL,
  h1b_sponsorship TEXT, opt_cpt_accepted TEXT, citizenship_or_clearance_required TEXT, visa_quote TEXT,
  seniority TEXT, min_degree TEXT, min_years_experience INTEGER, n_skills INTEGER,
  url TEXT, description TEXT);
CREATE TABLE job_skills (job_id TEXT, skill TEXT, PRIMARY KEY (job_id, skill));
"""

STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ "
          "NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC").split()
STATE_NAMES = {"Rhode Island": "RI", "Washington, DC": "DC", "California": "CA", "New York": "NY",
               "Texas": "TX", "Massachusetts": "MA", "Pennsylvania": "PA", "Virginia": "VA"}


def state_of(location):
    loc = location or ""
    for name, code in STATE_NAMES.items():
        if name in loc:
            return code
    for part in loc.replace("(", ",").replace(")", ",").split(","):
        tok = part.strip().split(" ")[0]
        if tok in STATES:
            return tok
    return "Remote/Unknown" if "remote" in loc.lower() or "united states" in loc.lower() else "Unknown"


def infer_period(j):
    """Use salary_period if given, otherwise read it from salary_text ('a year', 'an hour', 'a month')."""
    per = j.get("salary_period")
    if per:
        return per
    txt = (j.get("salary_text") or "").lower()
    for word, value in (("hour", "hour"), ("month", "month"), ("week", "week"), ("year", "year"), ("annual", "year")):
        if word in txt:
            return value
    return None


def salary_mid_year(j):
    lo, hi, per = j.get("salary_min"), j.get("salary_max"), infer_period(j)
    if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
        return None
    mid = (lo + hi) / 2
    if per == "hour":
        return mid * 2080          # 40 h x 52 weeks
    if per == "week":
        return mid * 52
    if per == "month":
        return mid * 12
    if per == "year":
        return mid
    return mid if mid > 1000 else None  # period missing: treat large numbers as yearly


def main():
    files = sorted(RAW.glob("*.json"))
    DB.parent.mkdir(exist_ok=True)
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.executescript(SCHEMA)

    skipped = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            jobs = data["jobs"]
        except Exception as exc:
            skipped.append(f"{path.name} (unreadable: {exc})")
            continue
        if jobs and "job_id" not in jobs[0]:
            skipped.append(f"{path.name} (old format, no job_id)")
            continue
        day = data["date_collected"]
        term = data.get("search_term", "Data Scientist")
        con.execute("INSERT INTO runs VALUES (?,?,?,?,?)",
                    (path.name, day, term, data.get("prompt_version", "v1"), len(jobs)))
        y, w, _ = date.fromisoformat(day).isocalendar()
        for j in jobs:
            jid = j.get("job_id")
            if not jid:
                continue
            con.execute("INSERT OR IGNORE INTO sightings VALUES (?,?,?,?)", (jid, path.name, day, term))
            if con.execute("SELECT 1 FROM jobs WHERE job_id=?", (jid,)).fetchone():
                continue  # already loaded from an earlier day
            desc = j.get("description", "")
            skills = extract_skills(desc)
            con.execute(
                "INSERT INTO jobs VALUES (" + ",".join("?" * 26) + ")",
                (jid, day, y, w, f"{y}-W{w:02d}", term, j.get("job_title"), j.get("company"),
                 j.get("location"), state_of(j.get("location")), j.get("work_type"),
                 j.get("salary_text"), j.get("salary_min"), j.get("salary_max"), infer_period(j),
                 salary_mid_year(j), j.get("h1b_sponsorship"), j.get("opt_cpt_accepted"),
                 j.get("citizenship_or_clearance_required"), j.get("visa_quote"),
                 seniority(j.get("job_title")), min_degree(desc), min_years(desc), len(skills),
                 j.get("url"), desc))
            con.executemany("INSERT INTO job_skills VALUES (?,?)", [(jid, s) for s in skills])
    con.commit()

    n_files = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    n_sight = con.execute("SELECT COUNT(*) FROM sightings").fetchone()[0]
    n_jobs = con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    print(f"Loaded {n_files} files, {n_sight} sightings, {n_jobs} unique jobs -> {DB}")
    for s in skipped:
        print("  skipped:", s)
    con.close()


if __name__ == "__main__":
    main()
