"""Validate the daily job files collected by the AI browser agent.

Usage (from the project folder):
    python src/validate.py            # checks every file in raw/
    python src/validate.py --csv      # also writes reports/validation_report.csv

Checks each file for: valid JSON, required fields, allowed values,
salary sanity, short descriptions, and duplicate job IDs (within a file
and across days). Nothing is changed; problems are only reported.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
REPORTS = ROOT / "reports"

REQUIRED = [
    "job_id", "job_title", "company", "location", "work_type",
    "salary_text", "salary_min", "salary_max", "salary_period", "url",
    "h1b_sponsorship", "opt_cpt_accepted",
    "citizenship_or_clearance_required", "visa_quote", "description",
]
ALLOWED = {
    "work_type": {"remote", "hybrid", "onsite"},
    "h1b_sponsorship": {"yes", "no", "not mentioned"},
    "opt_cpt_accepted": {"yes", "no", "not mentioned"},
    "citizenship_or_clearance_required": {"yes", "no", "not mentioned"},
    "salary_period": {"year", "month", "week", "hour", None},
}
SALARY_RANGE = {"year": (15_000, 1_500_000), "month": (1_000, 125_000), "week": (250, 30_000), "hour": (7, 500)}
MIN_DESC_CHARS = 1000


def check_job(job):
    """Return a list of problem strings for one job record."""
    issues = []
    missing = [f for f in REQUIRED if f not in job]
    if missing:
        issues.append("missing fields: " + ", ".join(missing))
    for field, allowed in ALLOWED.items():
        if field in job and job[field] not in allowed:
            issues.append(f"{field}={job[field]!r} not allowed")

    smin, smax, period = job.get("salary_min"), job.get("salary_max"), job.get("salary_period")
    for name, val in (("salary_min", smin), ("salary_max", smax)):
        if val is not None and not isinstance(val, (int, float)):
            issues.append(f"{name} is not a number: {val!r}")
    if isinstance(smin, (int, float)) and isinstance(smax, (int, float)):
        if smin > smax:
            issues.append("salary_min > salary_max")
        if period in SALARY_RANGE:
            lo, hi = SALARY_RANGE[period]
            if not (lo <= smin <= hi and lo <= smax <= hi):
                issues.append(f"salary looks wrong for period '{period}': {smin}-{smax}")
    if (smin is not None or smax is not None) and period is None:
        issues.append("salary given but salary_period is null")

    jid, url = job.get("job_id", ""), job.get("url", "")
    if jid and jid not in url:
        issues.append("job_id not found in url")
    desc = job.get("description") or ""
    if len(desc) < MIN_DESC_CHARS:
        issues.append(f"short description ({len(desc)} chars)")
    if job.get("visa_quote") not in (None, "none") and "e-verify" in str(job["visa_quote"]).lower():
        issues.append("visa_quote is E-Verify text, not visa info")
    return issues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", action="store_true", help="write reports/validation_report.csv")
    args = parser.parse_args()

    files = sorted(RAW.glob("*.json"))
    if not files:
        print(f"No JSON files found in {RAW}")
        return 1

    seen = {}          # job_id -> first file it appeared in
    rows = []          # for the CSV report
    totals = {"files": 0, "bad_files": 0, "jobs": 0, "jobs_with_issues": 0, "repeats": 0}

    for path in files:
        totals["files"] += 1
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            jobs = data["jobs"]
        except Exception as exc:  # invalid JSON or wrong shape
            totals["bad_files"] += 1
            print(f"[FAIL] {path.name}: cannot read ({exc})")
            rows.append({"file": path.name, "job_id": "", "issue": f"unreadable: {exc}"})
            continue

        file_issues, ids_in_file = 0, set()
        for job in jobs:
            totals["jobs"] += 1
            issues = check_job(job)
            jid = job.get("job_id")
            if jid:
                if jid in ids_in_file:
                    issues.append("duplicate job_id inside this file")
                ids_in_file.add(jid)
                if jid in seen and seen[jid] != path.name:
                    totals["repeats"] += 1   # normal: same job seen on another day
                seen.setdefault(jid, path.name)
            else:
                jid = f"(no id) {job.get('job_title', '?')}"
            if issues:
                file_issues += 1
                totals["jobs_with_issues"] += 1
                for issue in issues:
                    rows.append({"file": path.name, "job_id": jid, "issue": issue})

        status = "OK  " if file_issues == 0 else "WARN"
        term = data.get("search_term", "?")
        print(f"[{status}] {path.name}: {len(jobs)} jobs ({term}), {file_issues} with issues")

    print()
    print(f"Files: {totals['files']} ({totals['bad_files']} unreadable)")
    print(f"Jobs: {totals['jobs']} total, {len(seen)} unique, "
          f"{totals['repeats']} repeats across days")
    print(f"Jobs with issues: {totals['jobs_with_issues']}")

    if rows:
        print("\nIssues:")
        for r in rows:
            print(f"  {r['file']} | {r['job_id']} | {r['issue']}")
    if args.csv:
        REPORTS.mkdir(exist_ok=True)
        out = REPORTS / "validation_report.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "job_id", "issue"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {out}")
    return 0 if totals["bad_files"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
