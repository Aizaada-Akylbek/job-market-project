"""Create the hand-labeling spreadsheet for the accuracy evaluation.

Usage:  python src/make_label_sheet.py [--n 50] [--seed 42]

Picks N jobs at random from data/jobs.db (fixed seed, so the sample can be reproduced),
split evenly between Data Scientist and Data Analyst where possible, and writes
evaluation/labeling_sheet.xlsx.

The sheet deliberately does NOT show the AI's answers, so the human labels are
not influenced by them ("blind" labeling).
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from enrich import SKILLS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "jobs.db"
OUT = ROOT / "evaluation"

LABEL_COLS = [
    ("work_type", "remote / hybrid / onsite"),
    ("salary_min", "number, yearly or as posted; blank if none"),
    ("salary_max", "number; blank if none"),
    ("salary_period", "year / month / hour / none"),
    ("h1b_sponsorship", "yes / no / not mentioned"),
    ("opt_cpt_accepted", "yes / no / not mentioned"),
    ("citizenship_or_clearance_required", "yes / no / not mentioned"),
    ("skills_required", "comma-separated, use names from the Skill list tab"),
    ("skills_preferred", "comma-separated ('nice to have', 'a plus', 'preferred')"),
    ("seniority", "intern / junior / mid / senior / lead"),
    ("notes", "anything unclear; 'expired' if the link no longer works"),
]
CHOICES = {
    "work_type": ["remote", "hybrid", "onsite"],
    "salary_period": ["year", "month", "hour", "none"],
    "h1b_sponsorship": ["yes", "no", "not mentioned"],
    "opt_cpt_accepted": ["yes", "no", "not mentioned"],
    "citizenship_or_clearance_required": ["yes", "no", "not mentioned"],
    "seniority": ["intern", "junior", "mid", "senior", "lead"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    con = sqlite3.connect(DB)
    jobs = pd.read_sql("SELECT job_id, search_term, job_title, company, location, url, description FROM jobs", con)
    con.close()

    # even split by role where possible
    roles = sorted(jobs.search_term.unique())
    per_role = args.n // len(roles)
    parts = []
    for r in roles:
        g = jobs[jobs.search_term == r]
        parts.append(g.sample(n=min(per_role, len(g)), random_state=args.seed))
    sample = pd.concat(parts)
    if len(sample) < args.n:  # top up from the rest
        rest = jobs[~jobs.job_id.isin(sample.job_id)]
        sample = pd.concat([sample, rest.sample(n=min(args.n - len(sample), len(rest)), random_state=args.seed)])
    sample = sample.sample(frac=1, random_state=args.seed).reset_index(drop=True)  # shuffle order

    OUT.mkdir(exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "Labels"
    info = ["#", "job_id", "role", "job_title", "company", "location", "url"]
    header = info + [c for c, _ in LABEL_COLS] + ["saved_description (backup if link expired)"]
    ws.append(header)
    ws.append([""] * len(info) + [hint for _, hint in LABEL_COLS] + ["text the agent saved on the collection day"])

    blue = PatternFill("solid", fgColor="DBEAFE")
    yellow = PatternFill("solid", fgColor="FEF9C3")
    for i, cell in enumerate(ws[1]):
        cell.font = Font(bold=True)
        cell.fill = blue if (i < len(info) or i == len(header) - 1) else yellow
    for cell in ws[2]:
        cell.font = Font(italic=True, color="6B7280", size=9)
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    for k, r in sample.iterrows():
        ws.append([k + 1, r.job_id, r.search_term, r.job_title, r.company, r.location, r.url] + [""] * len(LABEL_COLS) + [r.description])
        ws.cell(row=ws.max_row, column=7).hyperlink = r.url
        ws.cell(row=ws.max_row, column=7).style = "Hyperlink"

    last = ws.max_row
    for col_name, opts in CHOICES.items():
        col = header.index(col_name) + 1
        letter = ws.cell(row=1, column=col).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{letter}3:{letter}{last}")

    widths = {"#": 4, "job_id": 18, "role": 14, "job_title": 40, "company": 24, "location": 22, "url": 20,
              "skills_required": 40, "skills_preferred": 30, "notes": 30,
              "saved_description (backup if link expired)": 60}
    for i, name in enumerate(header, start=1):
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = widths.get(name, 16)
    ws.freeze_panes = "E3"

    sk = wb.create_sheet("Skill list")
    sk.append(["Skill name (use exactly this spelling)"])
    sk["A1"].font = Font(bold=True)
    for s in SKILLS:
        sk.append([s])
    sk.append(["(other skills: write them too, they show what the keyword list misses)"])
    sk.column_dimensions["A"].width = 60

    how = wb.create_sheet("How to label")
    for line in [
        "How to label (about 3 minutes per job):",
        "1. Click the url, read the FULL posting on Indeed.",
        "2. Fill the yellow columns with what the posting really says. Use the dropdowns.",
        "3. Salary: copy the numbers as posted (e.g. 40 and 55 with period 'hour'). Blank + 'none' if no pay shown.",
        "4. Visa fields: 'yes'/'no' only if the posting says it explicitly; otherwise 'not mentioned'.",
        "5. Skills: technical skills/tools only. Required = must have. Preferred = nice to have / a plus / preferred.",
        "6. If the link no longer works, read the 'saved_description' column instead and write 'expired' in notes.",
        "Do NOT look at the AI's JSON while labeling — the test only works if your labels are independent.",
    ]:
        how.append([line])
    how["A1"].font = Font(bold=True)
    how.column_dimensions["A"].width = 110

    path = OUT / "labeling_sheet.xlsx"
    wb.save(path)
    sample[["job_id", "search_term"]].to_csv(OUT / "sample_ids.csv", index=False)
    print(f"Wrote {path} ({len(sample)} jobs: " +
          ", ".join(f"{r} {int((sample.search_term == r).sum())}" for r in roles) + ")")


if __name__ == "__main__":
    main()
