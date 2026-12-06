# Data quality report

Computed 2026-12-04 10:43 by `src/clean.py` from `raw/` and `data/jobs.db`.

**952 raw records -> 806 unique, clean jobs.** Every raw record is accounted for below.

| Stage | Check | Count | % | Note |
|---|---|---:|---:|---|
| Raw | Daily files collected | 71 |  | one file per search per day |
| Raw | Job records in raw files | 952 |  | everything the AI agent saved |
| Removed | Old-format test records (no job_id) | 10 | 1.1% | first manual test run, 2026-10-22 |
| Removed | Duplicate job_id inside one file | 0 | 0.0% |  |
| Removed | Same job collected again on the same day | 66 | 6.9% | agent was re-run that day |
| Removed | Same job collected again on a later day | 65 | 6.8% | posting still open; kept as a sighting |
| Removed | Reposted job (same title, company, location; new job_id) | 5 | 0.5% | kept the first one |
| Clean | Unique jobs after cleaning | 806 | 84.7% | table jobs_clean |
| Missing | No salary posted | 154 | 19.1% | left empty, not guessed |
| Fixed | Salary period missing, inferred from salary text | 11 | 1.4% | e.g. '$45 an hour' -> hour |
| Flagged | Salary outliers (IQR rule, per role) | 12 | 1.5% | kept in table, excluded from salary charts |
| Missing | H-1B sponsorship not mentioned | 662 | 82.1% |  |
| Value | H-1B sponsorship: yes | 23 | 2.9% |  |
| Value | H-1B sponsorship: no | 121 | 15.0% |  |
| Missing | OPT/CPT not mentioned | 769 | 95.4% |  |
| Value | Citizenship or clearance required: yes | 175 | 21.7% |  |
| Missing | State could not be read from location | 9 | 1.1% |  |
| Missing | Degree requirement not stated | 306 | 38.0% |  |
| Missing | Years of experience not stated | 336 | 41.7% |  |
| Warning | Short description (< 1000 chars) | 3 | 0.4% | may be cut off |

% for *Removed* rows is of all raw records; for the other rows it is of the clean jobs.
