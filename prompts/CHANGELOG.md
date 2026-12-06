# Collector prompt changelog

Each version of the AI agent's instructions is kept as its own file so results can be traced to the prompt that produced them.

## v0 — 2026-10-22 (test only, file moved to test/)
- First manual run. 10 jobs, Markdown-style fields converted to JSON.
- Problems found on review: no job_id, salary stored only as text, two descriptions cut off (482 and 775 chars),
  visa_quote captured E-Verify text, "posted" field useless ("within last 24 hours").

## v1 — 2026-10-23 (collector_v1.txt)
- Added job_id (from URL) for de-duplication across days.
- Split salary into salary_text / salary_min / salary_max / salary_period.
- Added rules: load the full description, re-check if under 1,000 characters; visa_quote must be about
  sponsorship, authorization, citizenship or clearance only (not E-Verify/EEO).
- Removed "posted" field. Scheduled daily on the laptop.
- Result: 2026-10-23, 10-26, 10-27 runs all valid; one salary_period left null (2026-10-26, f0a6228c44cf897b).

## v2 — 2026-10-27 (collector_v2.txt)
- Two searches: "Data Scientist" and "Data Analyst", 15 jobs each (30/day, up from 10).
- One file per search per day: YYYY-MM-DD_data-scientist.json, YYYY-MM-DD_data-analyst.json.
- Added prompt_version field, hourly-vs-yearly salary rule, cross-search duplicate check.

## Findings to address in v3
- Monthly salaries exist ("$12,220 a month", 2026-10-26). v1/v2 only allow year/hour, so the agent left
  salary_period null. The loader now infers the period from salary_text; v3 should allow "month".
