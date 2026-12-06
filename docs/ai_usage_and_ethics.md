# AI usage, quality control, and ethics

Fill in the numbers as the project progresses. Keep this honest: it is one of the strongest parts of the project.

## Where AI is used

| Step | AI role | How it is checked |
|---|---|---|
| Data collection | Claude browser agent searches Indeed, reads each posting, fills structured fields | `src/validate.py` runs on every file; manual spot checks |
| Field extraction (salary, work type, visa) | Done by the agent while reading the page | Accuracy vs. 50 hand-labeled jobs (planned) |
| Skill / seniority extraction | LLM vs. keyword list, compared | Precision / recall / F1 vs. hand labels (planned) |
| Weekly summary text | AI writes the narrative | All numbers come from code; reviewed by me before use |
| Code | AI-assisted (Claude) | I read, run, and test every script |

## Quality-control log

Problems found and how they were fixed (see also `prompts/CHANGELOG.md`):

- 2026-10-22: descriptions cut off (482, 775 chars) → added "load full description, re-check under 1,000 chars" rule.
- 2026-10-22: visa_quote captured E-Verify text → rule restricted to sponsorship/authorization/citizenship/clearance.
- 2026-10-22: no stable ID → added job_id from the URL for de-duplication.
- 2026-10-26: one job had salary numbers but salary_period = null → flagged by validator.
- 2026-10-26: "$12,220 a month" salary had no period → loader infers period from salary_text; prompt v3 to allow "month".
- 2026-10-27: rule-based seniority labeled "Sr. Data Scientist I" as junior; years-of-experience picked up "Python: 1 year". Both rules fixed; this is why the hand-labeled evaluation is needed.
- Missed runs: 2026-10-24, 2026-10-25 (laptop off). Not back-filled; treated as missing days.

## Evaluation results (to fill in)

| Field | Method | Accuracy / F1 | n |
|---|---|---|---|
| work_type | agent | | 50 |
| salary_min / max | agent | | 50 |
| h1b_sponsorship | agent | | 50 |
| skills | keywords | | 50 |
| skills | LLM | | 50 |

## Limitations

- Sample: first 15 results per search per day, as ranked by Indeed — not a random sample of all postings.
- One source (Indeed) and two job titles.
- Missed days when the laptop was off.
- AI extraction errors are possible; measured above.

## Ethics and data use

- Only publicly visible job postings are read; no personal data about applicants or recruiters is collected.
- The agent never applies to jobs or changes the account.
- CAPTCHAs and blocks are not bypassed.
- Raw postings are kept locally and not redistributed; only aggregated results are published.
