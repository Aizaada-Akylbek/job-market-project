"""Write one plain-language summary per ISO week from data/jobs.db.

Usage:  python src/weekly_summary.py

Writes
  reports/weekly/<YYYY-Www>.md     one summary per week (Data Scientist and Data Analyst separately)
  reports/weekly_summary.csv       one row per (week, role) with the headline metrics

Week-over-week changes are only reported role-to-role (Data Scientist vs Data Scientist),
because the Data Analyst search started on 2026-10-28.
All numbers are computed here; nothing is typed in by hand.
"""
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "jobs.db"
OUT = ROOT / "reports"
WEEKLY = OUT / "weekly"

ROLES = ["Data Scientist", "Data Analyst"]
SENIORITY_ORDER = ["intern", "junior", "mid / not stated", "senior", "lead/principal"]
MIN_N = 20   # below this, a week/role is flagged as too small to compare


def week_dates(label):
    y, w = label.split("-W")
    return date.fromisocalendar(int(y), int(w), 1), date.fromisocalendar(int(y), int(w), 7)


def pct(n, d):
    return None if d == 0 else round(100 * n / d)


def load():
    con = sqlite3.connect(DB)
    jobs = pd.read_sql("SELECT * FROM jobs", con)
    skills = pd.read_sql("SELECT * FROM job_skills", con)
    runs = pd.read_sql("SELECT * FROM runs", con)
    con.close()
    return jobs, skills, runs


def metrics(g, skills):
    """Headline metrics for one group of jobs (one week, one role)."""
    n = len(g)
    sal = g.salary_mid_year.dropna()
    sk = skills[skills.job_id.isin(g.job_id)].skill.value_counts()
    return {
        "new_jobs": n,
        "with_salary_pct": pct(len(sal), n),
        "median_salary": None if sal.empty else round(sal.median()),
        "salary_p25": None if sal.empty else round(sal.quantile(0.25)),
        "salary_p75": None if sal.empty else round(sal.quantile(0.75)),
        "remote_pct": pct((g.work_type == "remote").sum(), n),
        "hybrid_pct": pct((g.work_type == "hybrid").sum(), n),
        "onsite_pct": pct((g.work_type == "onsite").sum(), n),
        "sponsor_yes": int((g.h1b_sponsorship == "yes").sum()),
        "sponsor_no": int((g.h1b_sponsorship == "no").sum()),
        "opt_yes": int((g.opt_cpt_accepted == "yes").sum()),
        "clearance_or_citizen_pct": pct((g.citizenship_or_clearance_required == "yes").sum(), n),
        "median_years_exp": None if g.min_years_experience.dropna().empty else g.min_years_experience.median(),
        "llm_genai_pct": pct(sk.get("LLM / GenAI", 0), n),
        "top_skills": [(s, pct(c, n)) for s, c in sk.head(10).items()],
        "seniority": {s: pct((g.seniority == s).sum(), n) for s in SENIORITY_ORDER if (g.seniority == s).any()},
        "degree": {d: pct((g.min_degree == d).sum(), n) for d in ["Bachelor's", "Master's", "PhD", "not stated"]},
        "top_states": g[~g.state.isin(["Unknown"])].state.value_counts().head(5).to_dict(),
        "top_companies": g.company.value_counts().head(5).to_dict(),
        "visa_quotes": g[g.h1b_sponsorship.isin(["yes", "no"]) | (g.opt_cpt_accepted == "yes")][
            ["job_title", "company", "h1b_sponsorship", "visa_quote"]].to_dict("records"),
    }


def money(v):
    return "n/a" if v is None else f"${v/1000:,.0f}k"


def fmt_pct(v):
    return "n/a" if v is None else f"{v}%"


def change(cur, prev, kind="pp"):
    if cur is None or prev is None:
        return ""
    d = cur - prev
    if kind == "$":
        return f" ({'+' if d >= 0 else '−'}${abs(d)/1000:,.0f}k vs last week)"
    return f" ({'+' if d >= 0 else '−'}{abs(d):g} pts vs last week)"


def role_section(role, m, prev, small):
    lines = [f"### {role} — {m['new_jobs']} new postings"]
    if small:
        lines.append(f"_Small sample (under {MIN_N} postings): read percentages as rough indications only._")
    lines += [
        "",
        f"- **Salary:** median {money(m['median_salary'])}"
        f"{change(m['median_salary'], prev and prev['median_salary'], '$')}; "
        f"middle half {money(m['salary_p25'])}–{money(m['salary_p75'])}; "
        f"{fmt_pct(m['with_salary_pct'])} of postings show pay.",
        f"- **Work arrangement:** onsite {fmt_pct(m['onsite_pct'])}, hybrid {fmt_pct(m['hybrid_pct'])}, "
        f"remote {fmt_pct(m['remote_pct'])}{change(m['remote_pct'], prev and prev['remote_pct'])}.",
        f"- **Visa:** {m['sponsor_yes']} posting(s) offer H-1B sponsorship, {m['sponsor_no']} say no sponsorship, "
        f"{m['opt_yes']} mention OPT/CPT; the rest say nothing. "
        f"Citizenship or clearance required: {fmt_pct(m['clearance_or_citizen_pct'])}"
        f"{change(m['clearance_or_citizen_pct'], prev and prev['clearance_or_citizen_pct'])}.",
        f"- **GenAI / LLM skills mentioned:** {fmt_pct(m['llm_genai_pct'])}"
        f"{change(m['llm_genai_pct'], prev and prev['llm_genai_pct'])}.",
        f"- **Experience:** median {('n/a' if m['median_years_exp'] is None else f'{m['median_years_exp']:g} years')} asked. "
        "Seniority: " + ", ".join(f"{k} {v}%" for k, v in m["seniority"].items()) + ".",
        "- **Lowest degree mentioned:** " + ", ".join(f"{k} {v}%" for k, v in m["degree"].items()) + ".",
        "- **Top skills:** " + ", ".join(f"{s} {p}%" for s, p in m["top_skills"]) + ".",
        "- **Top states:** " + ", ".join(f"{s} ({c})" for s, c in m["top_states"].items()) + ".",
    ]
    if m["visa_quotes"]:
        lines.append("- **Visa wording found:**")
        for q in m["visa_quotes"]:
            lines.append(f"  - {q['job_title']} — {q['company']} (sponsorship: {q['h1b_sponsorship']}): "
                         f"“{q['visa_quote']}”")
    return lines


def main():
    jobs, skills, runs = load()
    weeks = sorted(jobs.week_label.unique())
    WEEKLY.mkdir(parents=True, exist_ok=True)

    rows, prev_by_role = [], {}
    for w in weeks:
        start, end = week_dates(w)
        wk = jobs[jobs.week_label == w]
        days = sorted(d for d in runs.date_collected.unique() if start.isoformat() <= d <= end.isoformat())
        today = date.today()
        partial = end > today

        out = [f"# Weekly job-market summary — {w} ({start:%b %d} – {end:%b %d, %Y})", ""]
        out.append(f"**Collection:** {len(days)} day(s) — {', '.join(days)}. "
                   f"{len(wk)} new unique postings (a job counts once, in the week it was first seen)."
                   + (" **Week still in progress.**" if partial else ""))
        missing = [d for d in pd.date_range(start, min(end, today)).strftime('%Y-%m-%d') if d not in days]
        if missing:
            out.append(f"**Days with no usable data:** {', '.join(missing)} "
                       "(no daily file saved — the laptop or the Claude app was likely off).")
        out.append("")

        for role in ROLES:
            g = wk[wk.search_term == role]
            if g.empty:
                out += [f"### {role}", "", "_No postings collected for this role this week._", ""]
                continue
            m = metrics(g, skills)
            prev = prev_by_role.get(role)
            out += role_section(role, m, prev, len(g) < MIN_N) + [""]
            rows.append({"week": w, "role": role, "days_collected": len(days),
                         **{k: v for k, v in m.items() if not isinstance(v, (list, dict))}})
            prev_by_role[role] = m

        # role comparison when both exist this week
        both = [r for r in ROLES if (wk.search_term == r).any()]
        if len(both) == 2:
            a = metrics(wk[wk.search_term == ROLES[0]], skills)
            b = metrics(wk[wk.search_term == ROLES[1]], skills)
            out += ["### Data Scientist vs Data Analyst (same week)", "",
                    f"- Median salary: {money(a['median_salary'])} vs {money(b['median_salary'])}.",
                    f"- Remote: {fmt_pct(a['remote_pct'])} vs {fmt_pct(b['remote_pct'])}.",
                    f"- GenAI/LLM mentioned: {fmt_pct(a['llm_genai_pct'])} vs {fmt_pct(b['llm_genai_pct'])}.",
                    f"- Median years of experience: {a['median_years_exp']} vs {b['median_years_exp']}.",
                    "- Skills more common for analysts: " + ", ".join(
                        s for s, p in b["top_skills"] if p - dict(a["top_skills"]).get(s, 0) >= 15) + ".",
                    ""]

        out += ["---", "_Method: Indeed searches (US, posted in last 24 h), collected daily by an AI browser "
                "agent; skills/seniority/degree/experience from keyword rules in `src/enrich.py`; salary = "
                "midpoint of posted range, converted to yearly (hourly × 2,080, monthly × 12)._"]
        (WEEKLY / f"{w}.md").write_text("\n".join(out), encoding="utf-8")
        print(f"Wrote {WEEKLY / (w + '.md')}")

    pd.DataFrame(rows).to_csv(OUT / "weekly_summary.csv", index=False)
    print(f"Wrote {OUT / 'weekly_summary.csv'}")


if __name__ == "__main__":
    main()
