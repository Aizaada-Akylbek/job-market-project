"""Build the weekly job-market report from data/jobs.db.

Usage:  python src/weekly_report.py                        # Data Scientist (default)
        python src/weekly_report.py --role "Data Analyst"

One role per report, so week-over-week changes compare like with like.

Writes
  reports/report_<role>.html   self-contained report (charts embedded), open in a browser
  reports/charts/<role>/*.png  the individual charts

All numbers are computed here from the database; nothing is typed in by hand.
"""
import argparse
import base64
import html
import sqlite3
from datetime import date, datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "jobs.db"
OUT = ROOT / "reports"
CHARTS = OUT / "charts"

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
PALETTE = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#06b6d4"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 130,
})


def week_range(label):
    y, w = label.split("-W")
    start = date.fromisocalendar(int(y), int(w), 1)
    end = date.fromisocalendar(int(y), int(w), 7)
    return f"{start:%b %d} – {end:%b %d}"


def save(fig, name):
    CHARTS.mkdir(parents=True, exist_ok=True)
    path = CHARTS / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def img_tag(path):
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{path.stem}">'


def pct(n, d):
    return 0 if d == 0 else round(100 * n / d)


def main():
    global CHARTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", default="Data Scientist", help='search term, e.g. "Data Analyst"')
    role = parser.parse_args().role
    slug = role.lower().replace(" ", "-")
    CHARTS = OUT / "charts" / slug

    con = sqlite3.connect(DB)
    jobs = pd.read_sql("SELECT * FROM jobs WHERE search_term = ?", con, params=(role,))
    skills = pd.read_sql("SELECT js.job_id, js.skill, j.week_label FROM job_skills js JOIN jobs j USING(job_id) "
                         "WHERE j.search_term = ?", con, params=(role,))
    runs = pd.read_sql("SELECT * FROM runs WHERE search_term = ?", con, params=(role,))
    con.close()
    if jobs.empty:
        print(f"No jobs for role {role!r}")
        return

    weeks = sorted(jobs["week_label"].unique())
    n_total = len(jobs)

    # ---------- weekly summary table ----------
    rows = []
    for w in weeks:
        g = jobs[jobs.week_label == w]
        n = len(g)
        rows.append({
            "week": w,
            "dates": week_range(w),
            "days_collected": runs[runs.date_collected.isin(g.first_seen)].date_collected.nunique(),
            "new_jobs": n,
            "median_salary": g.salary_mid_year.median(),
            "pct_with_salary": pct(g.salary_mid_year.notna().sum(), n),
            "pct_remote": pct((g.work_type == "remote").sum(), n),
            "pct_hybrid": pct((g.work_type == "hybrid").sum(), n),
            "pct_onsite": pct((g.work_type == "onsite").sum(), n),
            "pct_sponsor_yes": pct((g.h1b_sponsorship == "yes").sum(), n),
            "pct_sponsor_no": pct((g.h1b_sponsorship == "no").sum(), n),
            "pct_clearance_or_citizen": pct((g.citizenship_or_clearance_required == "yes").sum(), n),
            "pct_llm_genai": pct(skills[(skills.week_label == w) & (skills.skill == "LLM / GenAI")].job_id.nunique(), n),
            "median_years_exp": g.min_years_experience.median(),
        })
    summary = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)

    charts = {}

    # ---------- 1. top skills, by week ----------
    top = skills.skill.value_counts().head(15).index.tolist()[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    h = 0.8 / len(weeks)
    for i, w in enumerate(weeks):
        n_w = (jobs.week_label == w).sum()
        share = [pct(skills[(skills.week_label == w) & (skills.skill == s)].job_id.nunique(), n_w) for s in top]
        ax.barh([k + i * h for k in range(len(top))], share, height=h,
                color=PALETTE[i % len(PALETTE)], label=f"{w} ({week_range(w)}, n={n_w})")
    ax.set_yticks([k + h * (len(weeks) - 1) / 2 for k in range(len(top))], top)
    ax.set_xlabel("% of new postings mentioning the skill")
    ax.set_title("Top 15 skills, week over week", loc="left", color=INK, fontweight="bold")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    charts["skills"] = save(fig, "skills_by_week")

    # ---------- 2. work type by week ----------
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    types = ["onsite", "hybrid", "remote"]
    left = [0] * len(weeks)
    for i, t in enumerate(types):
        vals = [summary.loc[summary.week == w, f"pct_{t}"].item() for w in weeks]
        ax.barh(weeks, vals, left=left, color=PALETTE[i], label=t)
        for y, (l, v) in enumerate(zip(left, vals)):
            if v >= 8:
                ax.text(l + v / 2, y, f"{v}%", va="center", ha="center", color="white", fontsize=9)
        left = [l + v for l, v in zip(left, vals)]
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of new postings")
    ax.set_title("Onsite vs hybrid vs remote", loc="left", color=INK, fontweight="bold")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    charts["work_type"] = save(fig, "work_type_by_week")

    # ---------- 3. salary by seniority ----------
    sal = jobs.dropna(subset=["salary_mid_year"])
    order = [s for s in ["junior", "mid / not stated", "senior", "lead/principal"] if s in set(sal.seniority)]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    data = [sal[sal.seniority == s].salary_mid_year / 1000 for s in order]
    box_kw = dict(patch_artist=True, widths=0.55, showfliers=False, medianprops={"color": INK, "linewidth": 2})
    try:
        bp = ax.boxplot(data, orientation="horizontal", **box_kw)   # matplotlib >= 3.10
    except TypeError:
        bp = ax.boxplot(data, vert=False, **box_kw)                 # older matplotlib
    for patch in bp["boxes"]:
        patch.set(facecolor="#dbeafe", edgecolor=PALETTE[0])
    for i, d in enumerate(data, start=1):
        ax.scatter(d, [i] * len(d), color=PALETTE[0], s=14, zorder=3, alpha=0.7)
    ax.set_yticks(range(1, len(order) + 1), [f"{s} (n={len(d)})" for s, d in zip(order, data)])
    ax.set_xlabel("Salary midpoint, $ thousands per year")
    ax.set_title("Salary by seniority (midpoint of posted range)", loc="left", color=INK, fontweight="bold")
    ax.grid(axis="y", visible=False)
    charts["salary"] = save(fig, "salary_by_seniority")

    # ---------- 4. visa & clearance ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
    for ax, col, title in [(axes[0], "h1b_sponsorship", "H-1B sponsorship"),
                           (axes[1], "citizenship_or_clearance_required", "Citizenship / clearance required")]:
        counts = jobs[col].value_counts().reindex(["yes", "no", "not mentioned"]).fillna(0).astype(int)
        ax.bar(counts.index, counts.values, color=[PALETTE[2], PALETTE[3], "#9ca3af"])
        for x, v in enumerate(counts.values):
            ax.text(x, v + 0.3, f"{v} ({pct(v, n_total)}%)", ha="center", fontsize=9, color=INK)
        ax.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=10)
        ax.set_ylim(0, max(counts.values) * 1.25 + 1)
        ax.grid(axis="x", visible=False)
    charts["visa"] = save(fig, "visa_and_clearance")

    # ---------- 5. degree & experience ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
    deg = jobs.min_degree.value_counts().reindex(["Bachelor's", "Master's", "PhD", "not stated"]).fillna(0).astype(int)
    axes[0].bar(deg.index, deg.values, color=PALETTE[4])
    axes[0].set_title("Lowest degree mentioned", loc="left", color=INK, fontweight="bold", fontsize=10)
    axes[0].grid(axis="x", visible=False)
    yrs = jobs.min_years_experience.dropna()
    axes[1].hist(yrs, bins=range(0, 22, 2), color=PALETTE[5], edgecolor="white")
    axes[1].set_title(f"Years of experience asked (n={len(yrs)})", loc="left", color=INK, fontweight="bold", fontsize=10)
    axes[1].set_xlabel("years")
    axes[1].grid(axis="x", visible=False)
    charts["edu"] = save(fig, "degree_and_experience")

    # ---------- 6. states ----------
    st = jobs.state.value_counts().head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.barh(st.index, st.values, color=PALETTE[0])
    ax.set_xlabel("new postings")
    ax.set_title("Where the jobs are (top 10)", loc="left", color=INK, fontweight="bold")
    ax.grid(axis="y", visible=False)
    charts["states"] = save(fig, "top_states")

    # ---------- HTML ----------
    first, last = weeks[0], weeks[-1]
    a, b = summary.iloc[0], summary.iloc[-1]

    def delta(col, unit="pp"):
        if len(weeks) < 2 or pd.isna(a[col]) or pd.isna(b[col]):
            return ""
        d = b[col] - a[col]
        sign = "+" if d > 0 else ""
        if unit == "$":
            return f"{sign}${d/1000:,.0f}k"
        return f"{sign}{d:.0f} {unit}"

    def money(v):
        return "—" if pd.isna(v) else f"${v/1000:,.0f}k"

    kpis = [
        ("New postings", f"{int(b.new_jobs)}", f"week {last}", ""),
        ("Median salary", money(b.median_salary), f"vs {money(a.median_salary)} in {first}", delta("median_salary", "$")),
        ("Remote", f"{b.pct_remote}%", f"vs {a.pct_remote}% in {first}", delta("pct_remote")),
        ("Mention LLMs / GenAI", f"{b.pct_llm_genai}%", f"vs {a.pct_llm_genai}% in {first}", delta("pct_llm_genai")),
        ("Clearance / citizenship", f"{b.pct_clearance_or_citizen}%", f"vs {a.pct_clearance_or_citizen}% in {first}", delta("pct_clearance_or_citizen")),
        ("Offer H-1B sponsorship", f"{b.pct_sponsor_yes}%", f"vs {a.pct_sponsor_yes}% in {first}", delta("pct_sponsor_yes")),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="k">{html.escape(k)}</div><div class="v">{v}</div>'
        f'<div class="s">{html.escape(s)} <b>{html.escape(d)}</b></div></div>' for k, v, s, d in kpis)

    table_cols = [("week", "Week"), ("dates", "Dates"), ("days_collected", "Days"), ("new_jobs", "New jobs"),
                  ("median_salary", "Median salary"), ("pct_remote", "Remote %"), ("pct_hybrid", "Hybrid %"),
                  ("pct_onsite", "Onsite %"), ("pct_sponsor_yes", "Sponsor yes %"), ("pct_sponsor_no", "Sponsor no %"),
                  ("pct_clearance_or_citizen", "Clearance %"), ("pct_llm_genai", "LLM/GenAI %"),
                  ("median_years_exp", "Median yrs exp")]
    thead = "".join(f"<th>{t}</th>" for _, t in table_cols)
    tbody = ""
    for _, r in summary.iterrows():
        cells = []
        for c, _ in table_cols:
            v = r[c]
            if c == "median_salary":
                v = money(v)
            elif isinstance(v, float):
                v = "—" if pd.isna(v) else f"{v:g}"
            cells.append(f"<td>{html.escape(str(v))}</td>")
        tbody += "<tr>" + "".join(cells) + "</tr>"

    total_days = runs.date_collected.nunique()
    caveat = (f"Small sample: {n_total} unique postings over {total_days} collection days. "
              "Week-to-week differences of a few points are within normal noise at this size; "
              "treat this as a working draft of the method, not final findings.")

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(role)} Market Report</title>
<style>
 body{{margin:0;background:#f8fafc;color:{INK};font:15px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}}
 main{{max-width:880px;margin:0 auto;padding:32px 16px 64px}}
 h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:18px;margin:36px 0 10px}}
 .sub{{color:{MUTED};margin:0 0 20px}}
 .kpis{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px}}
 .kpi{{background:#fff;border:1px solid {GRID};border-radius:10px;padding:14px}}
 .k{{color:{MUTED};font-size:13px}} .v{{font-size:26px;font-weight:700}} .s{{color:{MUTED};font-size:12px}}
 .card{{background:#fff;border:1px solid {GRID};border-radius:10px;padding:14px;margin-top:12px}}
 img{{width:100%;height:auto;display:block}}
 .scroll{{overflow-x:auto}} table{{border-collapse:collapse;font-size:13px;width:100%}}
 th,td{{border-bottom:1px solid {GRID};padding:6px 8px;text-align:left;white-space:nowrap}} th{{color:{MUTED};font-weight:600}}
 .note{{background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:12px;font-size:14px}}
 ul{{padding-left:20px}}
</style></head><body><main>
<h1>{html.escape(role)} Job Market — Weekly Report</h1>
<p class="sub">Source: Indeed, collected daily by an AI browser agent (Claude). Search: “{html.escape(role)}” — United States, posted in last 24 h.
Generated {datetime.now():%Y-%m-%d %H:%M} from {total_days} daily files, {n_total} unique postings, weeks {first} to {last}.</p>
<div class="note">{html.escape(caveat)}</div>

<h2>Headline numbers — {last} vs {first}</h2>
<div class="kpis">{kpi_html}</div>

<h2>Week-by-week summary</h2>
<div class="card scroll"><table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table></div>

<h2>Skills in demand</h2>
<div class="card">{img_tag(charts["skills"])}</div>
<h2>Work arrangement</h2>
<div class="card">{img_tag(charts["work_type"])}</div>
<h2>Salary</h2>
<div class="card">{img_tag(charts["salary"])}</div>
<h2>Visa sponsorship and clearance</h2>
<div class="card">{img_tag(charts["visa"])}</div>
<h2>Education and experience</h2>
<div class="card">{img_tag(charts["edu"])}</div>
<h2>Location</h2>
<div class="card">{img_tag(charts["states"])}</div>

<h2>Method</h2>
<div class="card"><ul>
<li><b>Collection:</b> a scheduled Claude agent opens Indeed in a browser each day, reads each posting and saves structured JSON (prompt versions in <code>prompts/</code>).</li>
<li><b>Validation:</b> <code>src/validate.py</code> checks fields, values, salaries, description length and duplicates.</li>
<li><b>Storage:</b> <code>src/load_db.py</code> builds SQLite; a job counts once, in the week it was first seen (ISO weeks, Mon–Sun).</li>
<li><b>Enrichment:</b> skills, seniority, degree and years of experience are rule-based (<code>src/enrich.py</code>); an LLM extractor and a hand-labeled accuracy check are next.</li>
<li><b>Salary:</b> midpoint of the posted range, converted to yearly (hourly × 2,080; monthly × 12).</li>
</ul></div>
</main></body></html>"""
    out_file = OUT / f"report_{slug}.html"
    out_file.write_text(page, encoding="utf-8")
    print(f"Wrote {out_file}, {len(charts)} charts ({len(weeks)} weeks)")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
