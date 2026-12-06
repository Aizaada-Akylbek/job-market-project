"""Exploration and analysis charts for the final report (time series, heat maps, maps).

Usage:  python src/analysis_charts.py      (after load_db.py and clean.py)

  skills_timeseries.png     weekly share of key skills with 95% Wilson intervals + trend test
  salary_timeseries.png     weekly median salary per role with 95% bootstrap intervals
  worktype_timeseries.png   weekly remote / hybrid / onsite share
  heatmap_skill_week.png    skill x week share heat map (top 20 skills)
  heatmap_cooccurrence.png  skill co-occurrence (lift) heat map
  map_states.png            US choropleth: postings per state
  map_cities.png            US city bubble map
  worktype_by_state.png     onsite / hybrid / remote by state (top 12)
  map_remote_share.png      share of non-onsite (remote + hybrid) postings by state
  eda_*.png                 distributions for the Data Exploration chapter
Tables: reports/final/skill_trends.csv, state_summary.csv, eda_summary.csv
"""
import re
import sqlite3
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap

import style
from style import SERIES, SEQ, TEXT2, HOLIDAY, plt, subtitle

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "jobs.db"
OUT = ROOT / "reports" / "final"
CH = OUT / "charts"
CH.mkdir(parents=True, exist_ok=True)
SEQ_CMAP = LinearSegmentedColormap.from_list("seq", ["#f4f8fd"] + SEQ)
START = "2026-10-26"   # first full ISO week (W44); Oct 23 test week dropped from weekly charts
STATE_NAME_TO_CODE = {}


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (c - h) * 100, (c + h) * 100


def load():
    con = sqlite3.connect(DB)
    j = pd.read_sql("SELECT * FROM jobs_clean", con, parse_dates=["first_seen"])
    sk = pd.read_sql("SELECT job_id, skill FROM job_skills", con)
    sk = sk[sk["job_id"].isin(j["job_id"])]
    j["week_start"] = j["first_seen"] - pd.to_timedelta(j["first_seen"].dt.weekday, unit="D")
    return j, sk


def week_label(ws):
    return ws.strftime("%b %d")


def skills_timeseries(j, sk):
    jw = j[j["first_seen"] >= START]
    weeks = sorted(jw["week_start"].unique())
    focus = ["Python", "SQL", "Machine Learning", "LLM / GenAI", "Excel", "Power BI"]
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    jw = jw.copy()
    jw["t"] = (jw["first_seen"] - jw["first_seen"].min()).dt.days
    jw["ds"] = (jw["search_term"] == "Data Scientist").astype(int)
    for ax, s in zip(axes.flat, focus):
        has = jw["job_id"].isin(sk.loc[sk["skill"] == s, "job_id"])
        pts = []
        for w in weeks:
            m = jw["week_start"] == w
            k, n = int(has[m].sum()), int(m.sum())
            lo, hi = wilson(k, n)
            pts.append((w, 100 * k / n, lo, hi, n))
        p = pd.DataFrame(pts, columns=["week", "share", "lo", "hi", "n"])
        ax.fill_between(p["week"], p["lo"], p["hi"], color=SERIES[0], alpha=0.15, lw=0)
        ax.plot(p["week"], p["share"], "o-", color=SERIES[0], ms=5)
        jw["y"] = has.astype(int)
        m = smf.logit("y ~ t + ds", jw).fit(disp=0)
        orr, pv = np.exp(m.params["t"] * 30), m.pvalues["t"]
        verdict = "flat (no significant trend)" if pv >= 0.05 else ("rising" if orr > 1 else "falling")
        ax.set_title(s, fontsize=10)
        ax.text(0.02, 0.04, f"{verdict}\nodds ×{orr:.2f}/30 days, p={pv:.2f}", transform=ax.transAxes,
                fontsize=7.5, color=TEXT2)
        ax.set_ylim(0, 90)
        rows.append({"skill": s, "overall_share_%": round(100 * has.mean(), 1), "odds_ratio_per_30d": round(orr, 2),
                     "p_value": round(pv, 3), "verdict": verdict})
    for ax in axes[:, 0]:
        ax.set_ylabel("% of new postings")
    for ax in axes[1]:
        ax.set_xticks(weeks, [week_label(pd.Timestamp(w)) for w in weeks], rotation=45, fontsize=8)
    fig.suptitle("Skill demand by week: stable over six weeks, no short-term trend", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.text(0.01, 0.935, "Share of new postings mentioning each skill, both roles; band = 95% Wilson interval; "
             "trend = logistic regression on day, controlling for role", fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(CH / "skills_timeseries.png")
    plt.close(fig)

    # full trend table for all skills with >= 5% share
    allrows = []
    for s, g in sk.groupby("skill"):
        has = jw["job_id"].isin(g["job_id"])
        if has.mean() < 0.05:
            continue
        jw["y"] = has.astype(int)
        m = smf.logit("y ~ t + ds", jw).fit(disp=0)
        allrows.append({"skill": s, "share_%": round(100 * has.mean(), 1),
                        "share_DS_%": round(100 * has[jw.ds == 1].mean(), 1),
                        "share_DA_%": round(100 * has[jw.ds == 0].mean(), 1),
                        "odds_ratio_per_30d": round(np.exp(m.params["t"] * 30), 2), "p_value": round(m.pvalues["t"], 3)})
    t = pd.DataFrame(allrows).sort_values("share_%", ascending=False)
    # Benjamini-Hochberg correction across skills
    from statsmodels.stats.multitest import multipletests
    t["p_adj_BH"] = multipletests(t["p_value"], method="fdr_bh")[1].round(3)
    t.to_csv(OUT / "skill_trends.csv", index=False)
    return t


def salary_timeseries(j):
    jw = j[(j["first_seen"] >= START) & j["salary_clean"].notna()]
    weeks = sorted(jw["week_start"].unique())
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    out = []
    for i, role in enumerate(["Data Scientist", "Data Analyst"]):
        pts = []
        for w in weeks:
            v = jw.loc[(jw["week_start"] == w) & (jw["search_term"] == role), "salary_clean"].values
            if len(v) < 5:
                continue
            boots = np.median(rng.choice(v, (3000, len(v))), axis=1)
            pts.append((w, np.median(v), *np.percentile(boots, [2.5, 97.5]), len(v)))
        p = pd.DataFrame(pts, columns=["week", "median", "lo", "hi", "n"])
        p["role"] = role
        out.append(p)
        x = p["week"] + pd.Timedelta(days=0.4 * (i - 0.5))
        ax.fill_between(x, p["lo"] / 1000, p["hi"] / 1000, color=SERIES[i], alpha=0.13, lw=0)
        ax.plot(x, p["median"] / 1000, "o-", color=SERIES[i], ms=5, label=role)
    ax.set_xticks(weeks, [week_label(pd.Timestamp(w)) for w in weeks])
    ax.set_ylabel("Median salary ($ thousand / yr)")
    ax.set_title("Salary by week: the gap between roles is stable, weekly medians are noisy")
    subtitle(ax, "Median yearly salary midpoint of new postings with pay listed (outliers removed); band = 95% bootstrap interval")
    ax.legend(loc="upper right")
    fig.savefig(CH / "salary_timeseries.png")
    plt.close(fig)
    pd.concat(out).to_csv(OUT / "salary_weekly.csv", index=False)


def worktype_timeseries(j):
    jw = j[j["first_seen"] >= START]
    t = pd.crosstab(jw["week_start"], jw["work_type"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    for i, c in enumerate(["onsite", "hybrid", "remote"]):
        ax.plot(t.index, t[c], "o-", color=SERIES[i], ms=5, label=c.capitalize())
        ax.text(t.index[-1] + pd.Timedelta(days=0.6), t[c].iloc[-1], c.capitalize(), fontsize=8, va="center")
    ax.set_xticks(t.index, [week_label(w) for w in t.index])
    ax.set_ylabel("% of new postings")
    ax.set_ylim(0, 85)
    ax.set_title("Work arrangement by week: about 2 in 3 postings are fully onsite")
    subtitle(ax, "Share of new postings by work type, both roles")
    ax.legend(loc="center left", ncol=3)
    fig.savefig(CH / "worktype_timeseries.png")
    plt.close(fig)


def heatmaps(j, sk):
    jw = j[j["first_seen"] >= START]
    top = sk[sk["job_id"].isin(jw["job_id"])]["skill"].value_counts().head(20).index
    weeks = sorted(jw["week_start"].unique())
    mat = pd.DataFrame(index=top, columns=[week_label(pd.Timestamp(w)) for w in weeks], dtype=float)
    for w in weeks:
        ids = jw.loc[jw["week_start"] == w, "job_id"]
        sub = sk[sk["job_id"].isin(ids)]["skill"].value_counts()
        mat[week_label(pd.Timestamp(w))] = (sub.reindex(top).fillna(0) / len(ids) * 100).values
    fig, ax = plt.subplots(figsize=(6.4, 7))
    im = ax.imshow(mat.values, aspect="auto", cmap=SEQ_CMAP, vmin=0, vmax=70)
    ax.set_yticks(range(len(top)), top)
    ax.set_xticks(range(len(mat.columns)), [f"wk of\n{c}" for c in mat.columns], fontsize=8)
    for (r, c), v in np.ndenumerate(mat.values):
        ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 40 else "#191919")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("% of new postings")
    ax.set_title("Heat map: top-20 skills by week")
    subtitle(ax, "Rows keep their rank every week = a stable skill mix")
    fig.savefig(CH / "heatmap_skill_week.png")
    plt.close(fig)
    mat.round(1).to_csv(OUT / "heatmap_skill_week.csv")

    # co-occurrence lift
    top15 = list(top[:15])
    X = pd.crosstab(sk["job_id"], sk["skill"]).reindex(jw["job_id"]).fillna(0)[top15].astype(int)
    n = len(X)
    co = X.T @ X
    p = X.mean()
    lift = pd.DataFrame((co.values / n) / np.outer(p, p), index=top15, columns=top15)
    arr = lift.values.copy()
    np.fill_diagonal(arr, np.nan)
    lift = pd.DataFrame(arr, index=top15, columns=top15)
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    cm = plt.get_cmap("RdBu_r")
    im = ax.imshow(np.log2(lift.values.astype(float)), cmap=cm, vmin=-2, vmax=2)
    ax.set_xticks(range(15), top15, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(15), top15, fontsize=8)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[-2, -1, 0, 1, 2])
    cb.ax.set_yticklabels(["¼×", "½×", "1× (random)", "2×", "4×"])
    cb.set_label("How often two skills appear together vs. chance (lift)")
    ax.set_title("Heat map: which skills are asked for together")
    subtitle(ax, "Red = appear together more than by chance (a 'skill bundle'); blue = rarely together")
    fig.savefig(CH / "heatmap_cooccurrence.png")
    plt.close(fig)
    lift.round(2).to_csv(OUT / "cooccurrence_lift.csv")


def load_states():
    s = gpd.read_file(ROOT / "external" / "us-states.json")
    import geonamescache
    gc = geonamescache.GeonamesCache()
    name2code = {v["name"]: k for k, v in gc.get_us_states().items()}
    name2code["District of Columbia"] = "DC"
    s["code"] = s["name"].map(name2code)
    return s[s["code"].notna()].to_crs("EPSG:5070")


def draw_states(ax, s, values, cmap, vmin, vmax, missing="#f2f2f2"):
    lower = s[~s["code"].isin(["AK", "HI", "PR"])].copy()
    lower["v"] = lower["code"].map(values)
    lower.plot(ax=ax, color=missing, edgecolor="white", linewidth=0.6)
    has = lower[lower["v"].notna()]
    has.plot(ax=ax, column="v", cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="white", linewidth=0.6)
    ax.set_axis_off()
    return lower


def maps(j):
    s = load_states()
    cnt = j[j["state"].str.len() == 2]["state"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 5.4))
    lower = draw_states(ax, s, cnt, SEQ_CMAP, 0, cnt.max())
    for _, r in lower[(lower["v"].fillna(0) >= 15) & ~lower["code"].isin(["DC", "MD", "NJ", "DE"])].iterrows():
        c = r.geometry.representative_point()
        ax.text(c.x, c.y, f"{r['code']}\n{int(r['v'])}", ha="center", va="center", fontsize=7,
                color="white" if r["v"] > 50 else "#191919")
    sm = plt.cm.ScalarMappable(cmap=SEQ_CMAP, norm=plt.Normalize(0, cnt.max()))
    fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01).set_label("Unique postings")
    other = j["state"].isin(["Remote/Unknown", "Unknown"]).sum()
    ax.set_title("Where the jobs are: postings by state")
    subtitle(ax, f"{len(j)} unique Data Scientist + Data Analyst postings, Oct 23 - Dec 2, 2026; "
                 f"{other} remote / no-state postings not mapped")
    fig.savefig(CH / "map_states.png")
    plt.close(fig)

    # city bubbles
    import geonamescache
    gc = geonamescache.GeonamesCache()
    cities = pd.DataFrame(gc.get_cities().values())
    cities = cities[cities["countrycode"] == "US"].sort_values("population", ascending=False)
    lookup = {}
    for _, c in cities.iterrows():
        lookup.setdefault((c["name"].lower(), c["admin1code"]), (c["longitude"], c["latitude"]))
    rx = re.compile(r"([A-Za-z .'\-]+),\s*([A-Z]{2})\b")
    rows = []
    for loc in j["location"].fillna(""):
        m = rx.findall(loc)
        if m:
            city, st = m[-1][0].strip(), m[-1][1]
            city = re.sub(r"^(remote in|hybrid work in|hybrid remote in|in)\s+", "", city, flags=re.I).strip()
            rows.append((city, st, lookup.get((city.lower(), st))))
    cdf = pd.DataFrame(rows, columns=["city", "state", "xy"])
    found = cdf[cdf["xy"].notna()]
    agg = found.groupby(["city", "state"]).agg(n=("xy", "size"), xy=("xy", "first")).reset_index()
    pts = gpd.GeoDataFrame(agg, geometry=gpd.points_from_xy([p[0] for p in agg.xy], [p[1] for p in agg.xy]),
                           crs="EPSG:4326").to_crs("EPSG:5070")
    pts = pts[~pts["state"].isin(["AK", "HI", "PR"])].sort_values("n", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    s[~s["code"].isin(["AK", "HI", "PR"])].plot(ax=ax, color="#f2f2f2", edgecolor="white", linewidth=0.8)
    ax.scatter(pts.geometry.x, pts.geometry.y, s=pts["n"] * 9, color=SERIES[0], alpha=0.55,
               edgecolor="white", linewidth=0.8)
    placed = []
    for _, r in pts.iterrows():
        if len(placed) == 8:
            break
        x, y = r.geometry.x, r.geometry.y
        if any(np.hypot(x - a, y - b) < 250000 for a, b in placed):
            continue
        placed.append((x, y))
        ax.annotate(f"{r['city']}, {r['state']} ({r['n']})", (x, y), xytext=(0, 12), textcoords="offset points",
                    fontsize=7.5, ha="center", color="#191919",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    for n in (1, 10, 30):
        ax.scatter([], [], s=n * 9, color=SERIES[0], alpha=0.55, label=f"{n} posting{'s' if n > 1 else ''}")
    ax.legend(loc="lower left", labelspacing=1.4, borderpad=1)
    ax.set_axis_off()
    ax.set_title("Hiring hubs: postings by city")
    subtitle(ax, f"{len(found)} of {len(j)} postings matched to a city ({len(agg)} cities); labels = largest hub in each area")
    fig.savefig(CH / "map_cities.png")
    plt.close(fig)
    agg.drop(columns="xy").sort_values("n", ascending=False).to_csv(OUT / "city_counts.csv", index=False)

    # work type by state
    st = j[j["state"].str.len() == 2]
    top = st["state"].value_counts().head(12).index
    t = pd.crosstab(st[st["state"].isin(top)]["state"], st["work_type"], normalize="index").loc[top[::-1]] * 100
    n = st["state"].value_counts().loc[top[::-1]]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    left = np.zeros(len(t))
    for i, c in enumerate(["onsite", "hybrid", "remote"]):
        ax.barh(range(len(t)), t[c], left=left, color=SERIES[i], height=0.72, edgecolor="white", linewidth=2,
                label=c.capitalize())
        for k, (l, v) in enumerate(zip(left, t[c])):
            if v >= 9:
                ax.text(l + v / 2, k, f"{v:.0f}%", ha="center", va="center", fontsize=7.5,
                        color="white" if i != 2 else "#191919")
        left += t[c].values
    ax.set_axisbelow(True)
    ax.set_yticks(range(len(t)), [f"{s}  (n={n[s]})" for s in t.index])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of postings in the state")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("Onsite vs. hybrid vs. remote, by state (top 12 states)", pad=26)
    fig.savefig(CH / "worktype_by_state.png")
    plt.close(fig)

    # flexible share map (states with >= 8 postings)
    g = st.groupby("state").agg(n=("job_id", "size"), flex=("work_type", lambda w: (w != "onsite").mean() * 100))
    g2 = g[g["n"] >= 8]["flex"]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    lower = draw_states(ax, s, g2, SEQ_CMAP, 0, 70)
    for _, r in lower[lower["v"].notna() & ~lower["code"].isin(["DC", "MD", "NJ", "DE"])].iterrows():
        c = r.geometry.representative_point()
        ax.text(c.x, c.y, f"{r['code']}\n{r['v']:.0f}%", ha="center", va="center", fontsize=6.5,
                color="white" if r["v"] > 45 else "#191919")
    sm = plt.cm.ScalarMappable(cmap=SEQ_CMAP, norm=plt.Normalize(0, 70))
    fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01).set_label("% remote or hybrid")
    ax.set_title("Flexibility by location: share of postings that are remote or hybrid")
    subtitle(ax, "States with at least 8 postings; grey = fewer than 8 (not enough data)")
    fig.savefig(CH / "map_remote_share.png")
    plt.close(fig)
    out = g.join(pd.crosstab(st["state"], st["work_type"])).join(
        st.groupby("state")["salary_clean"].median().rename("median_salary")).sort_values("n", ascending=False)
    out.round(1).to_csv(OUT / "state_summary.csv")


def eda(j, sk):
    """Distributions for Chapter 2 (exploration statistics)."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for i, role in enumerate(["Data Scientist", "Data Analyst"]):
        v = j.loc[j["search_term"] == role, "salary_mid_year"].dropna() / 1000
        axes[0].hist(v, bins=np.arange(0, 420, 15), color=SERIES[i], alpha=0.6, label=role, edgecolor="white")
    axes[0].set_xlabel("Salary midpoint ($ thousand / yr)")
    axes[0].set_ylabel("Postings")
    axes[0].set_title("Salary distribution", fontsize=10)
    axes[0].legend(fontsize=7.5)
    sen = pd.crosstab(j["seniority"], j["search_term"]).reindex(
        ["intern", "junior", "mid / not stated", "senior", "lead/principal"]).fillna(0)
    x = np.arange(len(sen))
    for i, role in enumerate(["Data Scientist", "Data Analyst"]):
        axes[1].bar(x + (i - 0.5) * 0.38, sen[role], width=0.36, color=SERIES[i], label=role)
    axes[1].set_xticks(x, ["Intern", "Junior", "Mid/NS", "Senior", "Lead"], fontsize=8)
    axes[1].set_title("Seniority (from title)", fontsize=10)
    axes[1].grid(axis="x", visible=False)
    miss = pd.Series({
        "Salary": j["salary_mid_year"].isna().mean(), "Degree": (j["min_degree"] == "not stated").mean(),
        "Years exp.": j["min_years_experience"].isna().mean(), "H-1B": (j["h1b_sponsorship"] == "not mentioned").mean(),
        "OPT/CPT": (j["opt_cpt_accepted"] == "not mentioned").mean(), "State": j["state"].isin(["Unknown"]).mean(),
        "Work type": j["work_type"].isna().mean()}) * 100
    miss = miss.sort_values()
    axes[2].barh(miss.index, miss.values, color=SERIES[0], height=0.6)
    for k, v in enumerate(miss.values):
        axes[2].text(v + 1, k, f"{v:.0f}%", va="center", fontsize=7.5)
    axes[2].set_xlim(0, 110)
    axes[2].set_title("Missing / not stated (%)", fontsize=10)
    axes[2].grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(CH / "eda_distributions.png")
    plt.close(fig)

    summ = {
        "unique_jobs": len(j), "data_scientist": int((j.search_term == "Data Scientist").sum()),
        "data_analyst": int((j.search_term == "Data Analyst").sum()), "collection_days": j["first_seen"].nunique(),
        "first_day": j["first_seen"].min().date(), "last_day": j["first_seen"].max().date(),
        "companies": j["company"].nunique(), "states": j.loc[j.state.str.len() == 2, "state"].nunique(),
        "with_salary_%": round(j["salary_mid_year"].notna().mean() * 100, 1),
        "median_salary_DS": j.loc[j.search_term == "Data Scientist", "salary_clean"].median(),
        "median_salary_DA": j.loc[j.search_term == "Data Analyst", "salary_clean"].median(),
        "remote_%": round((j.work_type == "remote").mean() * 100, 1),
        "hybrid_%": round((j.work_type == "hybrid").mean() * 100, 1),
        "onsite_%": round((j.work_type == "onsite").mean() * 100, 1),
        "mean_skills_per_job": round(j["n_skills"].mean(), 1),
        "median_desc_chars": int(j["description"].str.len().median()),
        "h1b_yes_%": round((j.h1b_sponsorship == "yes").mean() * 100, 1),
        "h1b_no_%": round((j.h1b_sponsorship == "no").mean() * 100, 1),
        "clearance_%": round((j.citizenship_or_clearance_required == "yes").mean() * 100, 1),
    }
    pd.Series(summ).to_csv(OUT / "eda_summary.csv", header=["value"])
    print(pd.Series(summ).to_string())


def main():
    j, sk = load()
    t = skills_timeseries(j, sk)
    print(t.head(25).to_string(index=False))
    salary_timeseries(j)
    worktype_timeseries(j)
    heatmaps(j, sk)
    maps(j)
    eda(j, sk)


if __name__ == "__main__":
    main()
