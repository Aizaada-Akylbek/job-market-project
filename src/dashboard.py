"""Live job-market dashboard. Reads data/jobs.db and refreshes itself when new data arrives.

Run:   streamlit run src/dashboard.py
Opens: http://localhost:8501

How the refresh works
  * Every 60 seconds the page checks raw/ for a file newer than data/jobs.db.
  * If there is one (the daily AI agent saved new jobs), it runs load -> clean -> forecast
    (src/run_pipeline.py, quick mode) and redraws every chart from the database.
  * Data is cached by the database's modification time, so charts never show stale numbers.
  * The "Refresh now" button in the sidebar forces the same update.
"""
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import run_pipeline  # noqa: E402
from forecast import METRICS  # noqa: E402

DB = run_pipeline.DB
ROLE_COLORS = alt.Scale(domain=["Data Scientist", "Data Analyst"], range=["#2563eb", "#d97706"])

st.set_page_config(page_title="Job Market Dashboard", page_icon="📊", layout="wide")


# ------------------------------------------------------------------ data
def update_if_needed(force=False):
    if force or run_pipeline.needs_update():
        with st.spinner("New data found - loading, cleaning and forecasting..."):
            run_pipeline.run(quick=True, verbose=False)
        st.cache_data.clear()
        return True
    return False


@st.cache_data(show_spinner=False)
def load(db_mtime):  # db_mtime is the cache key: new database -> fresh data
    con = sqlite3.connect(DB)
    q = lambda sql: pd.read_sql(sql, con)  # noqa: E731
    d = {
        "jobs": q("SELECT * FROM jobs_clean"),
        "skills": q("SELECT js.job_id, js.skill, j.search_term, j.week_label FROM job_skills js "
                    "JOIN jobs_clean j USING(job_id)"),
        "runs": q("SELECT * FROM runs"),
        "daily": q("SELECT * FROM daily_metrics"),
        "fc": q("SELECT * FROM forecasts"),
        "bt": q("SELECT * FROM forecast_backtest"),
        "dq": q("SELECT * FROM data_quality"),
    }
    con.close()
    d["daily"]["date"] = pd.to_datetime(d["daily"]["date"])
    d["fc"]["date"] = pd.to_datetime(d["fc"]["date"])
    return d


@st.fragment(run_every=60)
def watch_for_new_data():
    if run_pipeline.needs_update():
        update_if_needed()
        st.rerun(scope="app")
    st.caption(f"Checked for new data {datetime.now():%H:%M:%S}")


# ------------------------------------------------------------------ sidebar
update_if_needed()
with st.sidebar:
    st.header("Job Market Dashboard")
    st.caption("Indeed postings collected daily by an AI agent")
    if st.button("Refresh now", width="stretch"):
        update_if_needed(force=True)
        st.rerun()
    watch_for_new_data()

data = load(DB.stat().st_mtime)
jobs_all, daily_all = data["jobs"], data["daily"]

with st.sidebar:
    role = st.radio("Role", ["Both", "Data Scientist", "Data Analyst"])
    last_day = jobs_all["first_seen"].max()
    st.metric("Latest collection day", last_day)
    st.caption(f"Database updated {datetime.fromtimestamp(DB.stat().st_mtime):%b %d, %H:%M}")

roles = ["Data Scientist", "Data Analyst"] if role == "Both" else [role]
jobs = jobs_all[jobs_all["search_term"].isin(roles)]
skills = data["skills"][data["skills"]["search_term"].isin(roles)]
daily = daily_all[daily_all["role"].isin(roles)]


def pct(n, d):
    return f"{100 * n / d:.0f}%" if d else "–"


# ------------------------------------------------------------------ header KPIs
st.title("Data Science & Data Analyst Job Market")
c = st.columns(6)
c[0].metric("Unique jobs", f"{len(jobs):,}")
c[1].metric("Days collected", jobs["first_seen"].nunique())
c[2].metric("With salary", pct(jobs["salary_mid_year"].notna().sum(), len(jobs)))
c[3].metric("Median salary", f"${jobs['salary_clean'].median():,.0f}" if jobs["salary_clean"].notna().any() else "–")
c[4].metric("Fully remote", pct((jobs["work_type"] == "remote").sum(), len(jobs)))
c[5].metric("Will sponsor H-1B", pct((jobs["h1b_sponsorship"] == "yes").sum(), len(jobs)))

tab_ts, tab_skills, tab_sal, tab_work, tab_dq = st.tabs(
    ["Time series & forecast", "Skills", "Salary", "Work type & visa", "Data quality"])

# ------------------------------------------------------------------ time series & forecast
with tab_ts:
    left, right = st.columns([3, 1])
    with right:
        metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get)
        model_choice = st.selectbox("Forecast model", ["Best on back-test", "Linear regression",
                                                       "Holt exponential smoothing", "Naive (3-day mean)"])
        show_band = st.checkbox("95% interval", value=True)
    with left:
        layers = []
        act = daily[["role", "date", metric]].dropna()
        base = alt.Chart(act).encode(x=alt.X("date:T", title=None),
                                     y=alt.Y(f"{metric}:Q", title=METRICS[metric]),
                                     color=alt.Color("role:N", scale=ROLE_COLORS, title=None))
        layers.append(base.mark_line(point=True, strokeWidth=1.5).encode(
            tooltip=["role", alt.Tooltip("date:T"), alt.Tooltip(f"{metric}:Q", format=",.1f")]))
        layers.append(base.transform_regression("date", metric, groupby=["role"])
                      .mark_line(strokeDash=[4, 3], opacity=0.6))
        fc = data["fc"][(data["fc"]["metric"] == metric) & data["fc"]["role"].isin(roles)]
        fc = fc[fc["best_model"] == 1] if model_choice == "Best on back-test" else fc[fc["model"] == model_choice]
        if not fc.empty:
            fbase = alt.Chart(fc).encode(x="date:T", color=alt.Color("role:N", scale=ROLE_COLORS, title=None))
            if show_band:
                layers.append(fbase.mark_area(opacity=0.12).encode(y="lower:Q", y2="upper:Q"))
            layers.append(fbase.mark_line(strokeWidth=2.5).encode(
                y="forecast:Q", tooltip=["role", "model", alt.Tooltip("date:T"),
                                         alt.Tooltip("forecast:Q", format=",.1f")]))
        st.altair_chart(alt.layer(*layers).properties(height=360), width="stretch")
        st.caption("Dots: daily actual values. Dashed: linear trend. Solid after the last day: 7-day forecast.")

    st.subheader("Model comparison")
    bt = data["bt"][(data["bt"]["metric"] == metric) & data["bt"]["role"].isin(roles)]
    trend = (data["fc"][(data["fc"]["metric"] == metric) & (data["fc"]["model"] == "Linear regression")
                        & data["fc"]["role"].isin(roles)]
             .drop_duplicates("role")[["role", "trend_per_week", "trend_p_value"]])
    col1, col2 = st.columns(2)
    col1.dataframe(bt.pivot(index="model", columns="role", values="mae").round(2),
                   width="stretch")
    col1.caption(f"Back-test: models trained without the last {int(bt['test_days'].max()) if len(bt) else 4} "
                 "days, mean absolute error (MAE) on those days. Lower is better.")
    trend["significant (p<0.05)"] = trend["trend_p_value"] < 0.05
    col2.dataframe(trend.set_index("role"), width="stretch")
    col2.caption("Linear trend per week and its p-value. With only a few weeks of data, most trends "
                 "are not yet statistically significant.")

    st.subheader("Collection volume")
    v1, v2 = st.columns(2)
    v1.altair_chart(alt.Chart(daily).mark_bar().encode(
        x=alt.X("yearmonthdate(date):O", title=None), y=alt.Y("new_jobs:Q", title="New unique jobs"),
        color=alt.Color("role:N", scale=ROLE_COLORS, title=None), xOffset="role:N",
        tooltip=["role", "date:T", "new_jobs"]).properties(height=250), width="stretch")
    v1.caption("Capped by design at 15 per search per day (10 before Oct 28).")
    rep = daily.dropna(subset=["repeat_pct"])
    v2.altair_chart((alt.Chart(rep).mark_line(point=True).encode(
        x=alt.X("date:T", title=None), y=alt.Y("repeat_pct:Q", title="Already seen before (%)"),
        color=alt.Color("role:N", scale=ROLE_COLORS, title=None))).properties(height=250),
        width="stretch")
    v2.caption("Share of 'posted in last 24 hours' results that were already collected on an earlier day "
               "(Indeed re-posting old jobs).")

# ------------------------------------------------------------------ skills
with tab_skills:
    n = jobs["job_id"].nunique()
    top = (skills.groupby("skill")["job_id"].nunique().div(n).mul(100).round(1)
           .sort_values(ascending=False).head(15).reset_index(name="pct"))
    st.altair_chart(alt.Chart(top).mark_bar(color="#2563eb").encode(
        x=alt.X("pct:Q", title="% of postings"), y=alt.Y("skill:N", sort="-x", title=None),
        tooltip=["skill", "pct"]).properties(height=420, title="Top 15 skills"), width="stretch")
    pick = st.multiselect("Skills over time (weekly)", top["skill"].tolist(), default=top["skill"].head(5).tolist())
    per_week = jobs.groupby("week_label")["job_id"].nunique()
    wk = (skills[skills["skill"].isin(pick)].groupby(["week_label", "skill"])["job_id"].nunique()
          .reset_index(name="n"))
    wk["pct"] = 100 * wk["n"] / wk["week_label"].map(per_week)
    st.altair_chart(alt.Chart(wk).mark_line(point=True).encode(
        x=alt.X("week_label:O", title="Week"), y=alt.Y("pct:Q", title="% of postings"), color="skill:N",
        tooltip=["week_label", "skill", alt.Tooltip("pct:Q", format=".1f")]).properties(height=320),
        width="stretch")

# ------------------------------------------------------------------ salary
with tab_sal:
    sal = jobs.dropna(subset=["salary_clean"])
    order = ["intern", "junior", "mid / not stated", "senior", "lead/principal"]
    s1, s2 = st.columns(2)
    s1.altair_chart(alt.Chart(sal).mark_boxplot(extent=1.5).encode(
        x=alt.X("seniority:N", sort=order, title=None), y=alt.Y("salary_clean:Q", title="USD / year"),
        color=alt.Color("search_term:N", scale=ROLE_COLORS, title=None), xOffset="search_term:N")
        .properties(height=360, title="Salary by seniority"), width="stretch")
    s2.altair_chart(alt.Chart(sal).mark_bar(opacity=0.7).encode(
        x=alt.X("salary_clean:Q", bin=alt.Bin(maxbins=25), title="USD / year"), y=alt.Y("count():Q", stack=None),
        color=alt.Color("search_term:N", scale=ROLE_COLORS, title=None))
        .properties(height=360, title="Salary distribution"), width="stretch")
    st.caption(f"{len(sal)} postings with a salary; {int(jobs['salary_outlier'].sum())} outliers "
               "(IQR rule) excluded. Hourly and monthly pay converted to yearly.")

# ------------------------------------------------------------------ work type & visa
with tab_work:
    w1, w2 = st.columns(2)
    wt = jobs.groupby(["search_term", "work_type"]).size().reset_index(name="n")
    w1.altair_chart(alt.Chart(wt).mark_bar().encode(
        x=alt.X("n:Q", stack="normalize", title="Share", axis=alt.Axis(format="%")),
        y=alt.Y("search_term:N", title=None), color=alt.Color("work_type:N", title=None),
        tooltip=["search_term", "work_type", "n"]).properties(height=160, title="Work type"),
        width="stretch")
    visa = (jobs.melt(id_vars="search_term", value_vars=["h1b_sponsorship", "opt_cpt_accepted",
                                                         "citizenship_or_clearance_required"])
            .groupby(["search_term", "variable", "value"]).size().reset_index(name="n"))
    w2.altair_chart(alt.Chart(visa).mark_bar().encode(
        x=alt.X("n:Q", stack="normalize", title="Share", axis=alt.Axis(format="%")),
        y=alt.Y("variable:N", title=None, axis=alt.Axis(labelLimit=250)),
        color=alt.Color("value:N", title=None, legend=alt.Legend(orient="bottom")),
        row=alt.Row("search_term:N", title=None), tooltip=["variable", "value", "n"])
        .properties(height=110, title="Visa & citizenship"), width="stretch")
    states = jobs[~jobs["state"].isin(["Unknown", "Remote/Unknown"])]["state"].value_counts().head(12)
    st.altair_chart(alt.Chart(states.reset_index(name="n")).mark_bar(color="#2563eb").encode(
        x=alt.X("state:N", sort="-y", title=None), y=alt.Y("n:Q", title="Postings"))
        .properties(height=260, title="Top states"), width="stretch")

# ------------------------------------------------------------------ data quality
with tab_dq:
    dq = data["dq"]
    st.write(f"From **{dq.loc[dq.metric == 'Job records in raw files', 'value'].iloc[0]} raw records** to "
             f"**{dq.loc[dq.metric == 'Unique jobs after cleaning', 'value'].iloc[0]} clean, unique jobs**. "
             f"Computed {dq['computed_at'].iloc[0]} by `src/clean.py` (both roles).")
    funnel = dq[dq["stage"].isin(["Removed"])]
    st.altair_chart(alt.Chart(funnel).mark_bar(color="#ef4444").encode(
        x=alt.X("value:Q", title="Records removed"),
        y=alt.Y("metric:N", sort="-x", title=None, axis=alt.Axis(labelLimit=400)),
        tooltip=["metric", "value", "pct", "note"]).properties(height=180), width="stretch")
    st.dataframe(dq.drop(columns="computed_at"), width="stretch", hide_index=True)
