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
@st.cache_data
def holdout_train_series(role, metric):
    """Training-day values exactly as in the paper's hold-out (src/holdout_final.py, Figure 13)."""
    import holdout_final as hf
    j, _ = hf.load()
    dd = hf.daily(j, role)
    s = dd[metric].dropna()
    if metric == "median_salary":
        s = s[dd.loc[s.index, "n_salary"] >= 3]
    tr = s[:hf.TRAIN_END]
    return tr.rename("value").rename_axis("date").reset_index()


@st.cache_data(show_spinner="Computing the paper's figures from the database...")
def paper_data(db_mtime):
    """Data for the paper's figures, computed with the paper's own formulas (src/paper_charts.py).
    db_mtime is the cache key: a new database -> recomputed."""
    import analysis_charts as ac
    import paper_charts as pc
    j, sk = ac.load()
    d = pc.compute(j, sk)
    d["geo"], d["labels"] = pc.state_geo()
    return d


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

    # ---- Final hold-out test: the same numbers as the paper (Section 4, Tables 8-10, Figures 13 and 2)
    st.subheader("Model test: 12-day hold-out (paper, Section 4)")
    st.caption("Train Oct 23 - Nov 19, test Nov 20 - Dec 2 (12 collection days). Split fixed on Nov 20, "
               "before any test data existed. 7 models fitted once on the training days. "
               "Results from src/holdout_final.py (reports/final/micro_*.csv).")
    FIN = SRC.parent / "reports" / "final"
    HO_LABEL = {"llm_genai_pct": "LLM/GenAI (pp)", "python_pct": "Python (pp)", "sql_pct": "SQL (pp)",
                "remote_pct": "Remote (pp)", "median_salary": "Median salary ($)"}
    ho_role = "Both roles" if role == "Both" else role
    preds = pd.read_csv(FIN / "micro_holdout_predictions.csv", parse_dates=["date"])
    scores = pd.read_csv(FIN / "micro_holdout_scores.csv")
    MODELS7 = ["Historical mean", "Simple exp. smoothing", "ARIMA(1,0,0)", "Moving average (7)",
               "Holt damped trend", "Linear trend", "Naive (last value)"]

    h1, h2 = st.columns([3, 1])
    with h2:
        ho_metric = st.selectbox("Target", list(HO_LABEL), format_func=lambda m: METRICS.get(m, m),
                                 key="ho_metric")
        ho_models = st.multiselect("Models", MODELS7, key="ho_models",
                                   default=["Naive (last value)", "Historical mean", "Linear trend",
                                            "Holt damped trend"])
    with h1:
        tr = holdout_train_series(ho_role, ho_metric)
        pr = preds[(preds["role"] == ho_role) & (preds["metric"] == ho_metric)]
        te = pr.drop_duplicates("date")[["date", "actual"]]
        lay = [
            alt.Chart(pd.DataFrame({"start": [pd.Timestamp("2026-11-25 12:00")],
                                    "end": [pd.Timestamp("2026-11-30 12:00")]}))
            .mark_rect(opacity=0.12, color="#f59e0b").encode(x="start:T", x2="end:T"),
            alt.Chart(pd.DataFrame({"d": [pd.Timestamp("2026-11-19 12:00")]}))
            .mark_rule(strokeDash=[2, 2], color="#888").encode(x="d:T"),
            alt.Chart(tr.assign(series="Train (actual)")).mark_line(point=True, color="#9a9a9a")
            .encode(x=alt.X("date:T", title=None), y=alt.Y("value:Q", title=METRICS.get(ho_metric, ho_metric)),
                    tooltip=[alt.Tooltip("date:T"), alt.Tooltip("value:Q", format=",.1f")]),
            alt.Chart(te).mark_line(point=True, color="#191919", strokeWidth=2.2)
            .encode(x="date:T", y="actual:Q",
                    tooltip=[alt.Tooltip("date:T"), alt.Tooltip("actual:Q", title="Test (actual)", format=",.1f")]),
        ]
        sel = pr[pr["model"].isin(ho_models)]
        if not sel.empty:
            lay.append(alt.Chart(sel).mark_line(strokeDash=[5, 3], strokeWidth=1.8)
                       .encode(x="date:T", y="predicted:Q", color=alt.Color("model:N", title=None,
                               legend=alt.Legend(orient="bottom")),
                               tooltip=["model", alt.Tooltip("date:T"),
                                        alt.Tooltip("predicted:Q", format=",.1f")]))
        st.altair_chart(alt.layer(*lay).properties(height=340), width="stretch")
        st.caption(f"{ho_role}. Grey: training days (actual). Black: test days (actual). Dashed: each model's "
                   "forecast for the test days. Shaded: Thanksgiving - Black Friday weekend (Nov 26-30). "
                   "Same data as Figure 13.")

    sc = scores[(scores["role"] == ho_role) & (scores["metric"] == ho_metric)].set_index("model")
    cols = ["MAE", "RMSE", "MAE_before_holiday", "MAE_holiday"] + (["MAPE_%"] if ho_metric == "median_salary" else [])
    st.markdown(f"**Hold-out error for this target and role** ({ho_role}, lower is better)")
    st.dataframe(sc[cols + ["rank"]].sort_values("rank"), width="stretch")
    if ho_metric != "median_salary" and sc["noise_floor_MAE"].notna().any():
        st.caption(f"Noise floor (error a perfect model would still make with ~28 postings a day): "
                   f"{sc['noise_floor_MAE'].iloc[0]:.1f} pp.")

    t1, t2 = st.columns(2)
    pooled = pd.read_csv(FIN / "micro_pooled_mae.csv", index_col=0)
    pooled.index = pooled.index.str.replace("(noise floor)", "Noise floor (perfect model)", regex=False)
    pooled = pooled.rename(columns=HO_LABEL)
    t1.markdown("**Table 8: Hold-out MAE, both roles pooled, 12 test days**")
    t1.dataframe(pooled, width="stretch")
    league = pd.read_csv(FIN / "micro_model_league.csv", index_col=0)
    league.columns = ["Mean rank (1-7)", "Wins (of 15)", "Last place (of 15)", "MAE vs. historical mean"]
    t2.markdown("**Table 9: Model league over all 15 series (3 roles x 5 targets)**")
    t2.dataframe(league, width="stretch")
    hol_err = pd.read_csv(FIN / "micro_holiday_error.csv", index_col=0)
    hol_err.columns = ["MAE before holiday (pp)", "MAE holiday Nov 26-30 (pp)"]
    t1.markdown("**Table 10: Hold-out error before vs. during the holiday (share targets, both roles)**")
    t1.dataframe(hol_err, width="stretch")
    t2.markdown("**Result**")
    t2.write("Most accurate: historical mean and simple exponential smoothing, with ARIMA(1,0,0) "
             "essentially tied. Most error: linear trend, Holt damped trend and naive. Daily samples are "
             "dominated by sampling noise, so models that follow a slope or the last day turn noise into error.")

    st.subheader("Collection volume (paper, Figure 2)")
    vol = pd.read_csv(FIN / "micro_daily_volume.csv", index_col=0, parse_dates=True)
    vl = (vol[["DS_new", "DA_new"]].rename(columns={"DS_new": "Data Scientist", "DA_new": "Data Analyst"})
          .rename_axis("date").reset_index().melt("date", var_name="role", value_name="new"))
    vl = vl[vl["role"].isin(roles)]
    st.altair_chart(alt.layer(
        alt.Chart(pd.DataFrame({"start": [pd.Timestamp("2026-11-25 12:00")],
                                "end": [pd.Timestamp("2026-11-30 12:00")]}))
        .mark_rect(opacity=0.12, color="#f59e0b").encode(x="start:T", x2="end:T"),
        alt.Chart(pd.DataFrame({"y": [15]})).mark_rule(strokeDash=[2, 2], color="#888").encode(y="y:Q"),
        alt.Chart(vl).mark_line(point=True).encode(
            x=alt.X("date:T", title=None), y=alt.Y("new:Q", title="New unique postings", scale=alt.Scale(domain=[0, 31])),
            color=alt.Color("role:N", scale=ROLE_COLORS, title=None),
            tooltip=["role", alt.Tooltip("date:T"), "new"])).properties(height=260), width="stretch")
    st.caption("New (never-seen) postings per search per day, 'posted in last 24 hours' filter. Dotted line: "
               "collector target of 15 per search per day. Shaded: Nov 26-30. Thanksgiving week: the agent "
               "could not find 15 new Data Scientist postings (4, 3 and 1 on Nov 27-29).")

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

    # Figure 8: US map, computed live from the database (same rules as the paper); follows the Role filter
    import paper_charts as pc
    PD = paper_data(DB.stat().st_mtime)
    st.altair_chart(pc.fig_state_map(PD["geo"], PD["labels"], jobs,
                                     "Data Scientist + Data Analyst" if role == "Both" else role), width="stretch")
    st.caption("Figure 8: Choropleth map of postings by state. Hover over a state for its count.")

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


# ------------------------------------------------------------------ the paper's figures (interactive)
# Same calculations as src/analysis_charts.py (see src/paper_charts.py); both roles, as in the paper.
import paper_charts as pc  # noqa: E402
PD = paper_data(DB.stat().st_mtime)
PAPER_NOTE = ("Paper figure, computed live from data/jobs.db with the paper's formulas (both roles; the Role "
              "filter does not apply). Hover for values.")

with tab_skills:
    st.divider()
    st.subheader("Paper: skill demand (Section 2.2.3)")
    st.caption(PAPER_NOTE)
    st.altair_chart(pc.fig_skills(PD["skills_weekly"], PD["skills_verdict"]))
    st.caption("Figure 3: Weekly skill demand with 95% intervals and trend tests")
    t6 = PD["skill_trends"].head(14).rename(columns={
        "skill": "Skill", "share_%": "All %", "share_DS_%": "DS %", "share_DA_%": "DA %",
        "odds_ratio_per_30d": "Odds/30 days", "p_value": "p", "p_adj_BH": "p (BH)"})
    st.markdown("**Table 6: Skill demand by role and trend test (top 14 skills)**")
    st.dataframe(t6, hide_index=True, width="stretch")
    h1, h2 = st.columns(2)
    h1.altair_chart(pc.fig_heat_week(PD["heat_week"], PD["heat_week_order"], PD["heat_week_cols"]), width="stretch")
    h1.caption("Figure 4: Heat map of the top 20 skills by week")
    h2.altair_chart(pc.fig_lift(PD["lift"], PD["lift_order"]), width="stretch")
    h2.caption("Figure 5: Skill co-occurrence heat map (lift)")

with tab_sal:
    st.divider()
    st.subheader("Paper: salary (Section 2.2.3)")
    st.caption(PAPER_NOTE)
    st.altair_chart(pc.fig_eda(PD["eda_salary"], PD["eda_seniority"], PD["eda_missing"]))
    st.caption("Figure 1: Salary, seniority and missing-value distributions")
    st.altair_chart(pc.fig_salary(PD["salary_weekly"]), width="stretch")
    st.caption("Figure 6: Weekly median salary by role with 95% bootstrap intervals")

with tab_work:
    st.divider()
    st.subheader("Paper: work type and location (Section 2.2.3)")
    st.caption(PAPER_NOTE)
    st.altair_chart(pc.fig_worktype(PD["worktype_weekly"]), width="stretch")
    st.caption("Figure 7: Weekly share of onsite, hybrid and remote postings")
    st.altair_chart(pc.fig_cities(PD["geo"], PD["cities"], len(jobs_all), PD["cities_meta"]), width="stretch")
    st.caption("Figure 9: Bubble map of postings by city")
    st.altair_chart(pc.fig_worktype_state(PD["worktype_state"], PD["worktype_state_order"]), width="stretch")
    st.caption("Figure 10: Onsite, hybrid and remote postings by state (top 12 states)")
    st.altair_chart(pc.fig_flex_map(PD["geo"], PD["labels"], PD["flex"]), width="stretch")
    st.caption("Figure 11: Share of remote or hybrid postings by state")

with tab_dq:
    st.divider()
    st.subheader("Paper: Table 5, data cleaning and quality funnel")
    dqi = data["dq"].set_index("metric")

    def dqv(metric):
        return dqi.loc[metric, "value"], dqi.loc[metric, "pct"]

    rows = [("Raw records", dqv("Job records in raw files")[0], None, ""),
            ("Old-format test records removed", *dqv("Old-format test records (no job_id)"), "% of raw"),
            ("Same job, same day (re-run) removed", *dqv("Same job collected again on the same day"), "% of raw"),
            ("Same job, later day (kept as sighting)", *dqv("Same job collected again on a later day"), "% of raw"),
            ("Reposts (same title+company+location)",
             *dqv("Reposted job (same title, company, location; new job_id)"), "% of raw"),
            ("Unique clean jobs", *dqv("Unique jobs after cleaning"), "% of raw"),
            ("No salary posted", *dqv("No salary posted"), "% of clean; left empty, not guessed"),
            ("Salary outliers (IQR, per role)", *dqv("Salary outliers (IQR rule, per role)"),
             "%; excluded from salary statistics"),
            ("H-1B sponsorship not mentioned", *dqv("H-1B sponsorship not mentioned"), "%"),
            ("Citizenship or clearance required", *dqv("Citizenship or clearance required: yes"), "%"),
            ("Degree requirement not stated", *dqv("Degree requirement not stated"), "%"),
            ("Years of experience not stated", *dqv("Years of experience not stated"), "%"),
            ("State not readable", *dqv("State could not be read from location"), "% (plus 32 fully remote)")]
    t5 = pd.DataFrame([{"Check": c, "Count": int(v),
                        "Note": (f"{p:.1f}{n}" if p is not None and pd.notna(p) else n)} for c, v, p, n in rows])
    st.dataframe(t5, hide_index=True, width="stretch")

