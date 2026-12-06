"""Final hold-out test on our own Indeed collection (professor's request: ~10 held-out days).

Usage:  python src/holdout_final.py      (after load_db.py and clean.py)

Split (fixed on 2026-11-20, before any test data existed; see forecast_holdout.py):
    Train: collection days 2026-10-23 .. 2026-11-19
    Test : collection days 2026-11-20 .. 2026-12-02  (12 collection days; Nov 25 missed)
           includes Thanksgiving (Nov 26) and Black Friday weekend -> "holiday" sub-window Nov 26-30

Targets (daily, from NEW postings first seen that day; per role and both roles pooled):
    llm_genai_pct, python_pct, sql_pct, remote_pct  (share of the day's new postings, %)
    median_salary                                   (median yearly salary midpoint, outliers removed)

Models (fitted once on train, forecast every test day):
    Naive (last value), Historical mean, Moving average (7 days), Linear trend, SES,
    Holt damped trend, ARIMA(1,0,0)
Scores: MAE, RMSE (all), MAPE (salary only; undefined for shares near 0), and a
"sampling-noise floor": the MAE a model would get even if it knew the TRUE share,
because each day is only ~15 postings (binomial noise). Models cannot beat this floor.

Also: holiday effect tests (volume and composition, holiday vs. normal days).
Outputs: reports/final/micro_*.csv, reports/final/charts/micro_*.png
"""
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

import style
from style import SERIES, TEXT2, HOLIDAY, plt, subtitle

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "jobs.db"
OUT = ROOT / "reports" / "final"
CH = OUT / "charts"
CH.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2026-11-19")
TEST_END = pd.Timestamp("2026-12-02")
HOL = (pd.Timestamp("2026-11-26"), pd.Timestamp("2026-11-30"))
SKILLS = {"llm_genai_pct": "LLM / GenAI", "python_pct": "Python", "sql_pct": "SQL"}
LABEL = {"llm_genai_pct": "LLM / GenAI mentioned (%)", "python_pct": "Python mentioned (%)",
         "sql_pct": "SQL mentioned (%)", "remote_pct": "Fully remote (%)", "median_salary": "Median salary ($/yr)"}
rng = np.random.default_rng(42)


def load():
    con = sqlite3.connect(DB)
    j = pd.read_sql("SELECT job_id, first_seen, search_term, work_type, salary_clean, state FROM jobs_clean",
                    con, parse_dates=["first_seen"])
    sk = pd.read_sql("SELECT job_id, skill FROM job_skills", con)
    runs = pd.read_sql("SELECT date_collected, search_term, SUM(n_jobs) n FROM runs GROUP BY 1,2", con,
                       parse_dates=["date_collected"])
    for col, s in SKILLS.items():
        j[col] = j["job_id"].isin(sk.loc[sk["skill"] == s, "job_id"]).astype(float) * 100
    j["remote_pct"] = (j["work_type"] == "remote").astype(float) * 100
    return j, runs


def daily(j, role):
    d = j if role == "Both roles" else j[j["search_term"] == role]
    if role == "Both roles":
        d = d[d["first_seen"] >= "2026-10-28"]            # both searches run from Oct 28
    g = d.groupby("first_seen")
    out = g[list(SKILLS) + ["remote_pct"]].mean()
    out["median_salary"] = g["salary_clean"].median()
    out["n"] = g.size()
    out["n_salary"] = g["salary_clean"].count()
    return out


# ------------------------------------------------------------------ models
def fit_predict(train, h):
    y = train.values
    t = np.arange(len(y))
    out = {}
    out["Naive (last value)"] = np.repeat(y[-1], h)
    out["Historical mean"] = np.repeat(y.mean(), h)
    out["Moving average (7)"] = np.repeat(y[-7:].mean(), h)
    b = np.polyfit(t, y, 1)
    out["Linear trend"] = np.polyval(b, np.arange(len(y), len(y) + h))
    out["Simple exp. smoothing"] = SimpleExpSmoothing(y, initialization_method="estimated").fit().forecast(h)
    out["Holt damped trend"] = ExponentialSmoothing(y, trend="add", damped_trend=True,
                                                   initialization_method="estimated").fit().forecast(h)
    out["ARIMA(1,0,0)"] = ARIMA(y, order=(1, 0, 0), trend="c").fit().forecast(h)
    return out


def clip(metric, a):
    return np.clip(a, 0, 100) if metric != "median_salary" else np.maximum(a, 0)


def noise_floor(test_n, p, sims=4000):
    """Expected MAE of a perfect model that predicts the true share p, given n postings per day."""
    p = p / 100
    errs = [np.abs(rng.binomial(n, p, sims) / n - p).mean() * 100 for n in test_n]
    return float(np.mean(errs))


def main():
    j, runs = load()
    rows, preds_rows = [], []
    series_store = {}
    for role in ["Both roles", "Data Scientist", "Data Analyst"]:
        dd = daily(j, role)
        for metric in LABEL:
            s = dd[metric].dropna()
            if metric == "median_salary":
                s = s[dd.loc[s.index, "n_salary"] >= 3]
            tr, te = s[:TRAIN_END], s[(s.index > TRAIN_END) & (s.index <= TEST_END)]
            preds = {k: clip(metric, v) for k, v in fit_predict(tr, len(te)).items()}
            series_store[(role, metric)] = (tr, te, preds)
            hol = (te.index >= HOL[0]) & (te.index <= HOL[1])
            if metric != "median_salary":
                floor = noise_floor(dd.loc[te.index, "n"].astype(int).values, te.mean())
            else:
                floor = np.nan
            for name, p in preds.items():
                e = p - te.values
                r = {"role": role, "metric": metric, "model": name, "train_days": len(tr), "test_days": len(te),
                     "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
                     "MAE_before_holiday": np.abs(e[~hol]).mean(), "MAE_holiday": np.abs(e[hol]).mean(),
                     "noise_floor_MAE": floor}
                r["MAPE_%"] = (np.abs(e) / te.values).mean() * 100 if metric == "median_salary" else np.nan
                rows.append(r)
                for d, a, pv in zip(te.index, te.values, p):
                    preds_rows.append({"role": role, "metric": metric, "model": name, "date": d.date(),
                                       "actual": a, "predicted": pv})
    sc = pd.DataFrame(rows)
    sc["rank"] = sc.groupby(["role", "metric"])["MAE"].rank()
    sc.round(2).to_csv(OUT / "micro_holdout_scores.csv", index=False)
    pd.DataFrame(preds_rows).round(2).to_csv(OUT / "micro_holdout_predictions.csv", index=False)

    # model league table: mean rank across all 15 series, and wins
    league = (sc.groupby("model").agg(mean_rank=("rank", "mean"), wins=("rank", lambda r: int((r == 1).sum())),
                                      last_place=("rank", lambda r: int((r == r.max()).sum())))
              .sort_values("mean_rank").round(2))
    # relative MAE vs historical mean (scale-free across metrics)
    base = sc[sc["model"] == "Historical mean"].set_index(["role", "metric"])["MAE"]
    sc["rel_MAE"] = sc.apply(lambda r: r["MAE"] / base.loc[(r["role"], r["metric"])], axis=1)
    league["mean_MAE_vs_hist_mean"] = sc.groupby("model")["rel_MAE"].mean().round(2)
    league.to_csv(OUT / "micro_model_league.csv")
    print(league.to_string())

    pooled = sc[sc["role"] == "Both roles"].pivot_table(index="model", columns="metric", values="MAE").round(1)
    pooled = pooled[list(LABEL)]
    floors = sc[(sc["role"] == "Both roles")].groupby("metric")["noise_floor_MAE"].first().round(1)
    pooled.loc["(noise floor)"] = floors[list(LABEL)]
    pooled.to_csv(OUT / "micro_pooled_mae.csv")
    print(pooled.to_string())
    sal = sc[(sc["metric"] == "median_salary")].pivot_table(index="model", columns="role", values="MAPE_%").round(1)
    sal.to_csv(OUT / "micro_salary_mape.csv")
    print(sal.to_string())
    hol = (sc[(sc["role"] == "Both roles") & (sc["metric"] != "median_salary")]
           .groupby("model")[["MAE_before_holiday", "MAE_holiday"]].mean().round(2))
    hol.to_csv(OUT / "micro_holiday_error.csv")
    print(hol.to_string())

    # ------------------------------------------------ chart: hold-out small multiples (pooled)
    fig, axes = plt.subplots(len(LABEL), 1, figsize=(8.4, 11), sharex=True)
    show = ["Naive (last value)", "Historical mean", "Linear trend", "Holt damped trend"]
    for ax, metric in zip(axes, LABEL):
        tr, te, preds = series_store[("Both roles", metric)]
        ax.plot(tr.index, tr.values, "o-", color="#9a9a9a", lw=1.2, ms=3.5, label="Train (actual)")
        ax.plot(te.index, te.values, "o-", color="#191919", lw=1.8, ms=4, label="Test (actual)")
        for i, name in enumerate(show):
            ax.plot(te.index, preds[name], "--", color=SERIES[i], lw=1.6, label=name)
        ax.axvspan(HOL[0] - pd.Timedelta(hours=12), HOL[1] + pd.Timedelta(hours=12), color=HOLIDAY, alpha=0.12, lw=0)
        ax.axvline(TRAIN_END + pd.Timedelta(hours=12), color=TEXT2, lw=0.8, ls=":")
        ax.set_ylabel(LABEL[metric], fontsize=8)
    fig.suptitle("Hold-out test on our Indeed data (both roles pooled)", x=0.01, y=0.993, ha="left", va="top",
                 fontweight="bold", fontsize=12)
    fig.text(0.01, 0.966, "Train Oct 28-Nov 19, test Nov 20-Dec 2 (12 collection days). Shaded = Thanksgiving-Black Friday weekend",
             ha="left", va="top", fontsize=8.5, color=TEXT2)
    axes[0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.958))
    fig.autofmt_xdate()
    fig.savefig(CH / "micro_holdout.png")
    plt.close(fig)

    # ------------------------------------------------ holiday effect: volume + composition
    r = runs.pivot_table(index="date_collected", columns="search_term", values="n", aggfunc="sum")
    newj = j.groupby(["first_seen", "search_term"]).size().unstack()
    vol = pd.DataFrame({"DS_collected": r["Data Scientist"], "DA_collected": r["Data Analyst"],
                        "DS_new": newj["Data Scientist"], "DA_new": newj["Data Analyst"]})["2026-10-28":]
    vol["holiday"] = (vol.index >= HOL[0]) & (vol.index <= HOL[1])
    vol.to_csv(OUT / "micro_daily_volume.csv")

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    for i, (c, lab) in enumerate((("DS_new", "Data Scientist"), ("DA_new", "Data Analyst"))):
        ax.plot(vol.index, vol[c], "o-", color=SERIES[i], ms=4, lw=1.6, label=f"{lab}: new postings found")
    ax.axhline(15, color=TEXT2, lw=0.8, ls=":")
    ax.text(vol.index[0], 15.6, "collector target: 15 per search per day", fontsize=7.5, color=TEXT2)
    ax.axvspan(HOL[0] - pd.Timedelta(hours=12), HOL[1] + pd.Timedelta(hours=12), color=HOLIDAY, alpha=0.12, lw=0)
    ax.set_ylabel("New unique postings")
    ax.set_title("Thanksgiving week: the agent could not find 15 new Data Scientist postings")
    subtitle(ax, "New (never-seen) postings per search per day, 'posted in last 24 hours' filter; shaded = Nov 26-30")
    ax.legend(loc="lower left")
    ax.set_ylim(0, 31)
    fig.autofmt_xdate()
    fig.savefig(CH / "micro_daily_volume.png")
    plt.close(fig)

    # composition tests: holiday vs. other days (new postings)
    jj = j[j["first_seen"] >= "2026-10-28"].copy()
    jj["holiday"] = jj["first_seen"].between(*HOL)
    import statsmodels.formula.api as smf
    jj["hol"] = jj["holiday"].astype(int)
    jj["ds"] = (jj["search_term"] == "Data Scientist").astype(int)
    comp = []
    for col, lab in [("llm_genai_pct", "LLM / GenAI"), ("python_pct", "Python"), ("sql_pct", "SQL"),
                     ("remote_pct", "Fully remote")]:
        ct = pd.crosstab(jj["holiday"], jj[col] > 0)
        chi2, p, *_ = stats.chi2_contingency(ct)
        jj["y"] = (jj[col] > 0).astype(int)
        m = smf.logit("y ~ hol + ds", jj).fit(disp=0)      # same test, controlling for the role mix
        comp.append({"variable": lab, "normal_days_%": round(jj.loc[~jj.holiday, col].mean(), 1),
                     "holiday_%": round(jj.loc[jj.holiday, col].mean(), 1), "p_value": round(p, 3),
                     "p_value_role_adjusted": round(m.pvalues["hol"], 3)})
    a = jj.loc[~jj.holiday, "salary_clean"].dropna()
    b = jj.loc[jj.holiday, "salary_clean"].dropna()
    comp.append({"variable": "Median salary ($)", "normal_days_%": round(a.median()), "holiday_%": round(b.median()),
                 "p_value": round(stats.mannwhitneyu(a, b).pvalue, 3)})
    comp = pd.DataFrame(comp)
    comp["n_holiday_jobs"] = int(jj.holiday.sum())
    comp["n_normal_jobs"] = int((~jj.holiday).sum())
    comp.to_csv(OUT / "micro_holiday_composition.csv", index=False)
    print(comp.to_string(index=False))
    ds = vol["DS_new"]
    print("DS new/day normal vs holiday:", round(ds[~vol.holiday].mean(), 1), round(ds[vol.holiday].mean(), 1),
          "MWU p=", round(stats.mannwhitneyu(ds[~vol.holiday].dropna(), ds[vol.holiday].dropna()).pvalue, 4))


if __name__ == "__main__":
    main()
