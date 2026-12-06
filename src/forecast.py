"""Time-series analysis and 7-day forecast of the job market, per role.

Usage:  python src/forecast.py          (run after src/clean.py; run_pipeline.py does it all)

Daily series (one value per collection day, per role), built from jobs_clean and sightings:
  new_jobs        number of new unique postings that day           (descriptive: capped at 15 per
                                                                    search by the collector design)
  repeat_pct      % of that day's "last 24 hours" results that had (descriptive: shows Indeed
                  already been collected on an earlier day          re-posting old jobs)
  llm_genai_pct   % of new postings that mention LLM / GenAI skills
  python_pct      % of new postings that mention Python
  sql_pct         % of new postings that mention SQL
  remote_pct      % of new postings that are fully remote
  median_salary   median yearly salary midpoint of new postings (outliers excluded)

Only the last five are forecast; the first two are shown with a trend line only.

Models (each series, each role):
  1. Linear regression trend  (scikit-learn LinearRegression on day number), 95% prediction interval
  2. Holt's exponential smoothing (statsmodels ExponentialSmoothing, additive damped trend);
     days the agent did not run are filled by linear interpolation first
  3. Naive baseline: tomorrow = mean of the last 3 days

Back-test: each model is fitted without the last 4 collection days and scored on them (MAE).
The best model on the back-test is marked as the recommended one.

Writes to data/jobs.db: daily_metrics, forecasts, forecast_backtest
Charts:                 reports/charts/forecast/<role>_<metric>.png
"""
import sqlite3
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from statsmodels.tsa.holtwinters import ExponentialSmoothing  # noqa: E402

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "jobs.db"
CHARTS = ROOT / "reports" / "charts" / "forecast"

HORIZON = 7
HOLDOUT = 4
METRICS = {
    "llm_genai_pct": "Postings mentioning LLM / GenAI (%)",
    "python_pct": "Postings mentioning Python (%)",
    "sql_pct": "Postings mentioning SQL (%)",
    "remote_pct": "Fully remote postings (%)",
    "median_salary": "Median salary (USD / year)",
}
FORECAST_METRICS = list(METRICS)


# ---------------------------------------------------------------- daily series
def daily_metrics(con):
    jobs = pd.read_sql("SELECT job_id, first_seen, search_term, work_type, salary_clean FROM jobs_clean", con)
    jobs["is_remote"] = (jobs["work_type"] == "remote").astype(int)
    skills = pd.read_sql("SELECT job_id, skill FROM job_skills", con)
    sight = pd.read_sql("SELECT DISTINCT job_id, date_collected, search_term FROM sightings", con)
    first = jobs.set_index("job_id")["first_seen"]

    for skill, col in (("LLM / GenAI", "has_llm"), ("Python", "has_python"), ("SQL", "has_sql")):
        jobs[col] = jobs["job_id"].isin(skills.loc[skills["skill"] == skill, "job_id"]).astype(int)

    sight = sight[sight["job_id"].isin(first.index)]
    sight["is_repeat"] = (sight["date_collected"] > sight["job_id"].map(first)).astype(int)
    fresh = (sight.groupby(["search_term", "date_collected"])
             .agg(collected=("job_id", "nunique"), repeats=("is_repeat", "sum")).reset_index()
             .rename(columns={"date_collected": "date"}))
    fresh["repeat_pct"] = 100 * fresh["repeats"] / fresh["collected"]

    agg = (jobs.groupby(["search_term", "first_seen"])
           .agg(new_jobs=("job_id", "count"), llm_genai_pct=("has_llm", "mean"),
                python_pct=("has_python", "mean"), sql_pct=("has_sql", "mean"),
                remote_pct=("is_remote", "mean"),
                median_salary=("salary_clean", "median")).reset_index()
           .rename(columns={"first_seen": "date"}))
    for c in ("llm_genai_pct", "python_pct", "sql_pct", "remote_pct"):
        agg[c] = 100 * agg[c]

    df = fresh.merge(agg, on=["search_term", "date"], how="left")
    df = df.rename(columns={"search_term": "role"}).sort_values(["role", "date"])
    # the first day of each role cannot contain repeats by definition
    first_day = df.groupby("role")["date"].transform("min")
    df.loc[df["date"] == first_day, "repeat_pct"] = np.nan
    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- models
def _daynum(dates, start):
    return ((pd.to_datetime(dates) - start).dt.days.to_numpy()
            if isinstance(dates, pd.Series) else np.array([(d - start).days for d in dates]))


def fit_linear(train, future_dates):
    start = train["date"].min()
    x = _daynum(train["date"], start).reshape(-1, 1)
    y = train["value"].to_numpy()
    model = LinearRegression().fit(x, y)
    xf = _daynum(pd.Series(future_dates), start).reshape(-1, 1)
    pred = model.predict(xf)
    # 95% prediction interval
    n = len(y)
    resid = y - model.predict(x)
    s = np.sqrt((resid ** 2).sum() / max(n - 2, 1))
    xbar, sxx = x.mean(), ((x - x.mean()) ** 2).sum() or 1
    se = s * np.sqrt(1 + 1 / n + (xf.ravel() - xbar) ** 2 / sxx)
    t = stats.t.ppf(0.975, max(n - 2, 1))
    slope_per_week = float(model.coef_[0]) * 7
    p_value = float(stats.linregress(x.ravel(), y).pvalue)   # is the trend significant?
    return pred, pred - t * se, pred + t * se, slope_per_week, p_value


def fit_holt(train, future_dates):
    s = train.set_index("date")["value"].asfreq("D").interpolate()
    model = ExponentialSmoothing(s, trend="add", damped_trend=True, initialization_method="estimated").fit()
    steps = (pd.Timestamp(max(future_dates)) - s.index[-1]).days
    fc = model.forecast(steps)
    pred = fc.reindex(pd.to_datetime(future_dates)).to_numpy()
    resid_sd = float(np.nanstd(model.resid))
    return pred, pred - 1.96 * resid_sd, pred + 1.96 * resid_sd


def fit_naive(train, future_dates):
    v = float(train["value"].tail(3).mean())
    pred = np.full(len(future_dates), v)
    sd = float(train["value"].std() or 0)
    return pred, pred - 1.96 * sd, pred + 1.96 * sd


MODELS = {"Linear regression": fit_linear, "Holt exponential smoothing": fit_holt, "Naive (3-day mean)": fit_naive}


def clip(metric, arr):
    lo, hi = (0, 100) if metric.endswith("_pct") else (0, None)
    return np.clip(arr, lo, hi)


# ---------------------------------------------------------------- main
def main():
    con = sqlite3.connect(DB)
    daily = daily_metrics(con)

    fc_rows, bt_rows = [], []
    for role, grp in daily.groupby("role"):
        for metric in FORECAST_METRICS:
            series = grp[["date", metric]].rename(columns={metric: "value"}).dropna()
            if len(series) < HOLDOUT + 4:
                continue
            # ---- back-test
            train, test = series.iloc[:-HOLDOUT], series.iloc[-HOLDOUT:]
            scores = {}
            for name, fn in MODELS.items():
                pred = clip(metric, fn(train, list(test["date"]))[0])
                mae = float(np.mean(np.abs(pred - test["value"].to_numpy())))
                scores[name] = mae
                bt_rows.append({"role": role, "metric": metric, "model": name, "mae": round(mae, 2),
                                "train_days": len(train), "test_days": len(test)})
            best = min(scores, key=scores.get)

            # ---- final forecast on all data
            last = series["date"].max()
            future = [last + pd.Timedelta(days=i) for i in range(1, HORIZON + 1)]
            for name, fn in MODELS.items():
                out = fn(series, future)
                pred, lo, hi = (clip(metric, a) for a in out[:3])
                slope, pval = (out[3], out[4]) if name == "Linear regression" else (None, None)
                for d, p, l, h in zip(future, pred, lo, hi):
                    fc_rows.append({"role": role, "metric": metric, "model": name, "date": d.date().isoformat(),
                                    "forecast": round(float(p), 2), "lower": round(float(l), 2),
                                    "upper": round(float(h), 2), "best_model": int(name == best),
                                    "trend_per_week": None if slope is None else round(slope, 2),
                                    "trend_p_value": None if pval is None else round(pval, 3)})
            plot(role, metric, series, pd.DataFrame([r for r in fc_rows if r["role"] == role and
                                                    r["metric"] == metric]), best)

    forecasts = pd.DataFrame(fc_rows)
    backtest = pd.DataFrame(bt_rows)
    out_daily = daily.copy()
    out_daily["date"] = out_daily["date"].dt.date.astype(str)
    out_daily.round(2).to_sql("daily_metrics", con, if_exists="replace", index=False)
    forecasts.to_sql("forecasts", con, if_exists="replace", index=False)
    backtest.to_sql("forecast_backtest", con, if_exists="replace", index=False)
    con.commit()
    con.close()

    print(f"Daily metrics: {len(daily)} role-days | forecasts: {len(forecasts)} rows | charts -> {CHARTS}")
    best = backtest.loc[backtest.groupby(["role", "metric"])["mae"].idxmin()]
    trend = forecasts[(forecasts["model"] == "Linear regression")].drop_duplicates(["role", "metric"])
    for _, r in best.iterrows():
        tr = trend[(trend.role == r.role) & (trend.metric == r.metric)].iloc[0]
        sig = "significant" if tr.trend_p_value < 0.05 else "not significant"
        print(f"  {r.role:<15} {r.metric:<14} best: {r.model:<27} MAE {r.mae:>9}  "
              f"trend {tr.trend_per_week:+.2f}/week (p={tr.trend_p_value:.2f}, {sig})")


def plot(role, metric, series, fc, best):
    CHARTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(series["date"], series["value"], "o-", color="#1f2937", lw=1.5, ms=4, label="Actual")
    colors = {"Linear regression": "#2563eb", "Holt exponential smoothing": "#d97706"}
    # in-sample linear trend line
    start = series["date"].min()
    x = _daynum(series["date"], start).reshape(-1, 1)
    lr = LinearRegression().fit(x, series["value"])
    ax.plot(series["date"], lr.predict(x), "--", color="#2563eb", lw=1, alpha=0.7, label="Linear trend")
    for name, color in colors.items():
        f = fc[fc["model"] == name]
        d = pd.to_datetime(f["date"])
        ax.plot(d, f["forecast"], "-", color=color, lw=2,
                label=f"{name} forecast" + (" (best)" if name == best else ""))
        if name == best:
            ax.fill_between(d, f["lower"], f["upper"], color=color, alpha=0.12, label="95% interval")
    ax.set_title(f"{role}: {METRICS[metric]}", loc="left", fontsize=11, color="#1f2937")
    ax.legend(fontsize=7.5, frameon=False, loc="best")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / f"{role.lower().replace(' ', '-')}_{metric}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
