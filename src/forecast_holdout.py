"""Fixed hold-out test of the forecasting models (professor's request, 2026-11-20).

Usage:  python src/forecast_holdout.py        (run after src/run_pipeline.py has loaded the newest files)

Why this file exists
  src/forecast.py back-tests on the LAST 4 collection days, so its test window moves every day.
  This script uses one FIXED split instead, decided before the test data was seen:

    Train:  all collection days up to and including 2026-11-19
    Test:   2026-11-20 to 2026-11-30   (includes Thanksgiving, 2026-11-26, and Black Friday)

  Each model (linear regression, Holt, naive 3-day mean) is fitted ONCE on the train days and
  scored on the test days with MAE. The models are the same functions as in src/forecast.py,
  imported unchanged, so nothing is tuned on the test data.

  The test days are also split into "before Thanksgiving" (Nov 20-25) and "holiday period"
  (Nov 26-30), to show whether the error grows when hiring slows for the holidays (seasonality).

src/forecast.py is NOT changed and still runs as before (the dashboard keeps working).

Writes to data/jobs.db:  holdout_scores      MAE per role, metric, model and period
                         holdout_predictions one row per test day: actual vs each model's prediction
Report:                  reports/holdout_results.md
Charts:                  reports/charts/holdout/<role>_<metric>.png
"""
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast import METRICS, MODELS, clip, daily_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "jobs.db"
CHARTS = ROOT / "reports" / "charts" / "holdout"
REPORT = ROOT / "reports" / "holdout_results.md"

TRAIN_END = pd.Timestamp("2026-11-19")   # last training day (fixed, do not change)
TEST_END = pd.Timestamp("2026-11-30")    # last test day
HOLIDAY_START = pd.Timestamp("2026-11-26")  # Thanksgiving 2026


def period(d):
    return "holiday (Nov 26-30)" if d >= HOLIDAY_START else "before holiday (Nov 20-25)"


def main():
    con = sqlite3.connect(DB)
    daily = daily_metrics(con)

    pred_rows, score_rows = [], []
    for role, grp in daily.groupby("role"):
        for metric in METRICS:
            series = grp[["date", metric]].rename(columns={metric: "value"}).dropna()
            train = series[series["date"] <= TRAIN_END]
            test = series[(series["date"] > TRAIN_END) & (series["date"] <= TEST_END)]
            if len(train) < 4 or test.empty:
                continue
            preds = {}
            for name, fn in MODELS.items():
                preds[name] = clip(metric, fn(train, list(test["date"]))[0])
                for d, actual, p in zip(test["date"], test["value"], preds[name]):
                    pred_rows.append({"role": role, "metric": metric, "model": name,
                                      "date": d.date().isoformat(), "period": period(d),
                                      "actual": round(float(actual), 2), "predicted": round(float(p), 2),
                                      "abs_error": round(abs(float(p) - float(actual)), 2)})
            plot(role, metric, train, test, preds)

    if not pred_rows:
        print(f"No test days yet (test starts {(TRAIN_END + pd.Timedelta(days=1)).date()}). "
              "Run src/run_pipeline.py first so the newest raw files are loaded.")
        return

    preds = pd.DataFrame(pred_rows)
    overall = (preds.groupby(["role", "metric", "model"])
               .agg(mae=("abs_error", "mean"), test_days=("date", "nunique")).reset_index())
    overall["period"] = "all test days"
    by_period = (preds.groupby(["role", "metric", "model", "period"])
                 .agg(mae=("abs_error", "mean"), test_days=("date", "nunique")).reset_index())
    scores = pd.concat([overall, by_period], ignore_index=True)
    scores["mae"] = scores["mae"].round(2)
    scores["train_days"] = scores["role"].map(
        daily[daily["date"] <= TRAIN_END].groupby("role")["date"].nunique())

    preds.to_sql("holdout_predictions", con, if_exists="replace", index=False)
    scores.to_sql("holdout_scores", con, if_exists="replace", index=False)
    con.commit()
    con.close()
    write_report(scores)
    print(f"Hold-out test: {preds['date'].nunique()} test day(s) scored -> {REPORT}")


def write_report(scores):
    allp = scores[scores["period"] == "all test days"]
    lines = ["# Hold-out test results", "",
             f"Train: collection days up to {TRAIN_END.date()}. "
             f"Test: {(TRAIN_END + pd.Timedelta(days=1)).date()} to {TEST_END.date()} "
             "(fixed split, models fitted once on train days). MAE = mean absolute error, lower is better.", "",
             "| Role | Metric | Best model | MAE | Worst model | MAE | Test days |",
             "|---|---|---|---:|---|---:|---:|"]
    for (role, metric), g in allp.groupby(["role", "metric"]):
        b, w = g.loc[g["mae"].idxmin()], g.loc[g["mae"].idxmax()]
        lines.append(f"| {role} | {metric} | {b.model} | {b.mae} | {w.model} | {w.mae} | {b.test_days} |")
    per = scores[scores["period"] != "all test days"]
    if per["period"].nunique() > 1:
        lines += ["", "## Seasonality check: error before vs. during the holiday", "",
                  "| Role | Metric | Model | MAE before Nov 26 | MAE Nov 26-30 |", "|---|---|---|---:|---:|"]
        wide = per.pivot_table(index=["role", "metric", "model"], columns="period", values="mae").reset_index()
        for _, r in wide.iterrows():
            lines.append(f"| {r.role} | {r.metric} | {r.model} | "
                         f"{r.get('before holiday (Nov 20-25)', float('nan'))} | "
                         f"{r.get('holiday (Nov 26-30)', float('nan'))} |")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(role, metric, train, test, preds):
    CHARTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(train["date"], train["value"], "o-", color="#9ca3af", lw=1.2, ms=3, label="Train (actual)")
    ax.plot(test["date"], test["value"], "o-", color="#1f2937", lw=1.8, ms=4, label="Test (actual)")
    colors = {"Linear regression": "#2563eb", "Holt exponential smoothing": "#d97706",
              "Naive (3-day mean)": "#059669"}
    for name, p in preds.items():
        ax.plot(test["date"], p, "--", color=colors[name], lw=1.8, label=name)
    ax.axvline(TRAIN_END + pd.Timedelta(hours=12), color="#6b7280", lw=1, ls=":")
    ax.axvspan(HOLIDAY_START - pd.Timedelta(hours=12), TEST_END + pd.Timedelta(hours=12),
               color="#f59e0b", alpha=0.08, label="Thanksgiving period")
    ax.set_title(f"{role}: {METRICS[metric]} — hold-out test", loc="left", fontsize=11, color="#1f2937")
    ax.legend(fontsize=7.5, frameon=False, loc="best")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / f"{role.lower().replace(' ', '-')}_{metric}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
