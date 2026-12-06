"""Run the whole pipeline in order: validate -> load -> clean -> forecast -> weekly summaries.

Usage:  python src/run_pipeline.py            (full run, about 10-20 seconds)
        python src/run_pipeline.py --quick    (only what the dashboard needs: load, clean, forecast)

The dashboard (src/dashboard.py) calls run(quick=True) by itself whenever a new file appears in raw/,
so after the daily AI agent saves its files, the dashboard is up to date without doing anything.
"""
import argparse
import contextlib
import io
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

import clean  # noqa: E402
import forecast  # noqa: E402
import load_db  # noqa: E402

DB = ROOT / "data" / "jobs.db"
RAW = ROOT / "raw"


def newest_raw_mtime():
    files = list(RAW.glob("*.json"))
    return max((f.stat().st_mtime for f in files), default=0)


def needs_update():
    """True if a raw file is newer than the database (or there is no database yet)."""
    return not DB.exists() or newest_raw_mtime() > DB.stat().st_mtime


def run(quick=False, verbose=True):
    steps = [("Load raw files into SQLite", load_db.main),
             ("Clean data + quality counts", clean.main),
             ("Time series + 7-day forecast", forecast.main)]
    log = []
    for name, fn in steps:
        t = time.time()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn()
        log.append(f"[{time.time() - t:4.1f}s] {name}")
        if verbose:
            print(log[-1])
            print("      " + buf.getvalue().strip().replace("\n", "\n      "))
    if not quick:
        for script, args in (("validate.py", ["--csv"]), ("weekly_summary.py", []),
                             ("weekly_report.py", []), ("weekly_report.py", ["--role", "Data Analyst"])):
            r = subprocess.run([sys.executable, str(SRC / script), *args], cwd=ROOT,
                               capture_output=True, text=True)
            status = "ok" if r.returncode == 0 else f"exit {r.returncode}"
            log.append(f"[ {status} ] {script} {' '.join(args)}")
            if verbose:
                print(log[-1])
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="only load, clean and forecast")
    run(quick=p.parse_args().quick)
