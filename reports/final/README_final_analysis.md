# Final analysis (added 2026-12-02, updated 2026-12-04)

All analysis uses only the project's own Indeed collection (Oct 23 - Dec 2, 2026, data/jobs.db).
No outside job-postings data is used.

New scripts (existing scripts are unchanged). Run after `python src/run_pipeline.py`:

    pip install geopandas geonamescache
    python src/analysis_charts.py      # time series, heat maps, maps, EDA stats, skill trend tests
    python src/holdout_final.py        # fixed 12-day hold-out (train <= Nov 19, test Nov 20 - Dec 2), holiday tests
    python src/flowchart.py            # pipeline figure

Inputs: data/jobs.db; external/us-states.json (state boundary shapes for drawing the maps only, no job data).
Outputs: reports/final/*.csv (all numbers in the paper) and reports/final/charts/*.png (all figures).
src/style.py holds the shared chart style.
