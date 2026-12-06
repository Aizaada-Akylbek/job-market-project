"""Pipeline flow chart for the Methodology chapter."""
from pathlib import Path
import matplotlib.patches as mp
import style
from style import plt, SERIES, TEXT2

OUT = Path(__file__).resolve().parent.parent / "reports" / "final" / "charts"
steps = [
    ("1. Collect", "AI browser agent (Claude)\nIndeed, posted last 24 h\n2 searches x 15 jobs/day", SERIES[0]),
    ("2. Validate", "JSON schema +\nvalue checks\nvalidate.py", SERIES[0]),
    ("3. Store", "SQLite jobs.db\n4 tables\nload_db.py", SERIES[0]),
    ("4. Clean & enrich", "dedupe, reposts, salary\noutliers, 37 skills\nclean.py, enrich.py", SERIES[0]),
    ("5. Analyze", "time series, heat maps,\nmaps, holiday tests\nanalysis_charts.py", SERIES[2]),
    ("6. Forecast & test", "7 models, fixed 12-day\nhold-out on own data\nholdout_final.py", SERIES[2]),
    ("7. Report", "dashboard (Streamlit)\n+ this paper", SERIES[2]),
]
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.set_xlim(0, 4)
ax.set_ylim(0, 4.4)
ax.axis("off")
pos = [(0, 2.4), (1, 2.4), (2, 2.4), (3, 2.4), (0, 0.4), (1, 0.4), (2, 0.4)]
for i, ((h, b, c), (x0, y0)) in enumerate(zip(steps, pos)):
    x = x0 + 0.06
    ax.add_patch(mp.FancyBboxPatch((x, y0), 0.82, 1.45, boxstyle="round,pad=0.02,rounding_size=0.05",
                                   fc="white", ec=c, lw=1.8))
    ax.text(x + 0.41, y0 + 1.18, h, ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax.text(x + 0.41, y0 + 0.55, b, ha="center", va="center", fontsize=7.6, color=TEXT2, linespacing=1.4)
for i in range(6):
    (xa, ya), (xb, yb) = pos[i], pos[i + 1]
    if ya == yb:
        ax.annotate("", (xb + 0.06, ya + 0.72), (xa + 0.9, ya + 0.72),
                    arrowprops=dict(arrowstyle="-|>", color="#777", lw=1.3))
    else:
        ax.plot([xa + 0.47, xa + 0.47, xb + 0.47], [ya, 2.12, 2.12], color="#777", lw=1.3)
        ax.annotate("", (xb + 0.47, yb + 1.47), (xb + 0.47, 2.12),
                    arrowprops=dict(arrowstyle="-|>", color="#777", lw=1.3))
ax.text(0.06, 4.15, "Blue = data engineering   ·   Green = data science", fontsize=9, color=TEXT2)
fig.savefig(OUT / "flowchart.png")
