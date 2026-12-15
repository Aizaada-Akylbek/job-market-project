"""Interactive (Altair) versions of the paper's figures for the dashboard.

Every number is computed with the same code and settings as src/analysis_charts.py
(same weeks, Wilson intervals, logistic regressions, Benjamini-Hochberg, bootstrap seed,
lift formula, state and city rules), so the charts show exactly the paper's values.
Only the drawing is different: Altair (hover, zoom) instead of matplotlib images.
"""
import json
import re

import altair as alt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

import analysis_charts as ac
from style import SEQ, SERIES

SEQ_RANGE = ["#f4f8fd"] + SEQ
MISSING = "#f2f2f2"
TEXT2 = "#666666"
ROLE_SCALE = alt.Scale(domain=["Data Scientist", "Data Analyst"], range=SERIES[:2])
WT_SCALE = alt.Scale(domain=["Onsite", "Hybrid", "Remote"], range=SERIES[:3])
FOCUS = ["Python", "SQL", "Machine Learning", "LLM / GenAI", "Excel", "Power BI"]
SMALL_STATES = ["DC", "MD", "NJ", "DE"]


def seq_scale(vmax):
    return alt.Scale(domain=list(np.linspace(0, vmax, len(SEQ_RANGE))), range=SEQ_RANGE)


def title(text, sub=None):
    return alt.TitleParams(text, subtitle=sub or "", anchor="start", subtitleColor=TEXT2, fontSize=14)


# ------------------------------------------------------------------ data (same as analysis_charts.py)
def compute(j, sk):
    out = {}
    jw = j[j["first_seen"] >= ac.START].copy()
    weeks = sorted(jw["week_start"].unique())
    jw["t"] = (jw["first_seen"] - jw["first_seen"].min()).dt.days
    jw["ds"] = (jw["search_term"] == "Data Scientist").astype(int)

    # Figure 3: weekly skill share with Wilson interval + logistic trend test
    rows, verdicts = [], []
    for s in FOCUS:
        has = jw["job_id"].isin(sk.loc[sk["skill"] == s, "job_id"])
        for w in weeks:
            m = jw["week_start"] == w
            k, n = int(has[m].sum()), int(m.sum())
            lo, hi = ac.wilson(k, n)
            rows.append({"skill": s, "week": pd.Timestamp(w), "share": 100 * k / n, "lo": lo, "hi": hi, "n": n})
        jw["y"] = has.astype(int)
        fit = smf.logit("y ~ t + ds", jw).fit(disp=0)
        orr, pv = np.exp(fit.params["t"] * 30), fit.pvalues["t"]
        verdict = "flat (no significant trend)" if pv >= 0.05 else ("rising" if orr > 1 else "falling")
        verdicts.append({"skill": s, "text": f"{verdict}; odds x{orr:.2f}/30 days, p={pv:.2f}"})
    out["skills_weekly"] = pd.DataFrame(rows)
    out["skills_verdict"] = dict((v["skill"], v["text"]) for v in verdicts)

    # Table 6: all skills with >= 5% share, trend test, BH correction
    allrows = []
    for s, g in sk.groupby("skill"):
        has = jw["job_id"].isin(g["job_id"])
        if has.mean() < 0.05:
            continue
        jw["y"] = has.astype(int)
        fit = smf.logit("y ~ t + ds", jw).fit(disp=0)
        allrows.append({"skill": s, "share_%": round(100 * has.mean(), 1),
                        "share_DS_%": round(100 * has[jw.ds == 1].mean(), 1),
                        "share_DA_%": round(100 * has[jw.ds == 0].mean(), 1),
                        "odds_ratio_per_30d": round(np.exp(fit.params["t"] * 30), 2),
                        "p_value": round(fit.pvalues["t"], 3)})
    t = pd.DataFrame(allrows).sort_values("share_%", ascending=False)
    t["p_adj_BH"] = multipletests(t["p_value"], method="fdr_bh")[1].round(3)
    out["skill_trends"] = t

    # Figure 6: weekly median salary with 95% bootstrap interval (same seed as the paper)
    js = j[(j["first_seen"] >= ac.START) & j["salary_clean"].notna()]
    sweeks = sorted(js["week_start"].unique())
    rng = np.random.default_rng(7)
    sal = []
    for role in ["Data Scientist", "Data Analyst"]:
        for w in sweeks:
            v = js.loc[(js["week_start"] == w) & (js["search_term"] == role), "salary_clean"].values
            if len(v) < 5:
                continue
            boots = np.median(rng.choice(v, (3000, len(v))), axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            sal.append({"role": role, "week": pd.Timestamp(w), "median": np.median(v) / 1000,
                        "lo": lo / 1000, "hi": hi / 1000, "n": len(v)})
    out["salary_weekly"] = pd.DataFrame(sal)

    # Figure 7: weekly work-type share
    wt = pd.crosstab(jw["week_start"], jw["work_type"], normalize="index") * 100
    out["worktype_weekly"] = (wt[["onsite", "hybrid", "remote"]].rename(columns=str.capitalize)
                              .rename_axis("week").reset_index()
                              .melt("week", var_name="type", value_name="pct"))

    # Figure 4: top-20 skills x week
    top = sk[sk["job_id"].isin(jw["job_id"])]["skill"].value_counts().head(20).index
    hm = []
    for w in weeks:
        ids = jw.loc[jw["week_start"] == w, "job_id"]
        sub = sk[sk["job_id"].isin(ids)]["skill"].value_counts()
        for skill, v in (sub.reindex(top).fillna(0) / len(ids) * 100).items():
            hm.append({"skill": skill, "week": "wk of " + ac.week_label(pd.Timestamp(w)), "pct": v})
    out["heat_week"] = pd.DataFrame(hm)
    out["heat_week_order"] = list(top)
    out["heat_week_cols"] = ["wk of " + ac.week_label(pd.Timestamp(w)) for w in weeks]

    # Figure 5: co-occurrence lift of the top-15 skills
    top15 = list(top[:15])
    X = pd.crosstab(sk["job_id"], sk["skill"]).reindex(jw["job_id"]).fillna(0)[top15].astype(int)
    n = len(X)
    lift = pd.DataFrame(((X.T @ X).values / n) / np.outer(X.mean(), X.mean()), index=top15, columns=top15)
    lf = lift.rename_axis("a").reset_index().melt("a", var_name="b", value_name="lift")
    lf = lf[lf["a"] != lf["b"]].copy()
    lf["log2"] = np.log2(lf["lift"].astype(float)).clip(-2, 2)
    out["lift"] = lf
    out["lift_order"] = top15

    # Figure 1: distributions
    out["eda_salary"] = (j[["search_term", "salary_mid_year"]].dropna()
                         .assign(k=lambda d: d["salary_mid_year"] / 1000))
    sen_order = ["intern", "junior", "mid / not stated", "senior", "lead/principal"]
    sen = pd.crosstab(j["seniority"], j["search_term"]).reindex(sen_order).fillna(0)
    sen.index = ["Intern", "Junior", "Mid/NS", "Senior", "Lead"]
    out["eda_seniority"] = (sen[["Data Scientist", "Data Analyst"]].rename_axis("level").reset_index()
                            .melt("level", var_name="role", value_name="n"))
    miss = pd.Series({
        "Salary": j["salary_mid_year"].isna().mean(), "Degree": (j["min_degree"] == "not stated").mean(),
        "Years exp.": j["min_years_experience"].isna().mean(),
        "H-1B": (j["h1b_sponsorship"] == "not mentioned").mean(),
        "OPT/CPT": (j["opt_cpt_accepted"] == "not mentioned").mean(), "State": j["state"].isin(["Unknown"]).mean(),
        "Work type": j["work_type"].isna().mean()}) * 100
    out["eda_missing"] = miss.sort_values().rename("pct").rename_axis("field").reset_index()

    # Figures 9-11: location
    st = j[j["state"].str.len() == 2]
    top12 = st["state"].value_counts().head(12).index
    wbs = pd.crosstab(st[st["state"].isin(top12)]["state"], st["work_type"], normalize="index").loc[top12] * 100
    nst = st["state"].value_counts().loc[top12]
    lab = {s: f"{s}  (n={nst[s]})" for s in top12}
    wl = (wbs[["onsite", "hybrid", "remote"]].rename(columns=str.capitalize).rename_axis("state").reset_index()
          .melt("state", var_name="type", value_name="pct"))
    wl["label"] = wl["state"].map(lab)
    wl["ord"] = wl["type"].map({"Onsite": 0, "Hybrid": 1, "Remote": 2})
    out["worktype_state"] = wl
    out["worktype_state_order"] = [lab[s] for s in top12]

    g = st.groupby("state").agg(n=("job_id", "size"), flex=("work_type", lambda w: (w != "onsite").mean() * 100))
    out["flex"] = g[g["n"] >= 8]["flex"]
    out["cities"] = cities(j)
    out["cities_meta"] = dict(out["cities"].attrs)
    return out


def cities(j):
    """City bubbles: same matching rules and label placement as the paper (Figure 9)."""
    import geonamescache
    import geopandas as gpd
    gc = geonamescache.GeonamesCache()
    cdf = pd.DataFrame(gc.get_cities().values())
    cdf = cdf[cdf["countrycode"] == "US"].sort_values("population", ascending=False)
    lookup = {}
    for _, c in cdf.iterrows():
        lookup.setdefault((c["name"].lower(), c["admin1code"]), (c["longitude"], c["latitude"]))
    rx = re.compile(r"([A-Za-z .'\-]+),\s*([A-Z]{2})\b")
    rows = []
    for loc in j["location"].fillna(""):
        m = rx.findall(loc)
        if m:
            city, st = m[-1][0].strip(), m[-1][1]
            city = re.sub(r"^(remote in|hybrid work in|hybrid remote in|in)\s+", "", city, flags=re.I).strip()
            rows.append((city, st, lookup.get((city.lower(), st))))
    found = pd.DataFrame(rows, columns=["city", "state", "xy"])
    found = found[found["xy"].notna()]
    agg = found.groupby(["city", "state"]).agg(n=("xy", "size"), xy=("xy", "first")).reset_index()
    agg["lon"] = [p[0] for p in agg.xy]
    agg["lat"] = [p[1] for p in agg.xy]
    pts = gpd.GeoDataFrame(agg, geometry=gpd.points_from_xy(agg.lon, agg.lat), crs="EPSG:4326").to_crs("EPSG:5070")
    pts = pts[~pts["state"].isin(["AK", "HI", "PR"])].sort_values("n", ascending=False)
    placed, label = [], []
    for _, r in pts.iterrows():
        x, y = r.geometry.x, r.geometry.y
        ok = len(placed) < 8 and not any(np.hypot(x - a, y - b) < 250000 for a, b in placed)
        if ok:
            placed.append((x, y))
        label.append(ok)
    pts["label"] = label
    res = pd.DataFrame(pts.drop(columns=["geometry", "xy"]))
    res.attrs["n_matched"] = len(found)
    res.attrs["n_cities"] = len(agg)
    return res


def state_geo():
    """Lower-48 state shapes and label points, as in the paper's maps.

    Shapes come from external/us-states.json (repaired and rewound for the browser map renderer);
    label points are the same representative points the paper uses."""
    s = ac.load_states()
    s = s[~s["code"].isin(["AK", "HI", "PR"])]
    name2code = dict(zip(s["name"], s["code"]))
    raw = json.loads((ac.ROOT / "external" / "us-states.json").read_text(encoding="utf-8"))
    from shapely.geometry import MultiPolygon, Polygon, mapping, shape
    from shapely.geometry.polygon import orient
    from shapely.validation import make_valid

    def polys(g):
        if isinstance(g, Polygon):
            return [g]
        return [p for x in getattr(g, "geoms", []) for p in polys(x)]

    def rewind(geom):
        # The browser map renderer needs every outer ring clockwise. Virginia's shape in the file is
        # invalid (self-touching) and draws inverted, so shapes are repaired first, then rewound.
        ps = [orient(p, sign=-1.0) for p in polys(make_valid(shape(geom))) if p.area > 0]
        return mapping(ps[0] if len(ps) == 1 else MultiPolygon(ps))

    feats = []
    for f in raw["features"]:
        code = name2code.get(f["properties"]["name"])
        if code:
            feats.append({"type": "Feature", "geometry": rewind(f["geometry"]),
                          "properties": {"name": f["properties"]["name"], "code": code}})
    pts = s.copy()
    pts["geometry"] = s.geometry.representative_point()
    pts = pts.to_crs("EPSG:4326")
    labels = pd.DataFrame({"code": pts["code"].values, "lon": pts.geometry.x.values, "lat": pts.geometry.y.values})
    return {"type": "FeatureCollection", "features": feats}, labels


# ------------------------------------------------------------------ charts
def choropleth(geo, labels, values, vmax, legend, tip_fmt, label_rule, label_fmt, dark_above, height=430):
    vals = values.rename("v").rename_axis("code").reset_index()
    feats = alt.Data(values=geo["features"])
    base = alt.Chart(feats).mark_geoshape(fill=MISSING, stroke="white", strokeWidth=0.7)
    fill = (alt.Chart(feats).mark_geoshape(stroke="white", strokeWidth=0.7)
            .transform_lookup(lookup="properties.code", from_=alt.LookupData(vals, "code", ["v"]))
            .transform_filter("isValid(datum.v)")
            .encode(color=alt.Color("v:Q", scale=seq_scale(vmax), title=legend),
                    tooltip=[alt.Tooltip("properties.name:N", title="State"),
                             alt.Tooltip("v:Q", title=legend, format=tip_fmt)]))
    lab = labels.merge(vals, on="code")
    lab = lab[label_rule(lab)].copy()
    lab["text"] = [f"{c}\n{label_fmt(v)}" for c, v in zip(lab["code"], lab["v"])]
    text = (alt.Chart(lab).mark_text(fontSize=10, lineBreak="\n")
            .encode(longitude="lon:Q", latitude="lat:Q", text="text:N",
                    color=alt.condition(f"datum.v > {dark_above}", alt.value("white"), alt.value("#191919"))))
    return alt.layer(base, fill, text).project(type="albersUsa").properties(height=height)


def fig_state_map(geo, labels, jobs, who):
    cnt = jobs[jobs["state"].str.len() == 2]["state"].value_counts()
    other = int(jobs["state"].isin(["Remote/Unknown", "Unknown"]).sum())
    ch = choropleth(geo, labels, cnt, cnt.max(), "Unique postings", ",.0f",
                    lambda d: (d["v"] >= 15) & ~d["code"].isin(SMALL_STATES), lambda v: f"{int(v)}", 50)
    return ch.properties(title=title("Where the jobs are: postings by state",
                                     f"{len(jobs)} unique {who} postings, Oct 23 - Dec 2, 2026; "
                                     f"{other} remote / no-state postings not mapped"))


def fig_flex_map(geo, labels, flex):
    ch = choropleth(geo, labels, flex, 70, "% remote or hybrid", ".0f",
                    lambda d: ~d["code"].isin(SMALL_STATES), lambda v: f"{v:.0f}%", 45)
    return ch.properties(title=title("Flexibility by location: share of postings that are remote or hybrid",
                                     "States with at least 8 postings; grey = fewer than 8 (not enough data)"))


def fig_cities(geo, c, n_jobs, meta=None):
    meta = meta or c.attrs
    feats = alt.Data(values=geo["features"])
    base = alt.Chart(feats).mark_geoshape(fill=MISSING, stroke="white", strokeWidth=0.8)
    pts = (alt.Chart(c).mark_circle(color=SERIES[0], opacity=0.55, stroke="white", strokeWidth=0.8)
           .encode(longitude="lon:Q", latitude="lat:Q",
                   size=alt.Size("n:Q", scale=alt.Scale(range=[15, 1100], zero=True), title="Postings"),
                   tooltip=["city", "state", alt.Tooltip("n:Q", title="Postings")]))
    lab = c[c["label"]].assign(text=lambda d: d["city"] + ", " + d["state"] + " (" + d["n"].astype(str) + ")")
    text = (alt.Chart(lab).mark_text(dy=-14, fontSize=10, color="#191919")
            .encode(longitude="lon:Q", latitude="lat:Q", text="text:N"))
    sub = (f"{meta.get('n_matched', int(c['n'].sum()))} of {n_jobs} postings matched to a city "
           f"({meta.get('n_cities', len(c))} cities); labels = largest hub in each area")
    return (alt.layer(base, pts, text).project(type="albersUsa")
            .properties(height=430, title=title("Hiring hubs: postings by city", sub)))


def fig_skills(d, verdicts):
    charts = []
    for s in FOCUS:
        p = d[d["skill"] == s]
        x = alt.X("week:T", title=None, axis=alt.Axis(format="%b %d", values=list(p["week"])))
        band = alt.Chart(p).mark_area(opacity=0.15, color=SERIES[0]).encode(x=x, y="lo:Q", y2="hi:Q")
        line = alt.Chart(p).mark_line(point=True, color=SERIES[0]).encode(
            x=x, y=alt.Y("share:Q", title="% of new postings", scale=alt.Scale(domain=[0, 90])),
            tooltip=[alt.Tooltip("week:T", format="%b %d"), alt.Tooltip("share:Q", format=".1f", title="Share %"),
                     alt.Tooltip("lo:Q", format=".1f", title="95% low"),
                     alt.Tooltip("hi:Q", format=".1f", title="95% high"), "n"])
        charts.append(alt.layer(band, line).properties(
            width=230, height=170, title=alt.TitleParams(s, subtitle=verdicts[s], subtitleColor=TEXT2,
                                                         subtitleFontSize=10, anchor="start")))
    return alt.concat(*charts, columns=3).properties(title=title(
        "Skill demand by week: stable over six weeks, no short-term trend",
        "Share of new postings mentioning each skill, both roles; band = 95% Wilson interval; "
        "trend = logistic regression on day, controlling for role"))


def fig_heat_week(d, order, cols):
    base = alt.Chart(d).encode(x=alt.X("week:O", sort=cols, title=None, axis=alt.Axis(labelAngle=0)),
                               y=alt.Y("skill:N", sort=order, title=None))
    rect = base.mark_rect().encode(color=alt.Color("pct:Q", scale=seq_scale(70), title="% of new postings"),
                                   tooltip=["skill", "week", alt.Tooltip("pct:Q", format=".1f", title="%")])
    txt = base.mark_text(fontSize=10).encode(
        text=alt.Text("pct:Q", format=".0f"),
        color=alt.condition("datum.pct > 40", alt.value("white"), alt.value("#191919")))
    return (rect + txt).properties(height=520, title=title("Heat map: top-20 skills by week",
                                                         "Rows keep their rank every week = a stable skill mix"))


def fig_lift(d, order):
    rect = alt.Chart(d).mark_rect().encode(
        x=alt.X("b:N", sort=order, title=None, axis=alt.Axis(labelAngle=-60)),
        y=alt.Y("a:N", sort=order, title=None),
        color=alt.Color("log2:Q", title="Lift (log2: -2 = 1/4x, 0 = random, 2 = 4x)",
                        scale=alt.Scale(scheme="redblue", reverse=True, domain=[-2, 2])),
        tooltip=[alt.Tooltip("a:N", title="Skill"), alt.Tooltip("b:N", title="with"),
                 alt.Tooltip("lift:Q", format=".2f", title="Lift")])
    return rect.properties(height=480, title=title(
        "Heat map: which skills are asked for together",
        "Red = appear together more than by chance (a 'skill bundle'); blue = rarely together"))


def fig_salary(d):
    x = alt.X("week:T", title=None, axis=alt.Axis(format="%b %d", values=sorted(d["week"].unique())))
    color = alt.Color("role:N", scale=ROLE_SCALE, title=None)
    band = alt.Chart(d).mark_area(opacity=0.13).encode(x=x, y="lo:Q", y2="hi:Q", color=color)
    line = alt.Chart(d).mark_line(point=True).encode(
        x=x, y=alt.Y("median:Q", title="Median salary ($ thousand / yr)"), color=color,
        tooltip=["role", alt.Tooltip("week:T", format="%b %d"), alt.Tooltip("median:Q", format=",.1f"),
                 alt.Tooltip("lo:Q", format=",.1f", title="95% low"), alt.Tooltip("hi:Q", format=",.1f", title="95% high"),
                 "n"])
    return alt.layer(band, line).properties(height=330, title=title(
        "Salary by week: the gap between roles is stable, weekly medians are noisy",
        "Median yearly salary midpoint of new postings with pay listed (outliers removed); "
        "band = 95% bootstrap interval"))


def fig_worktype(d):
    return alt.Chart(d).mark_line(point=True).encode(
        x=alt.X("week:T", title=None, axis=alt.Axis(format="%b %d", values=sorted(d["week"].unique()))),
        y=alt.Y("pct:Q", title="% of new postings", scale=alt.Scale(domain=[0, 85])),
        color=alt.Color("type:N", scale=WT_SCALE, title=None),
        tooltip=["type", alt.Tooltip("week:T", format="%b %d"), alt.Tooltip("pct:Q", format=".1f")]
    ).properties(height=300, title=title("Work arrangement by week: about 2 in 3 postings are fully onsite",
                                         "Share of new postings by work type, both roles"))


def fig_worktype_state(d, order):
    base = alt.Chart(d).encode(
        y=alt.Y("label:N", sort=order, title=None),
        x=alt.X("pct:Q", stack="zero", title="% of postings in the state", scale=alt.Scale(domain=[0, 100])),
        order=alt.Order("ord:Q"))
    bars = base.mark_bar(stroke="white", strokeWidth=2).encode(
        color=alt.Color("type:N", scale=WT_SCALE, title=None, legend=alt.Legend(orient="top")),
        tooltip=["state", "type", alt.Tooltip("pct:Q", format=".1f")])
    txt = (base.transform_filter("datum.pct >= 9").mark_text(dx=-16, fontSize=10)
           .encode(text=alt.Text("pct:Q", format=".0f"),
                   color=alt.condition("datum.type == 'Remote'", alt.value("#191919"), alt.value("white"))))
    return (bars + txt).properties(height=420, title=title("Onsite vs. hybrid vs. remote, by state (top 12 states)"))


def fig_eda(sal, sen, miss):
    color = alt.Color("search_term:N", scale=ROLE_SCALE, title=None, legend=alt.Legend(orient="top"))
    h = alt.Chart(sal).mark_bar(opacity=0.6).encode(
        x=alt.X("k:Q", bin=alt.Bin(extent=[0, 420], step=15), title="Salary midpoint ($ thousand / yr)"),
        y=alt.Y("count():Q", stack=None, title="Postings"), color=color,
        tooltip=["search_term", alt.Tooltip("count():Q", title="Postings")]
    ).properties(width=300, height=230, title="Salary distribution")
    s = alt.Chart(sen).mark_bar().encode(
        x=alt.X("level:N", sort=["Intern", "Junior", "Mid/NS", "Senior", "Lead"], title=None,
                axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("role:N", sort=["Data Scientist", "Data Analyst"]),
        y=alt.Y("n:Q", title=None), color=alt.Color("role:N", scale=ROLE_SCALE, title=None),
        tooltip=["level", "role", "n"]).properties(width=300, height=230, title="Seniority (from title)")
    mb = alt.Chart(miss).encode(y=alt.Y("field:N", sort=list(miss["field"])[::-1], title=None))
    m = (mb.mark_bar(color=SERIES[0]).encode(x=alt.X("pct:Q", title=None, scale=alt.Scale(domain=[0, 110])),
                                              tooltip=["field", alt.Tooltip("pct:Q", format=".1f")])
         + mb.mark_text(align="left", dx=3, fontSize=10).encode(x="pct:Q", text=alt.Text("pct:Q", format=".0f")))
    m = m.properties(width=300, height=230, title="Missing / not stated (%)")
    return alt.hconcat(h, s, m).resolve_scale(color="independent")
