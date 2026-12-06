"""Rule-based enrichment of job descriptions: skills, seniority, degree, years of experience.

This is the keyword baseline. An LLM-based extractor will be compared against it
(and both against hand labels) in the evaluation step.
"""
import re

# skill name -> regex patterns (word-boundary, case-insensitive)
SKILLS = {
    # languages
    "Python": [r"\bpython\b"],
    "SQL": [r"\bsql\b", r"\bpostgres(ql)?\b", r"\bmysql\b", r"\bt-sql\b"],
    "R": [r"\bR\b(?![&/-])"],
    "Java": [r"\bjava\b"],
    "Scala": [r"\bscala\b"],
    "C++": [r"c\+\+"],
    "SAS": [r"\bsas\b"],
    # ML / stats
    "Machine Learning": [r"machine[- ]learning", r"\bML\b"],
    "Deep Learning": [r"deep[- ]learning", r"neural network"],
    "Statistics": [r"\bstatistic(s|al)\b"],
    "NLP": [r"\bnlp\b", r"natural language processing"],
    "LLM / GenAI": [r"\bllms?\b", r"generative ai", r"\bgenai\b", r"large language model", r"foundation model", r"\bagentic\b", r"ai agents?"],
    "Forecasting": [r"\bforecast(ing|s)?\b", r"time[- ]series"],
    "Optimization": [r"\boptimi[sz]ation\b"],
    "A/B Testing": [r"a/b test", r"experiment(al)? design", r"hypothesis test"],
    "Causal Inference": [r"causal (inference|measurement|methods)"],
    # libraries
    "scikit-learn": [r"scikit[- ]learn", r"\bsklearn\b"],
    "PyTorch": [r"\bpytorch\b"],
    "TensorFlow": [r"\btensorflow\b"],
    "XGBoost": [r"\bxgboost\b"],
    "Pandas": [r"\bpandas\b"],
    # data platforms
    "Spark": [r"\bspark\b", r"\bpyspark\b"],
    "Databricks": [r"\bdatabricks\b"],
    "Snowflake": [r"\bsnowflake\b"],
    "Hadoop": [r"\bhadoop\b"],
    "dbt": [r"\bdbt\b"],
    "Airflow": [r"\bairflow\b"],
    # cloud
    "AWS": [r"\baws\b", r"amazon web services", r"\bsagemaker\b"],
    "Azure": [r"\bazure\b"],
    "GCP": [r"\bgcp\b", r"google cloud", r"\bbigquery\b"],
    # BI
    "Tableau": [r"\btableau\b"],
    "Power BI": [r"power ?bi\b"],
    "Excel": [r"\bexcel\b"],
    "Looker": [r"\blooker\b"],
    # engineering
    "Git": [r"\bgit\b", r"\bgithub\b"],
    "Docker": [r"\bdocker\b", r"\bkubernetes\b"],
    "MLOps": [r"\bmlops\b", r"model (deployment|monitoring)", r"production (models?|ml)"],
}
_COMPILED = {
    k: [re.compile(p) if k == "R" else re.compile(p, re.IGNORECASE) for p in v]
    for k, v in SKILLS.items()
}

SKILL_GROUPS = {
    "Languages": ["Python", "SQL", "R", "Java", "Scala", "C++", "SAS"],
    "ML & Stats": ["Machine Learning", "Deep Learning", "Statistics", "NLP", "LLM / GenAI",
                   "Forecasting", "Optimization", "A/B Testing", "Causal Inference"],
    "Libraries": ["scikit-learn", "PyTorch", "TensorFlow", "XGBoost", "Pandas"],
    "Data platforms": ["Spark", "Databricks", "Snowflake", "Hadoop", "dbt", "Airflow"],
    "Cloud": ["AWS", "Azure", "GCP"],
    "BI tools": ["Tableau", "Power BI", "Excel", "Looker"],
    "Engineering": ["Git", "Docker", "MLOps"],
}


def extract_skills(text):
    text = text or ""
    return sorted(s for s, pats in _COMPILED.items() if any(p.search(text) for p in pats))


def seniority(title):
    t = (title or "").lower()
    if re.search(r"\b(intern|internship)\b", t):
        return "intern"
    if re.search(r"\b(principal|staff|stf|director|head|vp|manager|lead|sme)\b", t):
        return "lead/principal"
    if re.search(r"\b(senior|sr\.?|iii|expert)(?=\W|$)", t):
        return "senior"
    if re.search(r"\b(junior|jr\.?|entry|associate)(?=\W|$)", t) or re.search(r"\b(i)\b\s*$", t):
        return "junior"
    return "mid / not stated"


_DEGREE = [
    ("PhD", re.compile(r"\b(ph\.?d|doctorate|doctoral)\b", re.I)),
    ("Master's", re.compile(r"\b(master'?s|m\.?s\.?|msc|m\.sc|advanced degree|graduate degree)\b", re.I)),
    ("Bachelor's", re.compile(r"\b(bachelor'?s|b\.?s\.?|ba/bs|bs/ba|undergraduate degree|4-year degree)\b", re.I)),
]


def degrees_mentioned(text):
    return [name for name, pat in _DEGREE if pat.search(text or "")]


def min_degree(text):
    found = degrees_mentioned(text)
    for name in ("Bachelor's", "Master's", "PhD"):
        if name in found:
            return name
    return "not stated"


_YEARS = re.compile(r"(\d{1,2})\s*\+?\s*(?:(?:-|–|to)\s*\d{1,2}\s*\+?\s*)?years?\b", re.I)


def min_years(text):
    """First 'N years ... experience' requirement in the description (lower bound of a range)."""
    text = text or ""
    for m in _YEARS.finditer(text):
        after = text[m.end(): m.end() + 45].lower()
        if "experience" in after:
            n = int(m.group(1))
            if 0 < n <= 20:
                return n
    return None
