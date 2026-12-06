"""Three search recipes over the same catalogue, with hard constraints first."""
from collections import Counter
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("city", "work_mode", "language", "level")
METHODS = ("keyword", "concept", "hybrid")
STOP = set("a an and are as at be build building by can for from help i in into is it job jobs like models of on or our see seeking team teams that the their them to want where with work working you your".split())
# Fixed engineering prior. This is phrase expansion, not a learned embedding.
CONCEPTS = {
    "ranking": ("search", "retrieval", "reranking", "recommend", "recommendations", "ordering", "recommender", "matching", "ndcg"),
    "reporting": ("reporting", "dashboard", "dashboards", "power bi", "business intelligence", "kpi", "metrics"),
    "automation": ("automation", "automate", "repetitive", "approvals", "low-code", "back office", "power automate"),
    "deployment": ("deployment", "deploy", "production", "response times", "latency", "inference", "monitor"),
    "experiment": ("experiment", "experiments", "a/b", "funnel", "drop off", "cohort", "cohorts"),
    "integration": ("apis", "api", "integrations", "integration", "connect", "erp"),
    "vision": ("segmentation", "computer vision", "visual inspection", "imaging", "vision transformers"),
    "pipelines": ("etl", "ingestion", "warehouse", "dbt", "dimensional models", "pipelines", "data quality"),
    "grounding": ("rag", "grounding", "citations", "knowledge assistant"),
    "customer": ("customer", "customers", "client", "clients", "stakeholders"),
    "testing": ("test", "tests", "testing", "qa", "regression", "defects"),
}
PHRASES = {
    c: tuple(re.compile(r"(?<!\w)" + re.escape(p) + r"(?!\w)") for p in variants)
    for c, variants in CONCEPTS.items()
}


def tokens(text):
    return [t for t in re.findall(r"[^\W_]+", text.casefold()) if t not in STOP and len(t) > 1]


def concepts(text):
    text = text.casefold()
    return {c for c, patterns in PHRASES.items() if any(p.search(text) for p in patterns)}


@dataclass(frozen=True)
class Job:
    id: str
    title: str
    city: str
    work_mode: str
    language: str
    level: str
    description: str


@dataclass(frozen=True)
class Hit:
    job: Job
    score: float
    terms: tuple[str, ...]
    concepts: tuple[str, ...]


def load_jobs(path=ROOT / "data/jobs.csv"):
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not set(Job.__annotations__) <= set(reader.fieldnames or []):
            raise ValueError("CSV missing required headers")
        jobs = [Job(**{k: (row[k] or "").strip() for k in Job.__annotations__}) for row in reader]
    if not jobs or any(not all(vars(j).values()) for j in jobs):
        raise ValueError("Catalogue must have complete, non-empty rows")
    if len({j.id for j in jobs}) != len(jobs):
        raise ValueError("Duplicate job ID")
    return jobs


class SearchIndex:
    def __init__(self, jobs):
        self.jobs = tuple(jobs)
        self.words = {j.id: Counter(tokens((j.title + " ") * 2 + j.description)) for j in self.jobs}
        self.concepts = {j.id: concepts(j.title + " " + j.description) for j in self.jobs}
        self.length = {key: sum(tf.values()) for key, tf in self.words.items()}
        self.mean_len = max(1, sum(self.length.values()) / max(1, len(self.jobs)))
        self.df = Counter(t for tf in self.words.values() for t in tf)
        self.cdf = Counter(c for cs in self.concepts.values() for c in cs)

    def idf(self, df):
        return math.log1p((len(self.jobs) - df + 0.5) / (df + 0.5))

    def search(self, query, method="hybrid", k=5, **filters):
        if method not in METHODS or not 1 <= k <= 50 or set(filters) - set(FIELDS):
            raise ValueError("Unknown method/filter or result limit outside 1–50")
        qt, qc = set(tokens(query)), concepts(query)
        hits = {}
        scores = {"keyword": {}, "concept": {}}
        for j in self.jobs:
            if any(value and getattr(j, key).casefold() != value.strip().casefold()
                   for key, value in filters.items()):
                continue
            word, concept = self.words[j.id], self.concepts[j.id]
            terms, cs = tuple(sorted(qt & word.keys())), tuple(sorted(qc & concept))
            norm = 1.2 * (0.25 + 0.75 * self.length[j.id] / self.mean_len)
            if terms:
                scores["keyword"][j.id] = sum(
                    self.idf(self.df[t]) * 2.2 * word[t] / (word[t] + norm) for t in terms
                )
            if cs:
                overlap = sum(self.idf(self.cdf[c]) for c in cs)
                # Penalize overly broad documents without removing partial matches.
                scores["concept"][j.id] = overlap / math.sqrt(len(qc) * len(concept))
            hits[j.id] = (j, terms, cs)
        if method == "hybrid":
            combined = Counter()
            for recipe, weight in (("keyword", 1.0), ("concept", 0.85)):
                for rank, (key, _) in enumerate(_rank(scores[recipe])[:30], 1):
                    combined[key] += weight / (12 + rank)
        else:
            combined = scores[method]
        return [Hit(hits[key][0], score, hits[key][1], hits[key][2])
                for key, score in _rank(combined)[:k]]


def _rank(scores):
    return sorted(scores.items(), key=lambda entry: (-entry[1], entry[0]))
