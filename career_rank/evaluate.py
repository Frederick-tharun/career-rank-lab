"""Repeatable ranking benchmark with per-query outputs and paired uncertainty."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

from .search import FIELDS, METHODS, ROOT, SearchIndex, load_jobs


def dcg(grades):
    return sum((2 ** g - 1) / math.log2(rank + 2) for rank, g in enumerate(grades))


def metrics(results, grade, k=5):
    actual = [grade.get(key, 0) for key in results[:k]]
    if not grade:
        return {"abstained": not results}
    ideal = dcg(sorted(grade.values(), reverse=True)[:k])
    if not ideal:
        raise ValueError("Answerable queries must have a positive relevance grade")
    first = next((1 / (n + 1) for n, value in enumerate(actual) if value > 0), 0.0)
    relevant = sum(value > 0 for value in actual)
    return {
        "ndcg": dcg(actual) / ideal,
        "precision": relevant / k,
        "recall": relevant / sum(g > 0 for g in grade.values()),
        "rr": first,
    }


def percentile(values, p):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * p) - 1)]


def paired_interval(deltas, draws=3000):
    if not deltas:
        return None
    rng = random.Random(26)
    samples = [mean(rng.choices(deltas, k=len(deltas))) for _ in range(draws)]
    return [mean(deltas), percentile(samples, .025), percentile(samples, .975)]


def evaluate(index, queries, k=5, repetitions=30, methods=METHODS):
    if not queries or repetitions < 1:
        raise ValueError("Provide evaluation queries and at least one timing repetition")
    all_methods = {}
    for method in methods:
        rows, timings = [], []
        for example in queries:
            params = {name: example[name] for name in FIELDS if example.get(name)}
            ids = [r.job.id for r in index.search(example["query"], method, k, **params)]
            for _ in range(repetitions):
                start = perf_counter()
                index.search(example["query"], method, k, **params)
                timings.append(1000 * (perf_counter() - start))
            rows.append({"id": example["id"], "slice": example["slice"],
                         "results": ids, **metrics(ids, example["grade"], k)})
        scored = [r for r in rows if "ndcg" in r]
        empty = [r for r in rows if "abstained" in r]
        slices = defaultdict(list)
        for row in scored:
            slices[row["slice"]].append(row["ndcg"])
        all_methods[method] = {
            "macro": {m: mean(r[m] for r in scored) for m in ("ndcg", "precision", "recall", "rr")} if scored else {},
            "by_slice": {s: {"queries": len(v), "ndcg": mean(v)} for s, v in sorted(slices.items())},
            "abstention": {"correct": sum(r["abstained"] for r in empty), "total": len(empty)},
            "latency_ms": {f"p{p}": percentile(timings, p / 100) for p in (50, 95, 99)},
            "per_query": rows,
        }
    base = {r["id"]: r for r in all_methods["keyword"]["per_query"] if "ndcg" in r}
    model = {r["id"]: r for r in all_methods["hybrid"]["per_query"] if "ndcg" in r}
    diffs = [(q, model[q]["ndcg"] - base[q]["ndcg"]) for q in base]
    return {"k": k, "query_count": len(queries), "timings_per_query": repetitions,
            "methods": all_methods,
            "hybrid_minus_keyword_ndcg_mean_ci95": paired_interval([v for _, v in diffs]),
            "hybrid_regressions": [{"id": q, "delta": v} for q, v in diffs if v < -1e-10],
            "pairwise_by_query_ndcg": {
                "hybrid_wins": sum(v > 1e-10 for _, v in diffs),
                "ties": sum(abs(v) <= 1e-10 for _, v in diffs),
                "keyword_wins": sum(v < -1e-10 for _, v in diffs),
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--k", type=int, default=5, choices=range(1, 21), metavar="1–20")
    args = parser.parse_args()
    jobs = load_jobs()
    examples = json.loads((ROOT / "data/queries.json").read_text(encoding="utf-8"))
    report = {"split": args.split, **evaluate(SearchIndex(jobs),
              [x for x in examples if x["split"] == args.split], args.k)}
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(f"{args.split} | {report['query_count']} queries | k={args.k}")
    for method, result in report["methods"].items():
        m = result["macro"]
        a = result["abstention"]
        print(f"{method:8} nDCG={m['ndcg']:.3f} P={m['precision']:.3f} "
              f"R={m['recall']:.3f} MRR={m['rr']:.3f} "
              f"no-match={a['correct']}/{a['total']} p95={result['latency_ms']['p95']:.3f} ms")
    print("Paired hybrid − keyword:", report["hybrid_minus_keyword_ndcg_mean_ci95"])
    print("Pairwise:", report["pairwise_by_query_ndcg"])
    print("Regressions:", ", ".join(r["id"] for r in report["hybrid_regressions"]) or "none")


if __name__ == "__main__":
    main()
