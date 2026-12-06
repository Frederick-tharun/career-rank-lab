"""Evaluate learned search and compare FAISS HNSW against exact recall."""
import argparse
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import faiss
import numpy as np

from . import catalog
from .evaluate import evaluate, percentile
from .search import ROOT, load_jobs
from .vector import Embedder, ProductRanker, MODEL


def scale_probe(n=50000,d=256,q=64):
    """ANN recall against the exact oracle on seeded generated vectors; not listing relevance."""
    rng = np.random.default_rng(20261206)
    docs = rng.standard_normal((n,d),dtype=np.float32)
    queries = rng.standard_normal((q,d),dtype=np.float32)
    faiss.normalize_L2(docs)
    faiss.normalize_L2(queries)
    exact = faiss.IndexFlatIP(d)
    ann = faiss.IndexHNSWFlat(d,24,faiss.METRIC_INNER_PRODUCT)
    ann.hnsw.efConstruction = 80
    ann.hnsw.efSearch = 64
    report, matches = {}, {}
    for key,index in (("exact",exact),("hnsw",ann)):
        start = perf_counter()
        index.add(docs)
        build_seconds = perf_counter() - start
        index.search(queries[:3],10)
        values,ids = [],[]
        for vector in queries:
            start = perf_counter()
            _, ranks = index.search(vector.reshape(1,-1),10)
            values.append(1000*(perf_counter()-start))
            ids.append(set(map(int,ranks[0])))
        report[key] = {"build_seconds":build_seconds,"p50_ms":percentile(values,.50),
                       "p95_ms":percentile(values,.95),"p99_ms":percentile(values,.99)}
        matches[key] = ids
    return {"label":"seeded random normalized vectors; not relevance data",
            "vectors":n,"dimensions":d,"queries":q,**report,
            "hnsw_recall_vs_exact_at_10":mean(len(a&b)/10 for a,b in zip(matches["exact"],matches["hnsw"]))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--split",choices=("dev","test"),default="test")
    p.add_argument("--output",type=Path)
    p.add_argument("--scale",type=int,default=0,help="Also run a generated-vector FAISS probe.")
    p.add_argument("--threads",type=int,default=1)
    args = p.parse_args()
    if not 1 <= args.threads <= 16 or not (args.scale==0 or 100 <= args.scale <= 250000):
        p.error("Choose 1–16 threads and a scale of 0 or 100–250000.")
    faiss.omp_set_num_threads(args.threads)
    model = Embedder(args.model)
    queries = [q for q in json.loads((ROOT/"data/queries.json").read_text()) if q["split"]==args.split]
    with TemporaryDirectory() as temp:
        index = ProductRanker(Path(temp)/"eval.sqlite",load_jobs(),model)
        report = {"split":args.split,"embedding_model_fingerprint":model.key,"threads":args.threads,
                  **evaluate(index,queries,repetitions=12,methods=("keyword","vector","hybrid"))}
    if args.scale:
        report["scale_probe"] = scale_probe(args.scale)
    if args.output:
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for mode,data in report["methods"].items():
        print(mode, {k:round(v,3) for k,v in data["macro"].items()},
              "no-match",data["abstention"],"p95 ms",round(data["latency_ms"]["p95"],3))
    print("Paired:",report["pairwise_by_query_ndcg"])
    if args.scale:
        print(report["scale_probe"])


if __name__=="__main__":
    main()
