"""Model2Vec embeddings, SQLite vector cache, FAISS Flat and HNSW retrieval."""
import hashlib
from threading import RLock

import faiss
import numpy as np
from model2vec import StaticModel

from .catalog import db
from .search import FIELDS, Hit, SearchIndex, concepts, tokens
from .model_files import MODEL, pinned_model


class Embedder:
    def __init__(self, path_or_model=MODEL):
        self.model = StaticModel.from_pretrained(
            pinned_model() if str(path_or_model)==MODEL else path_or_model, force_download=False)
        # Cache identity is tied to actual weights and vocabulary, not a mutable model name.
        vectors = np.ascontiguousarray(self.model.embedding)
        digest = hashlib.sha256(vectors.tobytes())
        digest.update(repr(self.model.tokenizer.to_str()).encode())
        self.key = digest.hexdigest()

    def encode(self, inputs):
        arr = np.ascontiguousarray(self.model.encode(inputs, max_length=512), dtype=np.float32)
        faiss.normalize_L2(arr)
        return arr


def matching(job, filters):
    return not any(value and value.strip().casefold() != getattr(job, key).casefold()
                   for key, value in filters.items())


class VectorRanker:
    def __init__(self, path, jobs, embedder, threshold=.30, approximate=False):
        self.jobs, self.encode = tuple(jobs), embedder.encode
        self.threshold = threshold
        self.approximate = approximate
        self.lock = RLock()
        self.by_id = {j.id: j for j in self.jobs}
        if not self.jobs:
            self.matrix = np.empty((0,0), dtype=np.float32)
            return
        texts = [f"{j.title}. {j.title}. {j.description[:3600]}" for j in self.jobs]
        keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
        with db(path) as conn:
            pairs = dict(conn.execute("SELECT fingerprint,vector FROM embeddings WHERE model=?", (embedder.key,)))
            missing = {key: t for key, t in zip(keys, texts) if key not in pairs}
            keys_to_encode = list(missing)
            for start in range(0, len(keys_to_encode), 128):
                batch = keys_to_encode[start:start+128]
                vecs = embedder.encode([missing[key] for key in batch])
                entries = [(embedder.key, key, vec.tobytes()) for key, vec in zip(batch,vecs)]
                conn.executemany("INSERT OR IGNORE INTO embeddings VALUES (?,?,?)",entries)
                pairs.update({key:v for _,key,v in entries})
        self.matrix = np.ascontiguousarray(np.stack([np.frombuffer(pairs[key],dtype=np.float32) for key in keys]))
        dim = self.matrix.shape[1]
        if approximate:
            self.index = faiss.IndexHNSWFlat(dim, 24, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = 80
            self.index.hnsw.efSearch = 64
        else:
            self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.matrix)

    def search(self, query, k, filters):
        if not self.jobs:
            return []
        rows = [i for i,j in enumerate(self.jobs) if matching(j,filters)] if any(filters.values()) else None
        if rows == []:
            return []
        with self.lock:
            query_vector = self.encode([query])
            if not np.any(query_vector):
                return []
            if rows is None:
                scores, ids = self.index.search(query_vector, min(k,len(self.jobs)))
                pairs = zip(ids[0], scores[0])
            else:
                # Exact subset search prevents ANN post-filter starvation.
                scores = (self.matrix[rows] @ query_vector[0]).tolist()
                pairs = zip(rows,scores)
            ranked = sorted(((int(i),float(score)) for i,score in pairs if i >= 0 and score >= self.threshold),
                            key=lambda pair:(-pair[1],self.jobs[pair[0]].id))[:k]
        qt, qc = set(tokens(query)), concepts(query)
        hits = []
        for i, score in ranked:
            j = self.jobs[i]
            text = j.title + " " + j.description
            hits.append(Hit(j, score, tuple(sorted(qt & set(tokens(text)))), tuple(sorted(qc & concepts(text)))))
        return hits


class ProductRanker:
    def __init__(self, path, jobs, embedder, approximate=False, threshold=.30):
        self.keyword = SearchIndex(jobs)
        self.vector = VectorRanker(path, jobs, embedder, threshold, approximate)

    def results(self, query, method, k, filters):
        if method not in {"keyword","vector","hybrid"}:
            raise ValueError("Unknown search method")
        if method != "vector":
            # Use canonical exact field values; unknown values produce no results.
            keyword_hits = self.keyword.search(query, "keyword", min(40,max(k,20)), **filters)
            if method == "keyword":
                return keyword_hits[:k]
        vector_hits = self.vector.search(query, min(40,max(k,20)), filters)
        if method == "vector":
            return vector_hits[:k]
        fused = {}
        for weight, hits in ((1.0,keyword_hits),(.85,vector_hits)):
            for position,h in enumerate(hits,1):
                prev = fused[h.job.id].score if h.job.id in fused else 0
                fused[h.job.id] = Hit(h.job,prev + weight/(12+position),h.terms,h.concepts)
        return sorted(fused.values(),key=lambda h:(-h.score,h.job.id))[:k]

    def search(self, query, method="hybrid", k=5, **filters):
        """Compatible with the shared benchmark runner."""
        if set(filters) - set(FIELDS):
            raise ValueError("Unknown filter")
        return self.results(query,method,k,filters)
