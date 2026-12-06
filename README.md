# Career Rank Lab

A local, single-user job search app for finding and saving real roles. It indexes official employer listings, takes a search phrase or skills summary, and ranks jobs with keywords, learned embeddings, or both. It never submits applications or contacts employers. This is an independent portfolio product, not affiliated with JobLeads.

## Run on your Mac

Use Python 3.12. If you've already cloned the repo, run `git pull` first. Use [uv](https://docs.astral.sh/uv/getting-started/installation/) to avoid accidentally using the Mac Command Line Tools' older Python. The pinned FAISS wheel for Apple Silicon requires macOS 14 or newer.

```bash
uv venv --python 3.12 .venv312
uv pip install --python .venv312/bin/python -r requirements-product.txt
source .venv312/bin/activate
python -m career_rank.product sync
python -m career_rank.product serve
```

Open **http://127.0.0.1:8000**. Discover lists jobs immediately; search for a role or paste skills, compare ranking methods, and save jobs without leaving your results. The Saved tab opens your shortlist. If you already synced listings, skip the sync step when restarting. The first run downloads about 30 MB of pinned, checksum-verified embedding files from Hugging Face. No API key, account or local LLM is required.

The catalogue is local and starts empty. `sync` refreshes Germany-location listings from the official Greenhouse boards for Wooga, Celonis, HelloFresh and AutoScout24. To refresh hourly while a Terminal is open, run `python -m career_rank.product sync --every 60` in a second Terminal from the repo. Use `--board wooga` to refresh only one board. A failed board refresh does not erase the last successful snapshot. A valid snapshot removes roles no longer in the feed, and any saved role that disappears is marked unavailable. Check the original listing for requirements and status. Exact location is the employer-supplied label, and the language of a job ad is not treated as the candidate's language requirement.

Bring your own authorized listings using `python -m career_rank.product import path/to/listings.csv`. Use the columns in `data/public-listing-snapshot.csv`, including an HTTPS `source`. The app distinguishes imported from feed-refreshed records. The tracked CSV is a small historical sample, not the live catalogue.

### Optional: LLM-based résumé and query understanding

Install [Ollama](https://ollama.com/) and open it. Then:

```bash
ollama pull qwen2.5:1.5b
python -m career_rank.product serve --ollama-model qwen2.5:1.5b
```

Select **Extract explicit roles and skills with local Ollama** in the form. It requests structured role/skill phrases from the local service, accepts only phrases present in your text, and does not infer a candidate's qualifications or set hard filters. If the model is unavailable or returns unusable output, ranking falls back to the original input and the UI tells you. Input is not written to SQLite or URL history. Remove personal contact details anyway; Ollama is a separately managed process. The HTTP contract, output validation and fallback are covered by automated tests; usability and quality vary with the installed LLM.

## Stack and design decisions

- **Python** local HTTP app and JSON API. No browser framework, telemetry, account sharing, or external upload.
- **Official Greenhouse read feeds + SQLite** for current listings, source links, persistent bookmarks and content-addressed embedding cache. SQLite holds the current snapshot, not historical job descriptions.
- **Model2Vec Potion 8M** produces 256-dimensional local embeddings. **FAISS FlatIP** is the exact default. Optional **FAISS HNSW** (`serve --hnsw`) accelerates unfiltered retrieval. Hard filters use exact search over eligible jobs to avoid excluding valid candidates because of approximate retrieval.
- **BM25 + weighted reciprocal rank fusion** for the keyword and hybrid rankers. Similarity is not a qualification assessment. A fixed cutoff is a simple guard against weak vector results, not a calibrated probability. The packaged model is English-oriented.
- **Optional local Ollama** extracts evidence from the query or résumé. Raw input is never written to the catalogue, benchmark, or repository.

The app binds to loopback. Do not expose this development HTTP server on the public internet. A shared production deployment would need authentication, tenant and data isolation, a hardened application server, monitoring, and source coverage beyond four boards. An online A/B test was not run.

### API example

```bash
curl -s http://127.0.0.1:8000/api/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"Python retrieval and ranking","method":"hybrid","mode":"query","k":5}'
```

`GET /healthz` reports index size. The API supports keyword, vector and hybrid modes. Results include the official source URL, observed date and matching terms; no application calls are made. `understand: true` explicitly enables local phrase extraction when configured.

## What was measured

```bash
python -m unittest discover -s tests -v
python -m career_rank.measure --output embedding-benchmark.json
python -m career_rank.measure --scale 50000 --output scale-benchmark.json
```

| Ranker | nDCG@5 | Recall@5 | No-match smoke tests |
|---|---:|---:|---:|
| BM25 | 0.719 | 0.569 | 2/2 |
| Learned embedding | 0.806 | 0.708 | 2/2 |
| BM25 + learned embedding | 0.779 | 0.667 | 2/2 |

The benchmark uses 14 authored scenarios, not private or live usage data. The old hand-written concept baseline scored 0.884 for its hybrid recipe on this fixture, so the learned hybrid **did not** beat that baseline here. The official feed test verified working ingestion and search, not relevance on real users. The separate HNSW probe uses 50,000 generated vectors to compare approximate retrieval to exact retrieval: on that probe HNSW improved p95 search-only latency (about 1.84 → 0.54 ms), but recovered only 31% of exact top-10 neighbors. That trade-off is why exact search remains the default. Neither figure is a production SLA.

[Measured output](docs/embedding-benchmark.json) · [Original baseline](docs/baseline-v1.md) · [Experiment and rollout notes](docs/experiment.md) · [VS Code walkthrough](docs/walkthrough.md)

## Read the code

| File | What it does |
|---|---|
| `career_rank/product.py` | Runs the local server, validates searches, and saves jobs |
| `career_rank/interface.py`, `career_rank/static/` | Render the responsive workspace and handle in-place bookmarks |
| `career_rank/catalog.py` | Fetches official boards, validates data and persists listings and bookmarks |
| `career_rank/vector.py` | Encodes listings and queries, caches vectors, ranks with FAISS and combines rankings |
| `career_rank/understanding.py` | Calls local Ollama, validates evidence and rejects unsupported phrases |
| `career_rank/measure.py` | Evaluates learned ranking and checks the ANN latency/recall trade-off |
| `career_rank/web.py` | Original offline baseline comparison UI; use `product` for current listings |
