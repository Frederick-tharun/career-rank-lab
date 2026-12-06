# Career Rank Lab

**How much does query understanding help job search, and where does it hurt?**

An independent portfolio project inspired by the JobLeads AI Engineer (Search & Matching) posting. It compares three rankers on the same query, makes matches inspectable, and records the queries that regress. It is not affiliated with JobLeads.

## Run locally

Requires **Python 3.11+**. No packages, credentials, or model downloads.

```bash
python3 -m career_rank.web
# Open http://127.0.0.1:8000
python3 -m unittest discover -s tests -v
python3 -m career_rank.evaluate --output benchmark.json
```

Try **“I want to put models into production and watch their response times.”** Then try **“ETL pipelines SQL dbt”** to see a regression. Select a city and language to see hard filters applied before ranking. To search the separately sourced sample of real public postings instead:

```bash
python3 -m career_rank.web --csv data/public-listing-snapshot.csv
```

The live search demo also accepts your own CSV with the same seven required columns as `data/jobs.csv`. The real-listing snapshot contains short, original summaries and source links; sources can change and this is not a live vacancy tracker. The benchmark uses the separate 30-document authored fixture, not the public snapshot.

## How it works

`CSV → indexed term counts / concepts → hard filters → ranked candidates → evidence cards`

- **Keyword:** BM25 with title weighting. A solid baseline for exact skills and names.
- **Concept:** Small deterministic vocabulary maps phrases such as *response times* and *latency* to related concepts. This is query expansion, **not** embeddings, an LLM, or vector search.
- **Hybrid:** Weighted reciprocal rank fusion combines ranked results, without comparing incompatible raw scores. Each hit shows its shared terms and concepts, not a purported hiring probability.
- **Privacy:** Query or short skills summary only. The local demo uses POST and does not store or send text. It ranks listings for a person, not people for employers.

### JSON API

```bash
curl -s http://127.0.0.1:8000/api/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"SQL Power BI KPI dashboards","city":"Erlangen","method":"hybrid","k":3}'
```

Allowed filters: `city`, `work_mode`, `language`, `level`. Exact, case-insensitive matches; blank means unrestricted. HTTP 400 for invalid input, 413 for bodies over the limit. `GET /healthz` checks the process. This HTTP server is for local demonstration, not production deployment.

## Experiment

Hypothesis: concept expansion improves paraphrased queries, while fusion can protect precise results. Results below are from the fixed **test split: 14 scenarios (12 answerable and 2 no-match)**. Relevance is graded 0–3. The 5-query dev split is reported separately. Both splits are authored demo cases; test is not independent external validation.

| Recipe | nDCG@5 ↑ | Precision@5 ↑ | Recall@5 ↑ | MRR@5 ↑ | Correct no-match |
|---|---:|---:|---:|---:|---:|
| Keyword | 0.719 | 0.250 | 0.569 | 0.833 | 2/2 |
| Concept | 0.878 | 0.467 | 0.896 | 1.000 | 2/2 |
| Hybrid | 0.884 | 0.433 | 0.854 | 1.000 | 2/2 |

Hybrid vs. keyword: **+0.165 nDCG@5** on this fixture. On the four paraphrases, keyword scored **0.326**, concept **0.831**, hybrid **0.745**. Hybrid also regressed on two queries: broader concept matches promoted the wrong ETL role and pushed a recruiting role ahead of a better automation match. Concept alone had higher recall and precision than hybrid here. The JSON report includes per-query results, percentile latency and paired bootstrap uncertainty. Timings are local warm index calls, not API or production latency.

**Decision:** Keep BM25 as the control, use hybrid as the next offline candidate, and do not claim a production win. Before an online test, build independently judged examples from permissioned query/catalogue data, add multilingual and filter cases, and compare a real embedding model. See [experiment and rollout notes](docs/experiment.md).

## Repository guide

| File | Start here for |
|---|---|
| `career_rank/search.py` | Indexing, filters, BM25, query expansion and fusion |
| `career_rank/web.py` | Screen, request validation, JSON API and local server |
| `career_rank/evaluate.py` | Ranking metrics, paired comparisons and timing |
| `data/jobs.csv`, `data/queries.json` | Authored benchmark postings and relevance labels |
| `data/public-listing-snapshot.csv` | Real public postings, paraphrased with source URLs |
| `tests/test_search.py` | Search and live HTTP integration tests |
| `.github/workflows/ci.yml` | Test and benchmark pipeline on Python 3.11 and 3.12 |

[Walk through the code from scratch](docs/walkthrough.md) · [Raw test benchmark](docs/benchmark.json)
