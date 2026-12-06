# Evaluation and rollout

## Ground truth and protocol

Grade 3 = direct fit, 2 = useful adjacent fit, 1 = weak but relevant, 0 = not relevant. Explicit city, language, work mode and level requirements exclude mismatches before retrieval. Unlabeled benchmark documents are treated as non-relevant; this simplifies the fixture but can underestimate precision for plausible alternatives. The same index and top-five limit serve every recipe. P@5 penalizes unfilled slots; recall divides by the number of positive labels. nDCG balances graded fit and ranking position. MRR records the first hit with any positive grade. No-match cases have their own denominator and are excluded from answerable-query means.

The corpus, concepts, examples and labels were authored for this demonstration, which can favor the designed vocabulary. The dev/test split separates examples in the runner, but does not establish a blind or independent test. Paired bootstrap resamples the same answerable queries for both methods; the interval reflects variability within this small fixture, not transfer to actual candidates. Treat the two successful abstentions as smoke tests, not evidence that the system can reliably detect missing matches. Generic terms can still produce weak results.

## Failure analysis

- **t02: ETL pipelines SQL dbt.** BM25 puts Analytics Engineer first; hybrid promotes Data Engineer because the broader pipeline concept covers both and concept ordering favors the latter. Preserve strong specific evidence such as dbt.
- **t04: Automating approvals.** Hybrid promotes recruiting operations over marketing automation even though the former only automates scheduling. Approval context must count more than a generic automation label.
- **Cold start and scalability:** This index scans its in-memory documents and does not model clicks, applicant behavior, or live inventory. No claim is made about throughput, product adoption, or model cost at company scale.

## What to build next

1. Sample consented or appropriately licensed traffic, preserve only what is needed, and scrub identifiers. Freeze a future-date test set and deduplicate vacancies. Stratify by intent, job family, language, filter usage and query frequency.
2. Pool candidates from all rankers plus sampled negatives. Blind two reviewers to method; adjudicate disagreements. If an LLM judge is added, compare with human labels, swap document order to check position bias, measure false negatives for paraphrases, and keep human adjudication for decision samples.
3. Compare a multilingual sentence encoder plus ANN against BM25; log model version, vector size, ANN recall, build/storage footprint and latency. Test a reranker on top 20 before enabling it broadly. Enforce hard filters in retrieval for every route, and verify permissions/privacy before adding candidate text. Measure actual cost/query only if paid model calls are introduced.
4. Shadow traffic before randomizing by user so sessions see a consistent ranker. Predefine sample size, horizon, success margin and stop conditions. Use qualified result clicks or saves/search as leading indicators and application initiations as a secondary outcome. Guardrails: abandonment, filter leakage, unsupported results, p95 latency and cost. Segment results by language and query family; monitor sample-ratio mismatch and don't peek into a winner early. Roll back via a recipe flag.

The optional public-posting CSV is a convenience sample of 10 official listings reviewed on December 6, 2026. Text is newly written, labels are normalized for the UI, and “Not specified” means not asserted in the snapshot. It is illustrative, not a ground-truth benchmark or a complete database.
