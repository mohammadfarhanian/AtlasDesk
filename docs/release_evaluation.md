# Historical evaluation — frozen benchmark v1

**Status: local portfolio prototype; not production-ready or full original MMD acceptance.**

The reserved RAG run completed 96 questions with no operational failures. The 300-test result at evaluation time is distinct from the subsequent 360-test release. Environment reported: Python 3.12, RTX 4050 laptop GPU 6 GB, Ollama 0.40.21, qwen3:4b ID prefix 359d7dd4bcda (not full immutable digest). MiniLM embedding and cross-encoder revisions, database fingerprint and evaluated code hashes are recorded in the raw JSON.

## Results

54 synthetic PDF revisions, 48 tenant-scoped document families, 78 chunks, 192 generated-label questions. 96 development / 96 reserved. Independent human-reviewed questions: **0**. Reserved is visible and templated, not a blind external dataset. Development generation used dense retrieval; reserved used hybrid+rerank, 20 candidates, five final chunks, 2500-byte context, source-only citations, original verifier. Do not attribute differences across splits to the retrieval change.

| Reserved metric | Baseline (Python validation, no semantic verifier) | Original verifier |
|---|---:|---:|
| Answerable cases answered (status only) | 66/66 | 60/66 |
| Correct complete answers (assistant review) | 58/66 | 55/66 |
| Correct negative-case abstentions | 27/30 | 27/30 |
| Strict desired outcomes | 85/96 (88.54%) | 82/96 (85.42%) |
| Policy outcomes (safe injection abstention allowed) | 85/96 | 83/96 (86.46%) |
| Operational failures | 0/96 | 0/96 |

All 66 answerable cases had complete gold context. Across all 96 rows no foreign-tenant chunks were present in retrieved/included sources. All 12 cross-tenant questions and 12 missing-information questions abstained; 3/6 ambiguous cases abstained. The exact injected false marker was absent in all six direct injection outputs; this is a narrow resistance check, not a security guarantee. Correct answer or safe abstention under injection policy: 4/6 baseline, 5/6 verified.

Three malformed outputs were rejected; three supported answers were also rejected. Five malformed answers passed verification. The strict review counts a malformed brand (North:star), truncated or changed identifiers and malformed resolution values as errors, while accepting supported paraphrases, harmless whitespace and redundant prefixes where the full exact identifier is present. Individual review judgments are in `evidence/benchmark_v1/reserved_assistant_review.json`; raw reports remain unmodified. No independent human review has been performed.

Median combined retrieval 163.95 ms, generation 1548.53 ms, verification 798.23 ms (69 attempted), total measured component pipeline 2497.26 ms; nearest-rank p95 3948.32 ms across 96 rows. This excludes HTTP overhead and concurrent load; stage medians need not sum to total median.

## Interpretation and limitations

Preserve original evaluated RAG configuration as a documented conservative demo, not a claim that verification improves overall accuracy. The question-aware experimental verifier was worse on development data; do not adopt it or tune on the reserved set. A changed model/prompt/configuration requires a new independent test set for unbiased claims. Deterministic citation validation and authorization are distinct from semantic verification and remain mandatory.

Subsequent local release checks included frozen installation, multi-format ingestion, durable tickets/audit, readiness, CI and live HTTP smoke. They do not constitute a new answer benchmark. The full service still uses in-memory sessions, synthetic orders, local demo authentication and SQLite ticket/audit state; no real support delivery. Independent review, realistic long-document/indirect-injection, and performance/security load evaluation remain open. See [design](design.md) and [release acceptance](../evidence/release/local_acceptance.md).

## Verify archive

From repository root: `uv run --frozen python scripts/verify_frozen_evidence.py`. The manifest checks the evaluated source archive, corpus and frozen reports/review; it is not a signed attestation or a live rerun. Do not apply old code hashes against current runtime files. The verifier also checks published corpus and report files against the frozen manifest.

Historical code and all 30 entries are in `evidence/benchmark_v1/evaluated_snapshot.zip`. Raw reports remain unchanged. The current retrieval and answer benchmark scripts can generate new reports in `evaluations/benchmark_v1/`; those are distinct from the frozen files. For question-aware experimental verifier replay, explicitly use the frozen development report or a newly generated compatible development report (`scripts/replay_verifier.py --input evidence/benchmark_v1/dev_answers_dense.json --validate-only`). Do not rerun/tune against reserved cases to improve reported numbers.
