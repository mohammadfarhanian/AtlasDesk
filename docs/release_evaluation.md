# AtlasDesk — frozen evaluation evidence (L10.6 / L11.1)

**Status: local portfolio prototype; not production-ready or full original MMD acceptance.**

Owner reported 300 tests passed, zero skips, one Starlette/AnyIO deprecation warning (2.60 s). The reserved RAG run completed 96 questions with no operational failures. Environment reported: Python 3.12, RTX 4050 laptop GPU 6 GB, Ollama 0.40.21, qwen3:4b ID prefix 359d7dd4bcda (not full immutable digest). MiniLM embedding and cross-encoder revisions, database fingerprint and evaluated code hashes are recorded in the raw JSON.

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

## Decision and release gaps

Preserve original evaluated RAG configuration as a documented conservative demo, not a claim that verification improves overall accuracy. The question-aware experimental verifier was worse on development data; do not adopt it or tune on the reserved set. A changed model/prompt/configuration requires a new independent test set for unbiased claims. Deterministic citation validation and authorization are distinct from semantic verification and remain mandatory.

Before release: check clean checkout/lockfile, PDF/DOCX/HTML ingestion and job status requirements, readiness, CI, packaging and local smoke. The full original scope also requires independently reviewed labels, more realistic long sources/indirect injection, performance and security/load testing, and source-linked handoff evidence. In-memory sessions/tickets, synthetic order store, no durable audit or real human delivery, static demo auth and loopback-only server are explicit limitations. No owner approval to waive original requirements has been recorded. Do not claim production readiness, guaranteed hallucination prevention, or independent accuracy.

## Verify archive

From repository root: `sha256sum -c evidence/benchmark_v1/SHA256SUMS`. The manifest checks the actual evaluated source files, corpus, and frozen reports/review; it is not a signed attestation or a live rerun. Later changes to evaluated code require a new versioned evidence manifest, not an edit to this frozen record.

**L11.3 archive note:** the backend has since changed. Verify the frozen 30-entry historical snapshot with `uv run python scripts/verify_frozen_evidence.py` instead of checking old hashes against the current tree. No reserved rerun or model/prompt change is implied.
