# L11.3 — Backend reliability and security

This increment changes the local API/orchestration boundary, not the evaluated retrieval, generation, or verifier algorithms. Historical RAG metrics remain attached to their exact frozen source snapshot, not to the new HTTP build. No new dependencies or database migrations.

## Remediation and acceptance

| Audit item | Change | Residual risk |
|---|---|---|
| A01 | 30-minute monotonic idle TTL, bounded 128-session registry, authenticated DELETE, UI sign-out attempts closure. Active operation pins session; concurrent operations return 503. | In memory only; idle cleanup on access/start, no proactive sweep, per-principal quota absent, sign-out does not revoke demo token or existing handoff draft. |
| A02 | Re-fetch each distinct cited source after generation/verification; compare tenant, document, revision, page, span and exact quote. Missing or changed evidence returns `source_changed` without answer/ticket. | Rechecks are individual reads, not a single atomic snapshot or lock across response transmission; later retirement remains possible. Real DB revision-update regression added. |
| A03 | Strict UTF-8 JSON with duplicate keys and NaN/Infinity rejected before parsed-body validation/action. | Auth still applies to valid business requests; malformed unauthenticated bodies can return 422/413 before authentication. |
| A04 | Actual received body limited to 16 KiB, 10-second body-receive deadline; reject 413/408. At most one active chat operation across sessions, no queuing. | ASGI server may buffer chunks before app receives them; no reverse proxy limit, distributed rate limiting, full request deadline or global admission for other routes. |
| A05 | `/health` remains liveness; `/ready` checks current seeded data in both demo tenants, compatible embedding model metadata, and local Ollama tag/digest prefix. Dependency failures return 503 with generic body. | Not a model warm-up or inference test. Prefix is observed 12 hex characters, not a full pinned digest. Socket/connect and DB statement timeouts are not a hard aggregate deadline. Readiness does not gate all business requests. |
| A07/A12 | Server-generated X-Request-ID on HTTP responses and `request_id` in successful chat JSON; cached source explicitly labeled a last-authorized snapshot. | No durable audit store or correlated ticket persistence yet. Source cache is not a guarantee of current eligibility. |
| A11 | Nonblocking single-chat admission; releases on success/failure. | Single-process only; not a load test or global service deadline. |

## Historical evidence

`evidence/benchmark_v1/SHA256SUMS` is unchanged. Before edits, all 30 entries were checked and archived in `evaluated_snapshot.zip` with their original repository-relative names. Use `uv run python scripts/verify_frozen_evidence.py` to verify that frozen state. Do NOT expect the old manifest to match current runtime files. The new `evidence/l11_3/SHA256SUMS` covers the current source, scripts, tests, and archive. It is not a signature or independent proof of provenance. L11.2 `audit_baseline.py` intentionally expects old defects; use positive regressions instead.

## Verification

- Builder: 312 passed, 13 skipped, including 23 new passing tests and two new database tests skipped. Expected owner total 325. Existing local evidence: L11.2 five gaps reproduced; L10.5 300 passing tests and one dependency warning.
- `tests/test_release_boundary.py` covers ownership/close/TTL, concurrent access, changed sources, malformed duplicate/constant JSON, streamed and non-streamed body size, unicode question, readiness failures, request ID and UI close, real DB retirement and readiness, mocked model tag identity. Existing loopback test still runs.
- Run all tests, then `scripts/api_smoke.py` against the real seeded demo and actual Ollama model. The real DB tests and updated smoke were not run in builder; Streamlit sign-out not browser-tested. Existing RAG component evaluation is not re-run or tuned on the reserved dataset.
- No production readiness claim. Multi-format ingestion, durable jobs/audit/tickets, source-linked handoff, dependency locking, CI, independent human review and owner scope acceptance remain open. No original requirement waived.
