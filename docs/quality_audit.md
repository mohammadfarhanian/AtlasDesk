# AtlasDesk L11.2 — pre-release quality audit

**Decision: QUALIFIED local prototype; full original MMD and public release gate remain open.**

Scope: review of the reconstructed L1.3–L11.1 repository, original V4 learning plan and frozen evaluation evidence, including ingestion, retrieval, generation, authorization, HTTP/UI, session and ticket lifecycle, packaging and testing. This is a targeted code/acceptance audit, not a penetration test or exhaustive formal review. The owner's actual local filesystem, lockfile, untracked files, Git history and running dependencies were not inspected.

## Evidence

- Reconstructed all existing patches in version order; all 30 frozen evidence checksums matched. Owner independently supplied 30 OK results.
- Owner L10.5: 300 passed, no skips, one Starlette/AnyIO deprecation warning. Previously supplied live HTTP and UI smoke evidence.
- Builder: Python 3.13.5, 289 passed, 11 skipped (nine require real DB; two missing rank_bm25). Actual builder suite uses installed dependencies, not the owner's locked environment. No Docker or Ollama available here. No new live inference or DB run.
- `scripts/audit_baseline.py`: five baseline gaps reproduced in offline HTTP tests using fictional data and scripted generation. This script expects current defects and is diagnostic only; replace it with positive regression tests when fixes land. See `evidence/l11_2_builder.txt`.
- `docs/release_evaluation.md`: verified strict reserved accuracy 82/96 by assistant review, P50 2.50s/P95 3.95s component latency, 66/66 complete context, no observed foreign-tenant chunks. No independent reviewer. No SLA or production claim.

## Findings and prioritized closure

| ID | Priority | Finding and evidence | Required remediation / acceptance |
|---|---|---|---|
| A01 | High | Session capacity exhausts permanently until restart; no DELETE endpoint or expiration; UI sign-out only deletes frontend state. Probe demonstrates capacity 4, production demo default 128. | Authorized close and bounded lifetime, safe concurrency, UI invokes close; foreign close denied; recreate after close. |
| A02 | High | Source can retire after retrieval and before answer; chat validates snapshot citations but doesn't recheck current source before return. Simulated retirement probe produces answer then source 404. No real concurrent DB race test yet. | Re-resolve cited spans/current revision before returning, fail closed; simulate changes and test real DB update; document remaining unavoidable post-response retirement. |
| A03 | High | Strict Pydantic validates parsed values, not raw JSON duplicate keys. Offline probe accepts contradictory duplicate `confirmed` keys. This is malformed-input acceptance, not cross-account bypass. | Reject duplicate keys and invalid JSON constants before action; test no ticket created. |
| A04 | High | No application-wide HTTP body bound before JSON parsing; 65,638-byte payload with tiny valid question accepted. No rate/concurrency limit. | Enforce actual received byte limit (including missing Content-Length), bound concurrent work; test large input, normal requests and failure responses. |
| A05 | High | `/health` is intentionally liveness only; `/ready` absent. API can start against unseeded/unavailable DB or unavailable Ollama. | Dependency readiness (bounded DB/schema/demo tenant data/model identity probes), 503 on failure, no credentials leaked. |
| A06 | High | Only PDF parser; no controlled DOCX/HTML importer or durable ingestion job report. Entire raw PDF read; no upfront size/page limits. | Controlled file types and resource bounds, stable source units/offsets and checksum, malformed inputs rejected, trusted indexing CLI/job status; original document/job endpoints require owner approval if deferred. |
| A07 | High | No request ID, durable safe audit trail, source-linked escalation packet. Ticket store unbounded until restart, one draft per principal across sessions; no real handoff. | Correlate requests and ticket actions without tokens/PII; bound storage, document retention, connect evidence to ticket; test ownership/idempotency and restart semantics. |
| A08 | High | No lockfile, Compose, CI or clean reproduction in reconstructed artifacts. Owner may have local uv.lock, not examined. | Capture real lockfile, clean checkout frozen sync, Docker DB, seeded offline/live modes, actual CI URL and logs. |
| A09 | High | Model factual errors, false rejects and ambiguity remain: reserved strict 82/96; 3/6 ambiguous cases wrongly answered. Benchmark is synthetic, labels not human-reviewed. | Preserve original evidence; no tuning on reserved set. Independent review/new evaluation for revised models, state limits in portfolio. |
| A10 | Medium | Lexical scans/materializes all eligible chunks and rebuilds BM25 every query; exact dense scan, no ANN index. Both branches calculated even for dense experimental wrapper. | Document scale limitation and benchmark before any scaling changes; no performance promises. Original reference PostgreSQL full-text index not implemented. |
| A11 | Medium | Shared local model objects and synchronous requests lack explicit inference concurrency admission and total deadline; verifier prompt repeats quoted passages, may exceed 3000-byte guard with longer docs. | Add bounded failure/load tests and latency evidence; do not alter evaluated prompts silently. |
| A12 | Medium | UI caches source text after first fetch until turn eviction/sign-out; source viewer rechecks only on explicit click. | Clarify snapshot vs current evidence, avoid misleading current badge; refresh or evict cached evidence on relevant transitions. |
| A13 | Medium | Hardcoded loopback/model tag; generator checks tag but not full immutable model digest. Demo random credentials printed to terminal intentionally. | Retain loopback by default, redact logs, document config and exact resolved model digest; no public demo tokens. |
| A14 | Medium | Historical benchmark supplies trusted as_of date; API uses today's date, no historical-policy query resolution. Narrow regex router and no general contextual rewriting. | Document benchmark vs actual API distinction, add clarification tests; avoid claiming full conversational/historical reasoning. |
| A15 | Medium | README accumulated many lesson logs; no final concise quickstart, evaluation visual UI or final case study. No public media/rights approval, warning not resolved. | Move learning notes to docs, clear runnable commands and evidence, document limitations; review actual dependency warning and source rights. |

## Original AD acceptance matrix

| Gate | State | Rationale |
|---|---|---|
| AD-01 fictional source rights / corpus | QUALIFIED | Synthetic manifest and 54 revisions/48 families; public rights confirmation pending. |
| AD-02 multi-format parsing | BLOCKED | PDF implemented, DOCX/HTML and job reporting absent. |
| AD-03 retrieval comparison | VERIFIED | Same dev set compared BM25/dense/hybrid, measured actual rankings. Scope synthetic. |
| AD-04 tenant isolation | VERIFIED (tested scope) | Real local DB and HTTP results; not production RLS or formal isolation proof. |
| AD-05 policy versions | QUALIFIED | Effective-date filtering tested; source retirement race not closed. |
| AD-06 grounded citations | QUALIFIED | Structural validation strong, semantic/relevance errors and stale link gap remain. |
| AD-07 safe business tools | QUALIFIED | Ownership, read-only order, consent/idempotency tested; duplicate consent keys and audit gaps remain. |
| AD-08 adversarial/file/timeout | QUALIFIED | Existing direct/indirect injection exercises and unit faults; file/body/load coverage incomplete. |
| AD-09 LLM performance | QUALIFIED | Real model run and assistant judgments; independent review and broader eval pending. No remote API billing; hardware/energy costs not measured. |
| AD-10 reproducibility / CI | BLOCKED | No observed clean frozen run or independent GitHub CI. |
| AD-11 owner release approval | BLOCKED | No scope waiver, final case study or verified public recording yet. |

## Closure order

1. L11.3: API/session safety, readiness, stale citation and correlation fixes; focused regressions. Keep the evaluated model/prompt/configuration unchanged. If evaluated source hashes change, preserve the old manifest and archive the evaluated source snapshot before edits; generate a separate current-release manifest and rerun appropriate tests. Do not silently rewrite the historical manifest.
2. L11.4: controlled DOCX/HTML/PDF ingestion and version/job reporting, fictional fixtures, review scope and residual audit gaps. Do not silently waive requirements.
3. L11.5: reproducibility, clean install, Docker, local smoke, independent CI and short portfolio case study. Independent human evaluation and explicit owner acceptance of any deferred scope are needed before full MMD signoff.

No new runtime changes in L11.2. No live service was modified; no credentials or real data used. These are engineering priorities chosen by the builder, not owner-approved scope reductions.

## L11.3 follow-up

See `docs/l11_3_backend_reliability.md` for implemented fixes, builder regressions and remaining live checks. The baseline diagnostic remains a historical reproduction, not a current acceptance test. Release remains qualified until the remaining gates are verified.

## L11.4 follow-up

A06 / AD-02: multi-format controlled importer, persistent ingestion job records, trusted CLI and optional tenant-scoped operator metadata/job endpoints implemented; real DB and MiniLM smoke verification pending. Public uploads, worker isolation, admin UI and durable support/audit work remain outside this patch and are not waived. See `docs/l11_4_ingestion.md`.

## L11.5 candidate follow-up
Owner verified L11.3 (325 tests and live HTTP smoke) and L11.4 (347 tests, all format ingestion and HTTP smoke). A07 partially remediated: private SQLite ticket state, bounded redacted HTTP response audit and automatic handoff evidence IDs; no complete transactional audit or supervisor workflow. A08/A15 candidate Compose/CI/runbook/README added; actual clean installation, lockfile, CI and public media not yet verified. See release runbook. No waiver of original scope.
