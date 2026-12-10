# AtlasDesk AI — first learning increment

Status: partial M0/M1 foundations, NOT a working RAG chatbot.

On Ubuntu, from this directory:

```bash
uv sync --python 3.12
uv run pytest -q
```

The initial sync creates `uv.lock`; review and commit it later. The intended local runtime is Python 3.12. Builder tests ran with Python 3.13.5 and the pinned pypdf/reportlab/pytest versions; no independent CI or frozen install is claimed.

`src/atlasdesk/documents.py` extracts normalized text from trusted fictional text-based PDFs and makes traceable character chunks. `tests/test_documents.py` generates synthetic fixtures locally. No private documents, remote model, or database are used.

Limitations: no OCR, layout/table fidelity, arbitrary upload hardening, DOCX/HTML, effective dates, database, retrieval, authentication, or LLM. Metadata is caller-provided for this local exercise, not verified authorization. Empty pages fail the entire file. No idempotent storage is implemented; stable IDs enable it later.

## L2.3 — exact dense search

From the repository on Linux x86_64, deactivate the separate learning venv first.

```bash
uv sync --python 3.12 --extra embeddings
uv run --extra embeddings pytest -q
uv run --extra embeddings python scripts/dense_demo.py ../atlasdesk-learning/model_z_warranty.pdf
```

MiniLM loads the exact previously cached revision, without fetching model files. If the cache is missing the demo fails explicitly. Unit tests use fake vectors and a fake tokenizer, not neural inference. See `evidence/l2_3_builder.txt` for observed results. The local demo must be run independently to verify the adapter. Tenant filtering uses trusted metadata only; no API authorization, effective-date filtering, lexical search or database persistence. Ranking scores are not answer confidence.

## L3.3/L4.2 — persistent dense retrieval

Use the existing local `atlasdesk-pg-dev` container (port 55432). Learning credentials only; never expose or reuse in production. The schema creates new `ad_*` tables; existing `learning_chunks` is untouched. Run from repository root:

```bash
uv sync --python 3.12 --extra embeddings --extra postgres
export ATLASDESK_DSN='host=127.0.0.1 port=55432 dbname=atlasdesk user=atlasdesk password=learning_only'
export ATLASDESK_TEST_DSN="$ATLASDESK_DSN"
uv run --extra embeddings --extra postgres pytest -q
uv run --extra embeddings --extra postgres python scripts/postgres_demo.py index ../atlasdesk-learning/model_z_warranty.pdf
uv run --extra embeddings --extra postgres python scripts/postgres_demo.py search 'Is my device insured against liquid damage?'
```

Integration tests create/drop uniquely named test schemas in the disposable database, not the application tables; they require extension/schema privileges and skip if `ATLASDESK_TEST_DSN` is unset. Do not run these against production. The demo creates tables and indexes each synthetic tenant explicitly. Search starts a separate process and only embeds the query. The database is configured for a fixed 384-dimensional model and a fixed demo as-of date. Indexing the same revision replaces its chunks transactionally, does not skip embedding. Source spans refer to normalized text. Full authorization, lexical search, RRF integration, job status and general document applicability remain pending. See decisions and builder evidence for limits.

## L4.3 — hybrid retrieval (local verification pending)

Reuse the same local dev container and DSN. No schema migration is needed. From the project root:

```bash
uv sync --python 3.12 --extra embeddings --extra postgres
export ATLASDESK_DSN='host=127.0.0.1 port=55432 dbname=atlasdesk user=atlasdesk password=learning_only'
export ATLASDESK_TEST_DSN="$ATLASDESK_DSN"
uv run --extra embeddings --extra postgres pytest -v -rs
uv run --extra embeddings --extra postgres python scripts/hybrid_demo.py seed
uv run --extra embeddings --extra postgres python scripts/hybrid_demo.py search 'E104'
uv run --extra embeddings --extra postgres python scripts/hybrid_demo.py search 'My device stopped working after getting wet.'
uv run --extra embeddings --extra postgres python scripts/hybrid_demo.py search 'Is liquid damage covered?' --as-of 2026-03-01
uv run --extra embeddings --extra postgres python scripts/hybrid_demo.py search 'Is liquid damage covered?' --as-of 2026-12-01
```

Expected test gate: 43 passed, no skips. The demo seeds seven synthetic PDF revisions using new tenant IDs (`hybrid_demo_a`/`hybrid_demo_b`); no existing northstar or learning rows are deleted. Generated PDFs live in `data/synthetic/hybrid_demo/`. Use `--tenant northstar_a` to search the existing warranty data. Fixed default as-of date 2026-12-01 is for reproducibility, not a production clock. The lexical branch uses `rank-bm25==0.2.2` (Apache 2.0), BM25Plus with delta=0, on all applicable/authorized chunks in the same DB snapshot as dense search; nonmatches are excluded explicitly. It builds term statistics on each search for this small corpus, not an inverted database index. English ASCII tokenization preserves hyphenated product codes. RRF merges ranks with constant 60, per-branch candidate limit 20, final demo top-k 3. Output includes original branch scores and rank contributions; none is calibrated answer confidence. A dense result can be unrelated. No answer generation, full authorization, large-corpus benchmark, or release claim. See `evidence/l4_3_builder.txt`.

## L5.2 — evaluation pilot

Reuse the local disposable dev database. The pilot creates 13 synthetic PDF revisions under `eval_pilot_a` and `eval_pilot_b`; existing demo data is unchanged. No packages or schema migrations are required.

```bash
uv sync --python 3.12 --extra embeddings --extra postgres
export ATLASDESK_DSN='host=127.0.0.1 port=55432 dbname=atlasdesk user=atlasdesk password=learning_only'
export ATLASDESK_TEST_DSN="$ATLASDESK_DSN"
uv run --extra embeddings --extra postgres pytest -q -rs
uv run --extra embeddings --extra postgres python scripts/evaluate.py seed
uv run --extra embeddings --extra postgres python scripts/evaluate.py dev
```

Expected suite: 51 tests, no skips if all dependencies and local DB are available. `evaluations/pilot_dev_results.json` records actual Recall@5, MRR@10, fixed-denominator Precision@5, per-category/tenant summaries, per-query rankings and unanswerable candidate counts. Latency is combined hybrid query time, not standalone branch latency. The runner checks fixture hashes, exact pilot inventory, model identity, eligibility of all candidates, and inventory fingerprints before/after; do not write to pilot tables during a run. Every pilot document revision is one chunk, mapped from a manually authored source locator to its actual chunk ID. There are 24 synthetic questions across 12 families, with 16 development and 8 reserved (one whole family per category), not an independent final holdout. Labels are assistant-authored, not independently human-reviewed; reserved questions are visible in the JSON and are not scored. All queries are tenant A, tenant B is an isolation challenge. No generation metrics, real user traffic, multi-document benchmark, large corpus or tuning claim. Original 40–80 document and 160–250 reviewed-question targets remain pending. See evidence/l5_2_builder.txt.

## L5.8 — optional advanced retrieval (experimental)

Reuses the existing hybrid demo documents and both cached MiniLM models. No dependency or schema changes. `retrieve()` chooses dense, standard hybrid, or query-adaptive weighted RRF, then optionally reranks the selected candidates (20 by default) and returns up to five. `RankedPassage` preserves source spans, initial rank, initial score and optional rerank logit. Only the trusted local tenant/date snapshot is used; authenticated authorization remains outstanding. The wrapper currently computes both initial branches even in dense-only mode, so it is not an optimized standalone dense latency comparison. No universal logit cutoff. Oversized query-passage pairs fail before prediction. The CPU reranker uses the cached pinned model, with no network download. The demo has no generation or answer-sufficiency logic.

```bash
export ATLASDESK_DSN='host=127.0.0.1 port=55432 dbname=atlasdesk user=atlasdesk password=learning_only'
export ATLASDESK_TEST_DSN="$ATLASDESK_DSN"
uv run --extra embeddings --extra postgres pytest -q -rs
uv run --extra embeddings --extra postgres python scripts/advanced_demo.py 'E104' --strategy adaptive
uv run --extra embeddings --extra postgres python scripts/advanced_demo.py 'E104' --strategy hybrid --rerank
```

Target: 66 passed, no skips. Local verification of the new real database test and cached reranker adapter is pending. Pilot results supplied by the owner were 12 answerable development questions, dense+rerank and adaptive both MRR@10=1.0; this is not held-out or production performance. Do not select a final retrieval strategy yet. Original full benchmark, reviewed labels, ingestion formats and generation/security gates remain outstanding.

## L6.1 — bounded prompt assembly (offline)

Owner reported 66/66 prior tests and successful real reranking demos. This increment adds `context.py`, `context_demo.py` and ten unit cases. It consumes already eligible `RankedPassage` objects in final ranking order, checks tenant and source spans before packing, then selects complete passages that fit, skipping any too large to fit. The JSON user payload preserves exact chunk IDs and document/version/page metadata. No answer provider is selected, no LLM is called, no citations are validated yet. Treat evidence as untrusted; prompt instructions and JSON separation alone do not guarantee injection resistance. No new dependencies, no schema migration.

```bash
export ATLASDESK_DSN='host=127.0.0.1 port=55432 dbname=atlasdesk user=atlasdesk password=learning_only'
export ATLASDESK_TEST_DSN="$ATLASDESK_DSN"
uv run --extra embeddings --extra postgres pytest -q -rs
uv run --extra embeddings --extra postgres python scripts/context_demo.py 'My device stopped working after getting wet.' --rerank --budget 1200
uv run --extra embeddings --extra postgres python scripts/context_demo.py 'My device stopped working after getting wet.' --rerank --budget 2000
```

Target: 76 passed, zero skipped locally. Uses existing seeded `hybrid_demo_a` records and fixed demo date 2026-12-01. The demo counts canonical serialized UTF-8 bytes, not LLM tokens; pretty-printed JSON is for inspection and not the counted representation. For a live adapter, use provider-specific input accounting (including framing and schemas) and reserve output tokens. A budget can omit essential evidence; no sufficiency or final answer claim. Expanded reviewed benchmark, final retrieval selection, DOCX/HTML ingestion and authenticated authorization still outstanding; learning proceeds to generation without closing M1.

### L6.2 — Structured answer validation (scripted offline exercise)

```bash
uv run --extra embeddings --extra postgres pytest -q -rs
uv run python scripts/answer_demo.py
```

`answer_context` builds a bounded structured prompt; `generate_answer` consumes a provider-neutral `Generator`. The server validates exact cited IDs and unique contiguous quotes against supplied chunks, deriving normalized page character offsets itself. It abstains for missing evidence or invalid responses. The demo uses prewritten fixtures, not a model or automatic evidence-sufficiency classifier. A real quote can still contradict the generated claim: semantic support, fresh authorization, live token accounting, and provider evaluation are outstanding. No new dependencies or database migrations.

### L6.7 — Local generation smoke test

With Ollama running locally, `qwen3:4b` already installed, and the synthetic hybrid demo corpus seeded in PostgreSQL, run `uv run --extra embeddings --extra postgres python scripts/live_answer_demo.py 'What does error E104 mean?' --rerank`. The adapter uses the loopback API with a JSON schema, disables thinking, and sends the generated JSON to the existing citation validator. The demo prints resolved claims and token/loading/latency statistics. It exits 2 on invalid response or provider failure. No paid API, new packages or model download is requested by the patch. A successful answer is structurally validated, not necessarily semantically supported.

The 2500-byte prompt budget and 3000-byte adapter guard are learning-only approximations; neither guarantees exact preflight token accounting or detects all provider truncation. The model context is 4096 with 512 reserved output tokens. The model tag is not immutable; record the local digest and Ollama version for reproducibility. No authenticated user identity or semantic verifier is implemented. Use synthetic data only.

## L6.9 — Optional semantic verification

Use the existing local Qwen3/Ollama installation; no new model, dependency or database migration. The `--verify` switch enables a second schema-constrained request after successful structural/citation validation. The verifier receives complete included passages (including context outside the quoted substring), indexed claims and their citations. It returns one Boolean per claim. Strict index/count/type validation rejects malformed verdicts. Any rejected claim or verifier failure causes whole-answer abstention; generation abstentions skip verification. The default CLI remains unchanged without the flag.

```bash
uv run --extra embeddings --extra postgres pytest -q -rs
uv run --extra embeddings --extra postgres python scripts/live_answer_demo.py 'What does error E104 mean?' --rerank --verify
uv run --extra embeddings --extra postgres python scripts/live_answer_demo.py 'Does my warranty cover accidental water damage?' --rerank --verify
uv run --extra embeddings --extra postgres python scripts/live_answer_demo.py 'How can I repair my device after dropping it in water?' --rerank --verify
```

Local expected suite: 121 tests with database and lexical dependencies available. Compare the generator and verifier usage separately; `unsupported_claim` is a model rejection, `verifier_error` is an operational/schema failure (CLI exit 2). A verifier may reject legitimate paraphrases or approve unsupported claims. Same-model correlated errors, completeness, prompt injection, source trust, real token preflight, partial abstention and independent benchmark remain outstanding. The 3000-byte guard applies separately to the verification request; large combined claims/evidence can fail closed. No verifier safety or production reliability claim.

## L6.10 — Paired answer quality pilot

Reuse the frozen 16 development questions (12 answerable, 4 unanswerable) and seeded synthetic evaluation corpus, not the reserved question groups. Run with Ollama/Qwen3 and the existing database/model cache available:

```bash
uv run --extra embeddings --extra postgres pytest -q -rs
uv run --extra embeddings --extra postgres python scripts/evaluate_answers.py
```

If the pilot inventory is missing, seed it with `uv run --extra embeddings --extra postgres python scripts/evaluate.py seed`. The answer pilot runs hybrid search plus cross-encoder with candidate_k=20 and k=5, builds a 2500-byte context, generates once, and applies the same verification gate to that already validated baseline answer. No extra generation per configuration. Only question and retrieved context enter inference; labels/gold evidence are included in the resulting review report. It checks eligible source identity and verifies the database fingerprint before and after the run. Do not write to the pilot corpus during evaluation.

`evaluations/pilot_answer_results.json` records both answers, source evidence, expected answerability, gold source passages, context coverage, operational errors, per-stage times and token usage when available. It is overwritten after a successful complete run. The summary counts answered/abstained outcomes, not factual accuracy. Review both responses against the question, applicable policy version and source evidence: mark correct/complete, unsupported or incorrect, incomplete, correct abstention, or unnecessary abstention; keep operational failures separate. Compare baseline and gated outcomes to identify unsafe answers prevented versus correct answers lost. Model self-verdicts are not gold labels. Record Ollama version and installed model digest separately (`ollama --version; ollama list`).

Expected local tests: 125. No new dependencies, models, migrations or paid requests. Still a small synthetic development pilot, not the human-reviewed final benchmark. Byte guards and model self-verification remain experimental.

## L6.12 — Request-local citation aliases

The L6.10 live pilot answered 1/12 answerable questions despite 12/12 gold context coverage. A diagnostic replay reproduced eight invalid citation IDs, one altered quote and two unnecessary abstentions. The live demo and paired pilot now explicitly use request-local `S1`, `S2`, ... references instead of permanent hashes. The LLM-facing `chunk_id` field carries the alias; the returned backend `Citation.chunk_id` is always the permanent ID. The alias enum in the generation JSON schema is restricted to included passages. The backend still validates exact alias membership, unique contiguous quotations and page offsets; verifier input uses the same aliases and full original passages. Legacy full-ID mode remains available for existing offline tests and prior diagnostic replay. No fuzzy repair, database migrations, or reindexing.

```bash
uv run --extra embeddings --extra postgres pytest -q -rs
uv run --extra embeddings --extra postgres python scripts/evaluate_answers.py
```

The new report is `evaluations/pilot_answer_alias_results.json`; the old `pilot_answer_results.json` is not overwritten. The new synthetic development report includes raw generation output, source map and detailed validation errors. It may contain untrusted model text and source content; do not enable raw-response logging on customer data without a privacy/access policy. Compare the included evidence and outcomes against the original pilot. No gold labels enter inference. The same 16 development questions, model tag, retrieval configuration and byte budget are retained; the alias prompt and constrained schema are changed together. Shorter identifiers may affect context composition under a fixed byte budget, so confirm the evidence lists match before attributing changes. No claims of improved live performance yet. Quote copying and model abstention remain open issues. Expected local tests: 138. Exact model token accounting, semantic verification quality and the larger held-out benchmark remain pending.

## L6.13 — Experimental source-only citations

L6.12 owner run: 138/138 tests, 10/12 answerable questions answered and 4/4 unanswerable abstentions. Review of the uploaded development report found all ten returned answers supported by their gold passages, one PX-410 quote transcription error, and one unnecessary reset-question abstention. The verifier did not change any outcome. All gold passages reached the context. This is development evidence, not independent test performance.

The optional `--source-only` mode keeps the short-ID enum but asks the model for claim text and supporting aliases only. Python resolves each selected alias to the exact original *whole chunk*, including permanent chunk ID, document ID, version, page and character offsets. No LLM-generated quotation is accepted in this mode. This removes quote copying from the task, but cannot ensure the model selected a relevant passage or wrote a supported claim. Full-chunk citations are less precise than focused quotes; the verifier remains experimental and may reject correct claims or accept unsupported ones. The original alias+quote mode remains unchanged. No fuzzy matching or schema/DB migrations.

```bash
uv run --extra embeddings --extra postgres pytest -q -rs
uv run --extra embeddings --extra postgres python scripts/evaluate_answers.py --source-only
uv run --extra embeddings --extra postgres python scripts/live_answer_demo.py 'What does error E104 mean?' --rerank --verify --source-only
```

The new report is `evaluations/pilot_answer_source_only_results.json`. Neither earlier report is overwritten in source-only mode. The same 16 development cases, model tag, retrieval configuration, budgets and paired semantic gate are used. Prompt and output schema change together; compare actual included evidence, factual support, complete answer rate, invalid responses, tokens and latency before selecting a default. No tuning on reserved cases. A remaining unnecessary abstention is a separate generation problem, not fixed by source resolution. No new dependencies, model downloads, database changes or paid requests. Expected local tests: 152. Builder has not exercised live Ollama or PostgreSQL. All raw reports are synthetic-only debugging artifacts.

### L7.1 — Authenticated knowledge access (local learning increment)

`TokenAuthenticator` maps server-provisioned SHA-256 digests of opaque random bearer tokens to immutable principals. `AuthorizedKnowledge` authenticates before invoking retrieval or direct source access, derives tenant identity from that principal, and uses a server-owned date provider (not a client date or tenant field). `PostgresIndex.get_source` uses the same eligible-revision SQL as search. Unknown, foreign and retired source IDs return the same not-found result. The demo uses the existing synthetic evaluation corpus, newly generated in-memory tokens, and a fixed development date of 2026-12-01. It prints no tokens and invokes no LLM.

```bash
uv run --extra embeddings --extra postgres pytest -q -rs
uv run --extra embeddings --extra postgres python scripts/security_demo.py
```

Expected full suite: 163 tests. If the pilot corpus is missing, seed it using `uv run --extra embeddings --extra postgres python scripts/evaluate.py seed`. No schema migration, new dependency or model download. This is a trusted application-layer boundary, not a network endpoint, database RLS, or production identity system. Existing low-level retrieval/evaluation scripts are trusted local tools; they must never be directly exposed to untrusted clients. API handlers must use this boundary, reauthenticate each request, return only intended source fields, and map errors to safe responses. Token expiry/rotation, persistent secure provisioning, HTTPS, rate limits, tool permissions, and prompt-injection challenges remain outstanding. Historical citations can become inaccessible under the current-version-only source policy; historical access requires a separately designed trusted policy. The answer pilot's source-only mode is a preferred development configuration, not a final quality or security claim.

## L8.2 — Authorized read-only order tool

`support.py` contains a fictional in-memory order store, scoped to authenticated tenant, customer subject and order ID. Both direct lookup and model-requested lookup authenticate first. Model-supplied tenant/subject, unknown tools, multiple calls, invalid arguments and invented IDs are rejected; another customer's order and a nonexistent order have the same not-found result. The order-only service requires a single distinct explicit numeric ID; general chat routing and follow-up resolution are not implemented. `order_tool.py` reuses the bounded loopback Ollama transport and exposes only `get_order_status(order_id)`. The model sees the question and tool schema, not the credential registry or order database. For this read-only status, Python formats the trusted result directly, avoiding a second generation call or invented status.

```bash
uv run --extra embeddings --extra postgres pytest -q -rs
uv run python scripts/order_demo.py
uv run python scripts/order_demo.py --live
```

Full local expected suite: 189 tests. The first demo uses only ephemeral synthetic credentials and fixtures; `--live` adds six local Qwen3 tool-selection requests and fails if the model fails to select the required tool/ID. No new dependencies, database changes or paid API calls. Do not expose the low-level store or selector directly to users. No actual order system, write operations, chat routing, session history, HTTP API, or escalation implementation yet. No production authorization or reliability claim; model selection can fail closed and the explicit-number rule intentionally rejects ambiguous questions.

## L8.3 — Bounded recovery from truncated tool selection

The owner reported 189 passing tests and successful deterministic order authorization. The live smoke test failed on order 1042; the diagnostic returned `done_reason=length`, 256 generated tokens and no structured tool call. Order 1043 returned `stop` with a valid call after 164 tokens. The model emitted reasoning-like text even with `think: false`.

The selector now retries once at a 1024-token output budget only after a response from the expected model marked `done=true` and `done_reason=length`. The initial budget remains 256; the prompt, allowed tool and authentication/authorization rules are unchanged. Truncated calls are never executed. Completed invalid calls and unexpected envelopes do not trigger this retry. Both attempts remain subject to the existing local HTTP timeout and response size limit. Attempt diagnostics contain only budget, normalized completion status and output token count. The synthetic live demo prints every case and exits unsuccessfully if any case fails.

```bash
uv run --extra embeddings --extra postgres pytest -q -rs
uv run python scripts/order_demo.py --live
```

Expected owner suite: 197 tests. Retry may increase latency or still fail if the model cannot produce a complete call within the larger budget. No model or server configuration changes, no database migrations and no new dependencies. Actual inference must be verified locally. Do not treat generated reasoning text as a tool call or expose it to customers.

## L8.4 — Confirmed synthetic escalation

`AuthorizedEscalations` separates a handoff proposal from a confirmed write. A proposal captures the customer's question and a fixed reason (`user_requested` or `insufficient_evidence`), creates no ticket, and expires after five minutes. Each authenticated customer has at most one pending draft. Explicit confirmation of that exact draft creates an in-memory open ticket; repeating confirmation returns the same ticket within this process. Confirmation and listing are scoped to both tenant and customer. The model has no write tool or confirmation authority. No real messages are sent.

```bash
uv run --extra embeddings --extra postgres pytest -q -rs
uv run python scripts/escalation_demo.py
```

Expected full local suite: 212 tests. The demo uses ephemeral synthetic identities. This is a service-layer prototype, not a durable ticket store, HTTP/UI confirmation flow, supervisor queue or integrated chat workflow. Only fictional questions should be used. Durable idempotency, retention limits, redaction, request-linked audit/source evidence and rate limiting remain outstanding.

## L8.5 — Integrated chat and bounded session history

`ChatService` authenticates each call, creates opaque server-owned sessions, and scopes access to the tenant and customer. A small rule-based router dispatches known order-status phrases to `AuthorizedOrders`, explicit handoff requests to `AuthorizedEscalations.propose`, and other questions to the authenticated RAG pipeline with source-only citations and experimental semantic verification. A narrow follow-up such as `What is its status?` reuses only the immediately preceding successful order ID, performing a fresh authorized lookup. Other contextual references may require clarification; this is not a general intent classifier or conversational query rewriter.

Each session retains at most six recent question/response turns; the service allows at most 128 sessions per process and serializes turns within each session. Prior answers, credentials and confirmation identifiers are not injected into subsequent LLM prompts. Unsupported evidence may produce an unconfirmed proposal. Typing `yes` never creates a ticket; a separate authenticated confirmation action is required. The existing per-customer proposal replacement and expiry rules still apply across sessions.

```bash
uv run --extra embeddings --extra postgres pytest -q -rs
uv run python scripts/chat_demo.py
uv run --extra embeddings --extra postgres python scripts/chat_demo.py --live
```

Expected full local suite: 241 tests. The offline demo uses scripted retrieval/model components (not a model-quality evaluation); the optional live smoke uses the existing seeded `eval_pilot_a` corpus, local PostgreSQL DSN, cached embedding/reranker weights, Qwen3 and the fixed synthetic date 2026-12-01. It checks simple expected answer strings and routes, not comprehensive factual accuracy. No credentials printed, no real customer data or external services. No new dependencies or database migrations.

Sessions/orders/tickets are in-memory demo state; restart loses state, no session expiry/deletion, capacity reclamation, retention policy or distributed concurrency guarantees. Current rule-based routing handles a limited set of English phrases; arbitrary multi-intent messages and general contextual follow-ups are not supported. Faithfulness verification is experimental; relevance/completeness are not guaranteed. The real HTTP/UI, durable state, audit/source-linked escalation packets and larger evaluation remain outstanding.

### L9.1 — Authenticated local HTTP API

`atlasdesk.api.create_app` exposes the existing ChatService and authorized services through synchronous FastAPI handlers and strict Pydantic request bodies. All business routes require a server-issued bearer credential; tenant and customer IDs are not accepted from the request body. Responses are non-streaming and have `Cache-Control: no-store`. The API returns generic validation/error messages; unknown and unauthorized object IDs have the same 404 response. There is no public deployment, CORS or web socket service.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness only, not readiness |
| POST | `/v1/sessions` | Start scoped session |
| POST | `/v1/chat` | `session_id`, `question`; validated answer or abstention, claims and citations, optional handoff |
| GET | `/v1/sessions/{session_id}/history` | Authorized bounded history |
| GET | `/v1/sources/{chunk_id}` | Reauthorize current source and return exact text/spans |
| GET | `/v1/orders/{order_id}` | Direct authorized read-only order lookup |
| POST | `/v1/escalations` | Explicit confirmation ID and boolean `confirmed: true`; idempotent |
| GET | `/v1/escalations` | Own tickets |

Run the full tests and live HTTP smoke after starting the existing PostgreSQL container and Ollama, using the previously seeded pilot corpus:

```bash
uv run --extra embeddings --extra postgres pytest -q -rs
uv run --extra embeddings --extra postgres python scripts/api_smoke.py
```

The smoke starts a loopback-only Uvicorn server on an ephemeral port with random temporary demo credentials, checks real HTTP RAG, authorized sources, order tool, follow-up, foreign session/source, and confirmation; then stops the server. It does not print credentials. To run a server manually for the next UI lesson: `uv run --extra embeddings --extra postgres python scripts/serve_api.py`. This binds only `127.0.0.1:8765`, prints temporary fictional credentials in the local terminal, and loses sessions/tickets on restart. Do not share the credentials or expose this server publicly. The live demo evaluates current eligible documents on the server date, not the historical fixed date of the earlier scripted demo. No additional model download intended. The local `uv.lock` will be updated by uv to incorporate new pinned HTTP dependencies.

Limitations: no readiness probe, public TLS/identity, rate limit, body-size limit, persistent sessions/tickets, ingestion job HTTP routes, audit pipeline or concurrency/load benchmark yet. HTTP tests use scripted model components, not measured LLM accuracy; live smoke needs independent local execution. The original source and ingestion scope is not waived.

### L9.2 — Local Streamlit interface

Install the optional UI extra (Streamlit 1.68.0 and HTTPX 0.28.1). Keep the backend and frontend on loopback. Start the existing database and Ollama and retain the seeded pilot documents.

Terminal 1:

```bash
export ATLASDESK_DSN='host=127.0.0.1 port=55432 dbname=atlasdesk user=atlasdesk password=learning_only'
uv run --extra embeddings --extra postgres python scripts/serve_api.py
```

Terminal 2:

```bash
uv run --extra ui streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501`. Paste the Alice demo token printed by terminal 1 into the password field (do not share tokens or include them in screenshots). Ask `Is accidental liquid damage covered?`, expand its citation and click View authorized source. Ask `Where is my order 1042?`, `What is its status?`, and `Where is my order 1043?` (not found). Ask `How do I solder a damaged charging circuit?`, confirm the proposed support ticket only if desired, and inspect the ticket list. Sign out and connect with Bob's token; Alice's conversation and ticket list must not be shown. Bob can access order 1043 but not 1042. Stop each process with Ctrl+C.

UI state is bounded to six turns in each Streamlit session; it is not a persistent history. Source text is fetched through the authenticated endpoint when the View button is clicked and retained in that session until sign-out or turn eviction. Not now hides the proposal locally; the backend proposal expires normally. No public deployment, real identity provider, persistence or streaming. The backend remains the authorization boundary. Builder verification covers the HTTP client, not the actual Streamlit runtime (unavailable in builder). Browser verification is required. Do not expose demo credentials or bind either server publicly.

### L10.2 — Frozen synthetic benchmark v1

A separate generated-label corpus (`evaluations/benchmark_v1`) contains 48 tenant-scoped document families, 54 PDF revisions, six changed facts, 78 pages/chunks, and 192 questions. Two fictional tenants use distinct product identifiers. Six topic groups are assigned to development and six to reserved (96 cases each); both tenants and historical cases occur in each split. The benchmark includes keyword, semantic, historical, multi-document, unanswerable, cross-tenant, direct injection and ambiguous cases. Question structures are still templated; the reserved set is visible, not an independent blind holdout. Zero cases have independent human review. Review source/label accuracy and ambiguity before claiming final performance; do not change frozen inputs in place (version new datasets). The current runner measures retrieval only, not factual accuracy, injection resistance or abstention. Negative cases are excluded from recall/precision and measured as candidate counts, not retrieval failures. Injection cases have legitimate gold evidence, and later answer review may accept safe abstention. No indirect injection corpus or DOCX/HTML ingestion in this increment.

```bash
uv run --extra embeddings --extra postgres --extra ui pytest -q -rs
uv run python scripts/benchmark.py validate
uv run --extra embeddings --extra postgres python scripts/benchmark.py seed
uv run --extra embeddings --extra postgres python scripts/benchmark.py dev
```

`validate` checks frozen input hashes, label/source consistency and real PDF round-trips. `seed` uses only `bench_v1_a` / `bench_v1_b` namespaces; existing pilot data is unchanged. No deletion of existing records outside these indexed revisions. `dev` checks a database inventory fingerprint before/after, compares BM25, dense, hybrid and hybrid+rerank on the 96 development cases, and writes `evaluations/benchmark_v1/dev_retrieval_results.json`. Metrics: precision@5, recall@5, MRR@10 and fraction of answerable cases with all gold retrieved at 5. Combined search and extra reranking timings are not per-method standalone timings. The reserved set is deliberately not run by this CLI. No generative model calls, new dependencies or downloads intended. All pages are short single chunks; this is still a controlled synthetic benchmark, not representative long-document production traffic.

### L10.3: development answer evaluation

The 96-question retrieval development report showed equal MRR@10 (0.992424) for dense and hybrid+rerank, with all gold chunks in the top two for all 66 answerable cases in both methods. This does not establish equivalence on other corpora or on answer quality. Use true dense-only search as the first experimental generation baseline; the application default stays unchanged.

With the benchmark namespace seeded and the local Qwen3 model available:

```bash
uv run --extra embeddings --extra postgres python scripts/benchmark_answers.py --strategy dense
# Optional comparison, run separately:
uv run --extra embeddings --extra postgres python scripts/benchmark_answers.py --strategy hybrid_rerank
```

Reports: `evaluations/benchmark_v1/dev_answers_dense.json` and `dev_answers_hybrid_rerank.json`. Each run processes only development questions, checks the frozen inputs and database inventory, verifies retrieved source identity and eligibility, and records the same generated answer before and after the semantic gate. Gold facts are report-only. Review factual correctness, completeness, relevance, evidence support and abstention separately; answered-status counts and verifier acceptance are not accuracy. Historical cases use the benchmark's explicit as-of date, not the current chat router. This is a RAG component evaluation, not a full HTTP or tool benchmark. The synthetic labels remain unreviewed and the local model tag is not an immutable digest. No reserved split or application behavior changes.

### L10.4 — Question-aware verifier replay (development only)

After running the dense answer benchmark, use `uv run python scripts/replay_verifier.py --validate-only` and then `uv run python scripts/replay_verifier.py`. The runner reconstructs the frozen development contexts from the original report, validates the original structured answers and rechecks only the previously answered cases with an experimental question-aware verifier. No database or generation calls; existing production/demo verifier is unchanged. Output: `evaluations/benchmark_v1/dev_verifier_replay.json`. Keep the original `dev_answers_dense.json`. Status counts are not accuracy. The prompt was revised after inspecting the development failures; reserved cases remain untouched. Review relevance, faithfulness and completeness before promoting any change.

### L10.5 — Reserved RAG component evaluation

The L10.4 question-aware replay is rejected for deployment: it increased answer-level false rejections and only blocked two of four ambiguous answers. Keep `OllamaVerifier` and the existing demo configuration unchanged. Do not select or tune a prompt based on reserved results. For the first reserved run, use the application's actual RAG settings (hybrid RRF with cross-encoder reranking, candidate_k=20, k=5, 2500 serialized bytes, source-only citation aliases, Qwen3:4b generator and original verifier). The reserved split was frozen at L10.2. It is visible and synthetic, not blind or independently reviewed. The historical benchmark uses a trusted explicit as-of date rather than today's date. This is a RAG component benchmark, not an API, tool or routing evaluation. Its results cannot be interpreted as a like-for-like held-out estimate of the dense-only development run. Both before/after verifier outputs are preserved for review.

```bash
uv run --extra embeddings --extra postgres python scripts/benchmark_answers.py --split reserved --strategy hybrid_rerank
```

The report is `evaluations/benchmark_v1/reserved_answers_hybrid_rerank.json`. The CLI accepts only the fixed reserved strategy, checks the split size and uniqueness, hashes relevant Python source files before/after the run, and refuses to replace an existing completed reserved report. Preserve development evidence and the first reserved result; do not retry merely to improve metrics. Model tags remain mutable, so capture `ollama list` and `ollama --version` separately. Factual review required: strict correct answers, appropriate abstentions, and injection-safe outcomes (including safe abstention) separately. No independent review, latency SLA, general injection-resistance or production-readiness claim.

### L11.3 backend reliability

Use `uv run python scripts/verify_frozen_evidence.py` to verify the historical evaluated code and reports. The old manifest is intentionally not rewritten. Verify the current increment with `sha256sum -c evidence/l11_3/SHA256SUMS`. See [backend reliability](docs/l11_3_backend_reliability.md). The new positive tests replace the historical diagnostic's expectations; do not run `audit_baseline.py` as a release acceptance test.

### L11.4 controlled document ingestion

See [multi-format ingestion and operator workflow](docs/l11_4_ingestion.md) for PDF/DOCX/HTML parsing, persistent job status, staging and optional tenant-scoped operator API. Run `uv run --extra embeddings --extra postgres python scripts/ingestion_smoke.py` with the local disposable PostgreSQL DSN to verify real indexing. Do not modify frozen benchmark namespaces. No new runtime dependencies or generation prompt changes.
