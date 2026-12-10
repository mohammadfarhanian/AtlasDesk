# AtlasDesk — evidence-grounded support chatbot

A local, multi-tenant RAG portfolio prototype with versioned document ingestion, hybrid retrieval, reranking, structured citations, explicit refusal, authorized order lookup and confirmed fictional support tickets. Built with Python, PostgreSQL/pgvector, MiniLM, Qwen3 through Ollama, FastAPI and Streamlit. **Not a production service.** No real customer data or external ticket delivery.

## Architecture

```mermaid
flowchart LR
    D[PDF / DOCX / HTML] --> I[Controlled ingestion and versioning]
    I --> P[(PostgreSQL + pgvector)]
    U[Streamlit] --> A[FastAPI + authentication]
    A --> R[Authorized retrieval]
    P --> R
    R --> H[BM25 + dense + reranking]
    H --> C[Bounded evidence context]
    C --> G[Local Qwen3 generation]
    G --> V[Structural and semantic verification]
    V --> A
    A --> O[Read-only mock orders]
    A --> T[Confirmed fictional tickets]
    T --> S[(Local SQLite state)]
```

## Measured results (historical evaluated snapshot)

54 synthetic PDF revisions, 48 tenant-scoped document families, 78 chunks, 192 templated questions (96 development / 96 reserved). On 96 reserved questions, hybrid+rerank and the original verifier produced **82/96 strict desired outcomes (85.42%)** by assistant review, 66/66 complete gold contexts, 27/30 expected negative-case abstentions, and zero operational failures. Baseline without semantic verification: 85/96 (88.54%). Median 2.50 s, p95 3.95 s component latency on the owner's RTX 4050 laptop, not an HTTP SLA. The verifier caught errors but also rejected correct answers; three ambiguous cases received guessed answers. No independently human-reviewed labels. See [evaluation evidence](docs/release_evaluation.md) and [raw reports](evidence/benchmark_v1/).

## Local quickstart (Linux x86_64, Python 3.12, uv, Docker Compose)

The repository must include the owner's `uv.lock` before public release. The following use a fresh, separate DB port 55433 (not the previous development database). Local fictional credentials are not production secrets. Do not bind these services to public interfaces.

```bash
uv sync --frozen --extra embeddings --extra postgres --extra ui
docker compose -p atlasdesk-release up -d --wait
export ATLASDESK_DSN='host=127.0.0.1 port=55433 dbname=atlasdesk user=atlasdesk password=learning_only'
export ATLASDESK_TEST_DSN="$ATLASDESK_DSN"
uv run --frozen --extra embeddings --extra postgres --extra ui pytest -q -rs --junitxml=release-results.xml
uv run --frozen python scripts/check_test_report.py release-results.xml
uv run --frozen python scripts/verify_frozen_evidence.py
```

Live demo requires cached pinned MiniLM embedding and cross-encoder models, and a running local Ollama with `qwen3:4b` (evaluated ID prefix `359d7dd4bcda`, Ollama 0.40.21). For new machines, explicitly approve downloads and see [release runbook](docs/release_runbook.md). Then:

```bash
uv run --frozen --extra embeddings --extra postgres python scripts/evaluate.py seed
uv run --frozen --extra embeddings --extra postgres python scripts/ingestion_smoke.py
uv run --frozen --extra embeddings --extra postgres python scripts/api_smoke.py
uv run --frozen --extra embeddings --extra postgres python scripts/serve_api.py
```

In another terminal:

```bash
uv run --frozen --extra ui streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8501, use Alice's temporary token printed in the API terminal (do not publish it). Try `Is accidental liquid damage covered?`, `Where is my order 1042?`, `Where is my order 1043?` (not found), `How do I solder a damaged charging circuit?` (abstention, explicit ticket confirmation). API liveness/readiness: http://127.0.0.1:8765/health and /ready. Sign out to close the session. Stop services with Ctrl+C and `docker compose -p atlasdesk-release down` (retains volume).

## Scope and limitations

- Application-layer tenant/customer authorization, not enterprise identity or database RLS; no public hosting, TLS, penetration/load testing or security guarantee.
- Controlled local ingestion; DOCX/HTML citations are logical sections. Exact dense scan and Python BM25, not scalable full-text/ANN indexing. Historical version selection exists in evaluation and storage; current chat does not infer a historical effective date.
- Original semantic verifier kept as conservative demo despite documented quality trade-offs. No tuning on reserved questions. Current runtime has since received backend/ingestion fixes; old metrics belong to the frozen snapshot.
- Session history is in memory. Confirmed tickets and limited HTTP response audit records are local SQLite only; no human delivery, enterprise audit controls or operational SLA. Ticket data includes fictional question text. See runbook for reset and privacy.
- Full original MMD gates (independent review, broader adversarial/load evaluation, owner approval, etc.) remain open. CI and fresh install must be verified before calling the portfolio release complete.

[Release runbook](docs/release_runbook.md) · [Quality audit](docs/quality_audit.md) · [Decisions](docs/decisions.md) · [Learning history](docs/learning_history.md)
