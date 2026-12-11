# AtlasDesk — evidence-grounded customer support

AtlasDesk is a Python RAG portfolio prototype for customer support teams that need answers grounded in their own versioned policies and manuals. It combines document search, source-backed answers, customer-scoped order lookup and explicitly confirmed support tickets. All included business data is fictional.

[**Try the hosted demo**](https://huggingface.co/spaces/mohammad-luci/AtlasDesk-Demo) · [Evaluation](docs/release_evaluation.md) · [Local setup and operations](docs/release_runbook.md)

The hosted Gradio demo accepts sample or pasted document text and runs a separate Qwen3 inference configuration on Hugging Face ZeroGPU. It does not expose the full local database, order or ticket workflows. Free GPU quotas may limit access. Use non-sensitive text only; the local benchmark below does not measure the hosted demo.

## Architecture

```mermaid
flowchart LR
    D[PDF / DOCX / HTML] --> I[Controlled ingestion and versioning]
    I --> P[(PostgreSQL + pgvector)]
    U[Streamlit] --> A[FastAPI + authentication]
    A --> R[Authorized retrieval]
    P --> R
    R --> H[BM25 + dense / RRF + cross-encoder]
    H --> C[Bounded evidence context]
    C --> G[Qwen3 via Ollama]
    G --> V[Citation validation + semantic gate]
    V --> A
    A --> O[Read-only mock orders]
    A --> T[Confirmed fictional tickets]
    T --> S[(SQLite state and audit)]
```

- **Ingestion:** controlled PDF, DOCX and HTML parsing, SHA-256 checksums, character windows and effective-dated revisions. PostgreSQL transactions preserve prior revisions when indexing fails.
- **Retrieval:** authorization and effective-date filtering before scoring; MiniLM embeddings, BM25 keyword search, reciprocal rank fusion and a cross-encoder reranker. Exact search keeps the local experiments reproducible; it is not an ANN or large-scale full-text service.
- **Answers:** bounded context, structured JSON, deterministic source/span checks, a separate semantic verification call and citation revalidation before returning a response. Insufficient evidence leads to abstention, not an unsupported fallback.
- **Support workflows:** scoped order lookup, bounded session history, explicit consent and persistent idempotent fictional tickets. Request IDs, bounded request bodies, readiness checks and limited audit records support local troubleshooting.

## Evaluation and quality

Historical local run: 54 synthetic PDF revisions, 192 templated questions (96 development, 96 reserved), assistant-reviewed judgments. The reserved run used hybrid retrieval + reranking with five final passages.

| Reserved outcome | Structural validation only | With semantic verifier |
|---|---:|---:|
| Strict desired outcomes | 85/96 (88.54%) | 82/96 (85.42%) |
| Correct complete answerable cases | 58/66 | 55/66 |
| Correct negative-case abstentions | 27/30 | 27/30 |
| Complete gold context | 66/66 | 66/66 |

Median measured pipeline latency: **2.50 s**, p95 **3.95 s** on an RTX 4050 laptop, not an HTTP SLA. The verifier caught some errors but also rejected supported answers; it did not improve overall strict accuracy. No independently human-reviewed labels. Metrics belong to the [frozen evaluated snapshot](evidence/benchmark_v1/), not subsequent code or hosted inference.

The December 10, 2026 local release passed 360 automated tests with zero failures/skips, fresh PostgreSQL and live HTTP/LLM smoke checks. [Release acceptance](evidence/release/local_acceptance.md) · [Baseline CI](https://github.com/mohammadfarhanian/AtlasDesk/actions/runs/48535014554).

## Run locally

Requirements: Linux x86_64, Python 3.12, uv, Docker Compose, local Ollama and cached embedding/reranker weights. Docker provisions PostgreSQL only. Model downloads and setup instructions are in the [runbook](docs/release_runbook.md).

```bash
git clone https://github.com/mohammadfarhanian/AtlasDesk.git
cd AtlasDesk
uv sync --frozen --extra embeddings --extra postgres --extra ui
docker compose -p atlasdesk-release up -d --wait
export ATLASDESK_DSN='host=127.0.0.1 port=55433 dbname=atlasdesk user=atlasdesk password=learning_only'
uv run --frozen --extra embeddings --extra postgres python scripts/evaluate.py seed
uv run --frozen --extra embeddings --extra postgres python scripts/serve_api.py
```

In another terminal, from the repository root:

```bash
uv run --frozen --extra ui streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open <http://127.0.0.1:8501> and use Alice's temporary token from the running backend. Try a liquid-damage warranty question, order 1042 (shipped), order 1043 (inaccessible), or an unsupported repair question. Confirm a fictional support ticket and reconnect to view it. Keep tokens and state private.

## Verify and explore

```bash
export ATLASDESK_TEST_DSN='host=127.0.0.1 port=55433 dbname=atlasdesk user=atlasdesk password=learning_only'
uv run --frozen --extra postgres pytest -q -rs --junitxml=release-results.xml
uv run --frozen python scripts/check_test_report.py release-results.xml
uv run --frozen python scripts/verify_frozen_evidence.py
```

| Location | Purpose |
|---|---|
| `src/atlasdesk/` | Application, retrieval, generation, security and storage |
| `app.py` | Local Streamlit interface |
| `scripts/` | Operational commands, smoke tests and reproducible evaluation |
| `tests/` | Unit, HTTP and PostgreSQL regression tests |
| `evaluations/` | Synthetic inputs and pilot experiments |
| `evidence/` | Frozen benchmark and release evidence |
| `docs/` | Evaluation, operations and technical design notes |

## Limitations

Local prototype, not an internet-facing production service. Application-layer authorization is not enterprise identity or database RLS; there is no real ticket delivery, durable conversation history or production security/load validation. Ingestion trusts a local operator and does not sandbox arbitrary hostile documents. Character chunking, exact search, limited contextual follow-ups and a small synthetic benchmark constrain quality and scale. The full local service and hosted demo have different architectures and model configurations. See [design and limitations](docs/design.md) for details and upstream model references.
