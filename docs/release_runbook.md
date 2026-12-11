# Local setup and operations

## Models and dependencies

Use the committed `uv.lock`: `uv lock --check` and `uv sync --frozen --extra embeddings --extra postgres --extra ui`. The supported environment is Linux x86_64 with Python 3.12. Download the pinned embedding/reranker snapshots only if missing (requires network access):

```bash
uv run --frozen --extra embeddings python -c 'from huggingface_hub import snapshot_download; from atlasdesk.dense import MiniLMEmbedder; from atlasdesk.advanced import MiniLMReranker; snapshot_download(MiniLMEmbedder.spec.name, revision=MiniLMEmbedder.spec.revision); snapshot_download(MiniLMReranker.name, revision=MiniLMReranker.revision)'
```

Install [Ollama](https://ollama.com/) separately, start its local server and obtain `qwen3:4b` (`ollama pull qwen3:4b`). This is a multi-GB download. Check `ollama list`; historical readiness expects ID prefix `359d7dd4bcda`. A different model digest is a different configuration; do not change the readiness expectation blindly or assign historical metrics to new weights. Models are loaded from the local cache; no paid API or external service is required for local inference after setup. Docker Compose provisions the database only.

Follow the [README quickstart](../README.md#run-locally). Keep backend port 8765 and Streamlit port 8501 on loopback. The launcher reserves the port and verifies credentials against the running listener before printing them. Keep it running; tokens rotate on restart. If login fails, run `uv run --frozen python scripts/check_login.py` and compare the token fingerprint against the printed one. Do not share tokens.

## Controlled document ingestion

Stage regular PDF, DOCX or HTML files under a private `<root>/<tenant>/<filename>` directory. Initialize PostgreSQL using the pilot seed first. Never write into frozen `bench_v1_*` namespaces. Example, from the repo root after configuring `ATLASDESK_DSN`:

```bash
mkdir -p -m 700 ~/atlasdesk-ingest/eval_pilot_a ~/atlasdesk-ingest/eval_pilot_b
printf '<p>Demo replacement policy: 14 days.</p>\n' > ~/atlasdesk-ingest/eval_pilot_a/demo.html
uv run --frozen --extra embeddings --extra postgres python scripts/ingest.py \
  --root ~/atlasdesk-ingest --jobs ~/atlasdesk-ingest/jobs.sqlite --tenant eval_pilot_a \
  index demo.html demo_replacement 1 2026-01-01
```

Repeat the same flags with `status JOB_ID` to read the durable job result. To update a policy, submit a new version. Identical revision reindexing is supported. If an operation is interrupted, inspect the index before retrying; the job record may remain `processing` because the two databases do not share an atomic commit. Stop the API and **all** ingestion writers using this jobs DB. Use the same CLI flags with `recover JOB_ID --confirm-offline` to record the interrupted state. It records `interrupted` / `index_commit_unknown`, not a successful write or a rollback. The operator must independently reconcile PostgreSQL and decide whether to retry. Recovery never modifies the index and is not exposed as an HTTP write. No automatic startup recovery. One writer process only (CLI or API), and archive/rotate the job DB offline at its 1,000-row cap. No remote file upload or URL fetch.

Optional metadata endpoints are enabled by setting **both** `ATLASDESK_INGEST_ROOT` and `ATLASDESK_INGEST_JOBS` to private absolute paths before starting the API. Operator tokens are separate from customer tokens. `POST /v1/documents` accepts filename, document_id, version and effective_from (`YYYY-MM-DD`); `GET /v1/jobs/{id}` is scoped to the operator tenant. Files must already be staged. Limits include 2 MiB raw file, 8 MiB declared expanded DOCX archive, 250 ZIP members, 200 units, 60,000 normalized characters and 256 chunks. Parsers are for controlled documents only, not a hostile-file sandbox; DOCX tables/layout and HTML CSS rendering are limited. PDF source units are pages; other formats use normalized text units.

## Persistent state and privacy

The server defaults to `.local/atlasdesk.sqlite3`; override with `ATLASDESK_STATE_DB`. It stores five-minute pending drafts and explicitly confirmed tickets with tenant/customer ownership. Tickets survive reconnects and restarts. The cap is 1,000 draft/ticket rows; expired drafts are pruned on propose. Confirmed records require operator archival/reset; no automated erasure. Use fictional data only; the SQLite file is not encrypted. Never publish state, tokens or staging directories.

Automatic insufficient-evidence handoffs store attempted source IDs and a failure reason. Source IDs can become stale. There is no supervisor role/API or external delivery. A trusted local operator can inspect audit counts with `uv run --frozen python scripts/inspect_state.py`, or a fictional ticket with `--ticket T-...`. Do not expose this command remotely. To reset, stop the API and privately back up or remove the DB.

Audit records contain timestamp, request ID, normalized route, HTTP method and response status, retained to 10,000 rows. They omit raw paths, credentials, query/body and customer ID. Best-effort response-start logging cannot capture every disconnect or failure; write errors do not roll back business actions. It is not a transactional audit ledger.

## Verification

The [baseline acceptance record](../evidence/release/local_acceptance.md) and [CI run](https://github.com/mohammadfarhanian/AtlasDesk/actions/runs/48535014554) document the December 10 release. Run current checks after any change. With the Compose database running and `ATLASDESK_DSN`/`ATLASDESK_TEST_DSN` set as in the README:

```bash
uv run --frozen --extra embeddings --extra postgres --extra ui pytest -q -rs --junitxml=release-results.xml
uv run --frozen python scripts/check_test_report.py release-results.xml
uv run --frozen python scripts/verify_frozen_evidence.py
uv run --frozen python scripts/state_smoke.py
unset ATLASDESK_STATE_DB
uv run --frozen --extra embeddings --extra postgres python scripts/evaluate.py seed
uv run --frozen --extra embeddings --extra postgres python scripts/ingestion_smoke.py
uv run --frozen --extra embeddings --extra postgres python scripts/api_smoke.py
```

CI runs unit and real database tests with deterministic fixtures, not a live Ollama or model-download test. Readiness is a bounded dependency probe, not full inference validation. Browser checks: sign in, open a citation, verify scoped order and follow-up, confirm a ticket, reconnect and verify it remains. Stop servers with Ctrl+C; `docker compose -p atlasdesk-release down` retains the DB volume. Do not use `down -v` unless you intend to delete that database.

For frozen evaluation verification and reproducible experiment commands, see [evaluation](release_evaluation.md). Production-scale load, independent human review and external support delivery are not demonstrated.
