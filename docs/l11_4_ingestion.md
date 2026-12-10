# L11.4 — Controlled multi-format ingestion

## Scope

PDF, DOCX and UTF-8 HTML/HTM can be indexed through the same Page/Chunk and PostgreSQL revision contract. Existing PDF benchmark parsing, retrieval, model prompts and frozen evaluation artifacts are unchanged. The new importer uses pypdf and Python's standard-library ZIP/XML/HTML/SQLite support; no new dependencies. PDF unit numbers are physical PDF pages; DOCX unit numbers are nonempty body paragraphs (including table-cell paragraphs); HTML units are nonempty normalized text blocks. For compatibility the stored field remains `page_number`; offsets refer to normalized unit text, not byte offsets or rendered layout. The UI labels these as source units and distinguishes PDF pages from text units.

## Trusted local operator flow

The operator manually stages regular files in `<root>/<tenant>/<filename>`. The root and job database must be in private operator-controlled directories, not writable by customers. Do not put credentials, real customer documents, or staging directories in Git. For a live demo use the existing `eval_pilot_a` and `eval_pilot_b` namespaces. Do not add documents to the frozen `bench_v1_*` namespaces. The CLI trusts the local OS operator; it does not authenticate a remote user. Initialize the PostgreSQL schema first (e.g. the existing pilot seed). Example:

```bash
mkdir -p -m 700 ~/atlasdesk-ingest/eval_pilot_a ~/atlasdesk-ingest/eval_pilot_b
printf '<p>Demo replacement policy: 14 days.</p>\n' > ~/atlasdesk-ingest/eval_pilot_a/demo.html
uv run --extra embeddings --extra postgres python scripts/ingest.py \
  --root ~/atlasdesk-ingest --jobs ~/atlasdesk-ingest/jobs.sqlite --tenant eval_pilot_a \
  index demo.html demo_replacement 1 2026-01-01
```

The result includes `job_id`, `status`, SHA-256, source-unit and chunk counts, and a sanitized error code if failed. To inspect an existing record, repeat the root/jobs/tenant flags with `status JOB_ID` instead of `index ...`. To change content or effective date, submit a new version. Existing revision rules apply; a failed write preserves the previous indexed revision. Reindexing identical bytes with identical revision identity is allowed. The status survives service restart; no source text or credentials in the job database. A process killed mid-job leaves `processing`; inspect the index before a manual retry. SQLite status and PostgreSQL indexing are not a distributed atomic transaction. Jobs are synchronous, not background workers, and capped at 1000 records per database; a trusted operator must archive/rotate the database offline when full. Run a single writer process (CLI or API, not both simultaneously).

### Optional HTTP metadata endpoints

The existing local `scripts/serve_api.py` enables ingestion only when **both** `ATLASDESK_INGEST_ROOT` and `ATLASDESK_INGEST_JOBS` are set. Use absolute paths; the root must already exist. Two additional temporary operator tokens are printed in the terminal. Never paste them into reports or commit them. Ordinary customer tokens cannot ingest or inspect jobs; operator tokens cannot chat. Tenant is derived from the operator credential, never supplied in JSON. `POST /v1/documents` accepts `{ "filename": "demo.html", "document_id": "demo_replacement", "version": 1, "effective_from": "2026-01-01" }`, returns HTTP 201 and `ingestion_job_id` plus final `status` (including `failed`). `GET /v1/jobs/{id}` returns status and metadata only for the operator's tenant; other tenants return 404. Invalid metadata/duplicate JSON keys return 422, concurrent submission/capacity 503. Files are staged out-of-band; no multipart upload, arbitrary path or URL fetch, queue worker, or admin UI. The 16 KiB HTTP metadata limit remains. Indexing uses a separate MiniLM instance from chat. Local-only; do not expose this service publicly.

## Bounds and limitations

2 MiB raw file; 8 MiB declared expanded DOCX archive; 250 ZIP members; 200 text units; 60,000 normalized characters; 256 chunks. Reject nonregular/symlink files, traversal names, unsupported extensions, empty or encrypted PDFs, DOCX macros, XML DTD/entity declarations and several unsupported DOCX structures. HTML parser ignores scripts, styles, head, template, explicit hidden/aria-hidden nodes and other selected non-content elements; it is not a browser or CSS renderer. DOCX does not render headers, footnotes, layout, images or complex structures; cell relationships can be lost when split. PDF size/page/text checks are not a decompression sandbox or hard CPU deadline. Only controlled synthetic files are supported; production ingestion needs isolated worker, malware checks, stricter resource/time limits and robust format validation. Prompt injection inside extracted visible text remains untrusted source data.

## Verification

`pytest -q -rs` includes parser, persistence, failed-job, tenant authorization, duplicate JSON, path and symlink tests and two real-PostgreSQL regressions. `scripts/ingestion_smoke.py` uses actual cached MiniLM and PostgreSQL in a temporary isolated schema, verifies all three formats and authorized source lookups, and removes that schema at exit. It is not a ranking benchmark or a live LLM test. No production data. The builder could not run PostgreSQL/MiniLM; owner verification pending. Historical evidence remains independently verifiable via `scripts/verify_frozen_evidence.py`.

## Residual release gaps

AD-02 implementation now present, pending local integration verification. Metadata/job endpoints implemented with staged local files rather than public uploads; no background queue or admin UI. Durable support tickets, audit event storage/source-linked handoff packet, independent human review and clean release/CI remain open. No scope waiver implied. Historical evaluation applies to the archived RAG configuration/code, not a new end-to-end benchmark of this importer.
