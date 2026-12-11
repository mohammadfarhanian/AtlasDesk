# Design decisions and limitations

## Boundaries

- PostgreSQL stores normalized source spans, effective-dated document revisions and 384-dimensional embeddings. Revision identity and model compatibility are validated before ranking. BM25 is rebuilt from the eligible corpus per request; dense retrieval is exact. RRF combines ranks, not confidence scores. A cross-encoder scores the shortlisted pairs.
- Retrieval authorization derives tenant and customer identities from server credentials. Direct source and order access recheck ownership. Sessions are bounded, expire after 30 minutes idle and close explicitly. Citation revalidation reduces stale-source races but cannot guarantee that a source stays current after a response.
- Generation uses Qwen3 with source-only references; the backend resolves citations to source spans. The semantic gate evaluates all claims and fails closed. It does not establish truth or relevance with certainty. The historical verifier reduced strict accuracy; the gate is an intentional experimental trade-off. Model, prompt and retrieval changes require separately labeled evaluation.
- The narrow order selector intentionally demonstrates LLM tool selection; the server independently validates the single explicit order ID and ownership. No model executes writes. Ticket creation requires explicit confirmation, is idempotent and uses local SQLite. No external support platform receives tickets.
- API requests are bounded to 16 KiB, and chat work has bounded admission. The current backend is loopback-only, uses temporary fictional tokens and has no production identity system, TLS, per-tenant quota or penetration/load validation. Best-effort audit records are not a transactional audit ledger.
- Character-based chunking preserves source offsets. DOCX and HTML have logical source units rather than physical pages. Current RAG chat uses the current effective date; historical lookup is available at the storage/evaluation layer, not automatically inferred from customer dates.
- SQLite ingestion status and PostgreSQL indexing are separate transactions. A process killed mid-job can leave `processing` even if the index committed. Run one producer (CLI or API), inspect the index before retry, and archive/rotate jobs offline at capacity. No background job queue.
- Sessions are in memory; confirmed tickets and limited audit records persist locally. Source IDs in escalation records may later be retired. No supervisor interface or automatic erasure workflow.

## Scope and next steps

Semantic/token-aware chunking, contextual question rewriting, persistent lexical/ANN indexes, independent human evaluation and production security are deliberately outside the cleanup. A larger realistic dataset and evaluation protocol are needed before accuracy or scalability claims. Do not tune against the visible reserved benchmark. The hosted demo uses Gradio, temporary retrieval and a different inference adapter; no local metrics are assigned to it.

## Upstream models and licensing

The model cards for [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) list Apache-2.0. Exact embedding and reranker revisions are pinned in code; historical Ollama ID prefix is recorded in the evaluation report. The synthetic evaluation documents and questions are not a licensed external dataset. Dependencies and model artifacts have their own terms; review the specific distributed artifacts before redistribution or commercialization. No new license is granted to AtlasDesk by these references. The owner has not selected a root project license as part of this cleanup.

## Development archive

The original portfolio release at [`4db532bc7b363dfb6452e486e57d25c6f4a6adf9`](https://github.com/mohammadfarhanian/AtlasDesk/tree/4db532bc7b363dfb6452e486e57d25c6f4a6adf9) retains milestone notes, learning history, old builder logs/checksum lists and intermediate demos under their original paths. They are historical records, not current acceptance instructions. Use `git show 4db532b:docs/decisions.md` (or the corresponding path) to inspect them. Git history is not rewritten. Frozen benchmark reports, corpus, manifest and evaluated source archive remain in the active repository, unmodified.
