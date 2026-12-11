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

## Verification message budget and diagnostics

Generation selects passages with a 2,500-byte message budget. The local adapter's 3,000-byte serialized-message limit also applies to the independently constructed verifier prompt. These are UTF-8 byte counters, not exact tokenizer limits or the size of the full HTTP request. A synthetic three-passage case produced 2,486 generation bytes and 3,824 verifier bytes because full source-only citations repeated the evidence text. Both saved 69-request verifier runs had zero over-limit prompts (development maximum 2,558 bytes; reserved maximum 2,553 bytes) and zero `verifier_error` outcomes; this was not the cause of the historical accuracy failures.

For oversized source-only verification, the runtime now removes only redundant whole-passage quote copies, keeping all original evidence, claim text, claim indices and citation IDs. The original prompt is unchanged when it fits. Exact quote-mode citations are never compacted. If a compact prompt still exceeds the limit, the adapter refuses the request and the service abstains. No context or conflicting evidence is silently discarded. This is a new bounded runtime behavior, not a new benchmark result. Full tokenizer-aware budgets or long-answer batching require separate evaluation. The original evaluated source is still frozen.

Fixed diagnostic stages and categories are logged with server-generated request IDs when inside the HTTP boundary. Provider errors remain fail-closed and public response categories are unchanged. Expected and unexpected errors before response start are redacted; the latter also receive the normal HTTP audit entry. Errors after a response starts still propagate rather than corrupting a partial response. Framework/dependency logging and server-level errors outside this boundary require private log handling. Do not enable raw request or model output logging.
