# Portfolio cleanup acceptance

## Local verification

- Automated tests: 376 passed
- Failures: 0
- Skipped: 0
- Warnings: 1 (existing Starlette/AnyIO deprecation)
- Dependency lockfile: PASS
- PostgreSQL integration: PASS
- Historical benchmark integrity: PASS (30 entries)
- Offline verifier replay validation: PASS
- Multi-format ingestion smoke: PASS
- Persistent state smoke: PASS
- Live HTTP and LLM smoke: PASS

## Changes

- Simplified repository structure and documentation.
- Added verification of published benchmark artifacts.
- Fixed verifier input-budget mismatch.
- Added redacted, request-correlated diagnostics.
- Consolidated duplicated runtime defaults.
- Added offline recovery for interrupted ingestion jobs.

## Scope

Historical benchmark scores remain associated with the frozen
evaluated snapshot. No new accuracy claims are made.

The public Hugging Face demo is unchanged.

Local results reported by the project owner.
GitHub cleanup branch CI: PASS (run 48765597414, commit fb3d90a).
