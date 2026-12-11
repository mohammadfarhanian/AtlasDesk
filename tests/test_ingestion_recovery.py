"""Offline job recovery records uncertainty; it does not invent a DB outcome."""
import sqlite3
from contextlib import closing

import pytest

from atlasdesk.ingestion import IngestionBusy, IngestionService, InvalidDocument, JobNotFound
from test_ingestion import run, staging


@pytest.fixture
def interrupted(staging):
    service, store, root = staging
    store.index_revision.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run(service)
    with closing(sqlite3.connect(service.jobs_path)) as db:
        job_id, = db.execute("SELECT job_id FROM jobs WHERE status='processing'").fetchone()
    # A new service instance must not automatically guess the job's outcome.
    reopened = IngestionService(root, service.jobs_path, store, service.embedder_factory)
    assert reopened.get('a', job_id)['status'] == 'processing'
    return reopened, store, job_id


def test_explicit_recovery_is_persistent_and_idempotent(interrupted):
    service, store, job_id = interrupted
    result = service.mark_interrupted('a', job_id, confirm_offline=True)
    assert result['status'] == 'interrupted' and result['error'] == 'index_commit_unknown'
    assert result['chunks'] is None
    assert service.get('a', job_id) == result
    assert service.mark_interrupted('a', job_id, confirm_offline=True) == result
    # Recovery never accesses or modifies the index.
    assert store.index_revision.call_count == 1


def test_recovery_requires_confirmation_and_owner(interrupted):
    service, _, job_id = interrupted
    with pytest.raises(InvalidDocument):
        service.mark_interrupted('a', job_id, confirm_offline=False)
    with pytest.raises(JobNotFound):
        service.mark_interrupted('b', job_id, confirm_offline=True)
    assert service.get('a', job_id)['status'] == 'processing'


def test_recovery_refuses_active_local_writer(interrupted):
    service, _, job_id = interrupted
    with service.lock:
        with pytest.raises(IngestionBusy):
            service.mark_interrupted('a', job_id, confirm_offline=True)
    assert service.get('a', job_id)['status'] == 'processing'


def test_recovery_cannot_relabel_completed_job(staging):
    service, _, _ = staging
    job = run(service)
    assert job['status'] == 'indexed'
    with pytest.raises(InvalidDocument):
        service.mark_interrupted('a', job['job_id'], confirm_offline=True)
    assert service.get('a', job['job_id']) == job


def test_storage_oserror_is_not_classified_as_invalid_file(staging):
    service, store, _ = staging
    store.index_revision.side_effect = OSError('private connection path')
    assert run(service)['error'] == 'indexing_failed'
