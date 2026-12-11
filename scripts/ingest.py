"""Trusted local operator CLI: stage files under root/<tenant>/<filename>."""
import argparse
from datetime import date
import json
import os
from pathlib import Path
from atlasdesk.ingestion import IngestionService, InvalidDocument, JobNotFound, IngestionBusy
from atlasdesk.postgres import PostgresIndex
from atlasdesk.dense import MiniLMEmbedder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--jobs', required=True, type=Path)
    p.add_argument('--tenant', required=True)
    sub = p.add_subparsers(dest='action', required=True)
    run = sub.add_parser('index'); run.add_argument('filename'); run.add_argument('document_id'); run.add_argument('version', type=int); run.add_argument('effective_from', type=date.fromisoformat)
    status = sub.add_parser('status'); status.add_argument('job_id')
    recover = sub.add_parser('recover', help='Mark an interrupted job after stopping all writers')
    recover.add_argument('job_id')
    recover.add_argument('--confirm-offline', action='store_true', required=True,
                         help='Confirm API and all other ingestion writers are stopped')
    a = p.parse_args()
    store = PostgresIndex(os.environ['ATLASDESK_DSN'] if a.action == 'index' else 'unused')
    service = IngestionService(a.root,a.jobs,store,MiniLMEmbedder)
    try:
        if a.action == 'index':
            result = service.run(a.tenant,a.filename,a.document_id,a.version,a.effective_from)
        elif a.action == 'recover':
            result = service.mark_interrupted(a.tenant, a.job_id, confirm_offline=a.confirm_offline)
        else:
            result = service.get(a.tenant,a.job_id)
    except (InvalidDocument,JobNotFound,IngestionBusy):
        raise SystemExit('Invalid or unavailable ingestion job') from None
    print(json.dumps(result,indent=2))
    if a.action != 'recover' and result['status'] in ('failed', 'interrupted'):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
