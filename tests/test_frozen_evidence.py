"""Verify the published data, not just the self-contained historical archive."""
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from verify_frozen_evidence import MANIFEST, verify
finally:
    sys.path.pop(0)


@pytest.fixture
def frozen(tmp_path):
    files = {
        'src/atlasdesk/answer.py': b'old code',
        'evaluations/benchmark_v1/corpus.json': b'original corpus',
        'evidence/benchmark_v1/report.json': b'original report',
    }
    manifest = ''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name, data in files.items())
    path = tmp_path / MANIFEST
    path.parent.mkdir(parents=True)
    path.write_text(manifest)
    with ZipFile(path.parent / 'evaluated_snapshot.zip', 'w') as archive:
        archive.writestr(MANIFEST, manifest)
        for name, data in files.items():
            archive.writestr(name, data)
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return tmp_path


def test_changed_runtime_code_does_not_invalidate_historical_evidence(frozen):
    (frozen / 'src/atlasdesk/answer.py').write_bytes(b'new code')
    assert verify(frozen) == 3


@pytest.mark.parametrize('name', ['evaluations/benchmark_v1/corpus.json', 'evidence/benchmark_v1/report.json'])
def test_changed_published_data_is_rejected(frozen, name):
    (frozen / name).write_bytes(b'changed')
    with pytest.raises(SystemExit, match='Published benchmark evidence mismatch'):
        verify(frozen)


def test_missing_published_report_is_rejected(frozen):
    (frozen / 'evidence/benchmark_v1/report.json').unlink()
    with pytest.raises(SystemExit, match='Published benchmark evidence mismatch'):
        verify(frozen)
