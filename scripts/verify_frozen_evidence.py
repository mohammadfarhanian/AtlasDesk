"""Verify the frozen snapshot and the published inputs/reports without extraction."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'evidence/benchmark_v1/SHA256SUMS'


def verify(root: Path) -> int:
    frozen = (root / MANIFEST).read_bytes()
    with ZipFile(root / 'evidence/benchmark_v1/evaluated_snapshot.zip') as archive:
        if archive.read(MANIFEST) != frozen:
            raise SystemExit('Historical manifest differs')
        seen = set()
        for line in frozen.decode('utf-8').splitlines():
            digest, name = line.split(maxsplit=1)
            if name in seen or sha256(archive.read(name)).hexdigest() != digest:
                raise SystemExit('Historical evidence mismatch: ' + name)
            # Current code may differ; published benchmark data and reports must not.
            if name.startswith(('evaluations/', 'evidence/benchmark_v1/')):
                published = root / name
                if not published.is_file() or sha256(published.read_bytes()).hexdigest() != digest:
                    raise SystemExit('Published benchmark evidence mismatch: ' + name)
            seen.add(name)
            print(name + ': OK')
        if set(archive.namelist()) != seen | {MANIFEST} or len(archive.namelist()) != len(seen)+1:
            raise SystemExit('Unexpected archive inventory')
    return len(seen)


def main():
    count = verify(ROOT)
    print(f'{count} historical benchmark entries verified (including published corpus and reports).')


if __name__ == '__main__':
    main()
