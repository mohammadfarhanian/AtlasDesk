"""Verify historical benchmark inputs/code without extracting the archive."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'evidence/benchmark_v1/SHA256SUMS'


def main():
    frozen = (ROOT / MANIFEST).read_bytes()
    with ZipFile(ROOT / 'evidence/benchmark_v1/evaluated_snapshot.zip') as archive:
        if archive.read(MANIFEST) != frozen:
            raise SystemExit('Historical manifest differs')
        seen = set()
        for line in frozen.decode('utf-8').splitlines():
            digest, name = line.split(maxsplit=1)
            if name in seen or sha256(archive.read(name)).hexdigest() != digest:
                raise SystemExit('Historical evidence mismatch: ' + name)
            seen.add(name)
            print(name + ': OK')
        if set(archive.namelist()) != seen | {MANIFEST} or len(archive.namelist()) != len(seen)+1:
            raise SystemExit('Unexpected archive inventory')
    print(f'{len(seen)} historical benchmark entries verified.')


if __name__ == '__main__':
    main()
