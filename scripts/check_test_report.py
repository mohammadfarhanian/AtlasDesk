"""Reject skipped tests in the complete CI/local acceptance run."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def main(path):
    root = ET.parse(Path(path)).getroot()
    suites = [root] if root.tag=='testsuite' else list(root.findall('testsuite'))
    total = sum(int(s.get('tests',0)) for s in suites)
    bad = sum(int(s.get(k,0)) for s in suites for k in ('skipped','errors','failures'))
    # Minimum accepted December 10 release suite; never silently accept fewer tests.
    if total < 360 or bad:
        raise SystemExit(f'Incomplete acceptance suite: {total} tests, {bad} skipped/errors/failures')
    print(f'Acceptance report: {total} tests, zero skips/errors/failures')

if __name__=='__main__': main(sys.argv[1])
