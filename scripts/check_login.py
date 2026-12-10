"""Local login diagnostic; never print the credential or response body."""
from getpass import getpass
from hashlib import sha256
import http.client
import re


def main():
    token = getpass('Paste Alice token (hidden): ').strip()
    if not re.fullmatch(r'[A-Za-z0-9_-]{43,128}', token):
        print('Invalid token format. Copy only the value following alice:')
        return 1
    print('Token fingerprint:', sha256(token.encode('ascii')).hexdigest()[:16])
    conn = http.client.HTTPConnection('127.0.0.1', 8765, timeout=5)
    try:
        conn.request('GET', '/v1/orders/1042', headers={'Authorization': 'Bearer ' + token})
        response = conn.getresponse()
        print('HTTP status:', response.status)
        response.read()
        return 0 if response.status == 200 else 1
    except (OSError, http.client.HTTPException):
        print('Local API unavailable.')
        return 1
    finally:
        conn.close()


if __name__ == '__main__':
    raise SystemExit(main())
