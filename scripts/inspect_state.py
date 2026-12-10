"""Trusted local operator only: inspect a specific fictional ticket, or audit counts."""
import argparse
import json
from pathlib import Path
import sqlite3


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',default='.local/atlasdesk.sqlite3')
    p.add_argument('--ticket')
    args=p.parse_args()
    path=Path(args.db).resolve(strict=True)
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as db:
        if args.ticket:
            row=db.execute('SELECT ticket_id,tenant,subject,question,reason,packet FROM handoffs WHERE ticket_id=?',(args.ticket,)).fetchone()
            if row is None: raise SystemExit('Ticket not found')
            print(json.dumps(dict(zip(('ticket_id','tenant','subject','question','reason','packet'),[*row[:-1],json.loads(row[-1])])),indent=2))
        else:
            for method,route,status,count in db.execute('SELECT method,route,status,COUNT(*) FROM audit GROUP BY method,route,status ORDER BY method,route,status'):
                print(method,route,status,count)

if __name__=='__main__': main()
