"""Real MiniLM + pgvector ingestion smoke in an isolated disposable schema."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import os
import sys
import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from atlasdesk.dense import MiniLMEmbedder
from atlasdesk.ingestion import IngestionService
from atlasdesk.postgres import PostgresIndex

ROOT=Path(__file__).resolve().parents[1]
# Reuse deterministic synthetic fixture builders, never customer data.
sys.path.insert(0,str(ROOT/'tests'))
from test_ingestion import docx
from test_documents import make_pdf


def main():
    dsn=os.environ['ATLASDESK_DSN']; schema='ad_ingest_smoke_'+uuid4().hex
    with psycopg.connect(dsn) as conn:
        conn.execute('CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public')
        conn.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    try:
        index=PostgresIndex(make_conninfo(dsn,options=f'-c search_path={schema},public'))
        index.initialize(ROOT/'sql/001_dense_store.sql'); model=MiniLMEmbedder()
        with TemporaryDirectory() as folder:
            root=Path(folder); (root/'a').mkdir(); (root/'b').mkdir()
            make_pdf(root/'a'/'fixture.pdf')
            (root/'a'/'fixture.docx').write_bytes(docx('Filter replacement interval: 90 days.'))
            (root/'a'/'fixture.html').write_text('<p>Express delivery estimate: 2 business days.</p>')
            svc=IngestionService(root,root/'jobs.sqlite',index,lambda:model)
            for ext,query in [('pdf','Is accidental liquid damage excluded?'),('docx','When should the filter be replaced?'),('html','How long does express delivery take?')]:
                name='fixture.'+ext
                result=svc.run('a',name,'doc_'+ext,1,date(2026,1,1))
                assert result['status']=='indexed',result
                assert IngestionService(root,root/'jobs.sqlite',index,lambda:model).get('a',result['job_id'])==result
                hits=index.search(query,tenant_id='a',as_of=date.today(),embedder=model,k=10)
                match=next(h.chunk for h in hits if h.chunk.source.filename==name)
                assert index.get_source(match.chunk_id,tenant_id='a',as_of=date.today())==match
                assert index.get_source(match.chunk_id,tenant_id='b',as_of=date.today()) is None
                print(f'{ext}: indexed, job persisted, source authorized; chunks={result["chunks"]}',flush=True)
            failed=svc.run('a','missing.docx','invalid',1,date(2026,1,1))
            assert failed['status']=='failed'
            print('Invalid file: failed job recorded')
        print('Live multi-format ingestion smoke passed.')
    finally:
        with psycopg.connect(dsn) as conn:
            conn.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))

if __name__=='__main__': main()
