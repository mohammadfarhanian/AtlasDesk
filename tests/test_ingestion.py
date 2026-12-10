from datetime import date
from io import BytesIO
from zipfile import ZipFile
from unittest.mock import Mock
import pytest
from fastapi.testclient import TestClient
from atlasdesk.ingestion import IngestionService, InvalidDocument, JobNotFound, parse_staged, MAX_FILE, MAX_EXPANDED
from atlasdesk.documents import chunk_pages
from atlasdesk.security import Principal, TokenAuthenticator, token_digest
from atlasdesk.api import create_app
from test_documents import make_pdf
from test_chat import setup_chat
from test_postgres import store, FakeEmbedder


def docx(text='Warranty period: 24 months.', extra=''):
    out = BytesIO()
    with ZipFile(out,'w') as z:
        z.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
        z.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        z.writestr('word/document.xml',f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p>{extra}</w:body></w:document>')
    return out.getvalue()


def parse(raw,name):
    return parse_staged(raw,name,tenant_id='a',document_id='warranty',version=1)


def test_docx_paragraphs_and_table():
    raw=docx(extra='<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Liquid damage excluded.</w:t></w:r></w:p></w:tc></w:tr></w:tbl>')
    pages=parse(raw,'test.docx')
    assert [p.text for p in pages]==['Warranty period: 24 months.','Liquid damage excluded.']
    assert [p.page_number for p in pages]==[1,2]
    assert chunk_pages(pages)==chunk_pages(parse(raw,'test.docx'))
    assert all(c.text==c.source.text[c.start:c.end] for c in chunk_pages(pages))


def test_html_visible_text():
    raw=b'<html><head><title>ignore</title></head><body><h1>Policy</h1><p>24 <b>months</b> &amp; parts</p><script>bad</script><div hidden><p>secret</p></div><style>bad</style><p>Liquid excluded</p></body></html>'
    assert [p.text for p in parse(raw,'policy.html')]==['Policy','24 months & parts','Liquid excluded']


def test_pdf(tmp_path):
    p=make_pdf(tmp_path/'a.pdf')
    assert len(parse(p.read_bytes(),p.name))==2


@pytest.mark.parametrize('raw,name',[(b'bad','bad.pdf'),(b'bad','bad.docx'),(b'bad','bad.html'),(b'<p>ok</p>','bad.exe'),(b'<p></p>','bad.html'),(b'<p>x</p>'*201,'bad.html'),(b'x'*(MAX_FILE+1),'bad.html'),(b'<p>'+b'x'*60001+b'</p>','bad.html'),(b'<p>\xff</p>','bad.html'),(docx(extra='<w:del/>'),'bad.docx')])
def test_invalid(raw,name):
    with pytest.raises(InvalidDocument): parse(raw,name)


def test_xml_dtd():
    out=BytesIO()
    with ZipFile(out,'w') as z:
        z.writestr('[Content_Types].xml','x'); z.writestr('word/document.xml','<!DOCTYPE x [<!ENTITY x "bad">]><x>&x;</x>')
    with pytest.raises(InvalidDocument): parse(out.getvalue(),'bad.docx')


def test_zip_expansion():
    out=BytesIO()
    from zipfile import ZIP_DEFLATED
    with ZipFile(out,'w',compression=ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml','x'); z.writestr('word/document.xml','x'*(MAX_EXPANDED+1))
    with pytest.raises(InvalidDocument): parse(out.getvalue(),'bad.docx')


@pytest.fixture
def staging(tmp_path):
    root=tmp_path/'stage'; root.mkdir(); (root/'a').mkdir(); (root/'b').mkdir()
    (root/'a'/'policy.html').write_text('<p>Warranty: 24 months.</p>')
    mock=Mock(); mock.index_revision.return_value=1
    svc=IngestionService(root,tmp_path/'jobs.sqlite',mock,FakeEmbedder)
    return svc,mock,root


def run(svc,name='policy.html',tenant='a'):
    return svc.run(tenant,name,'policy',1,date(2026,1,1))


def test_job_persistence(staging):
    svc,mock,root=staging
    job=run(svc); assert job['status']=='indexed' and job['chunks']==1 and len(job['checksum'])==64
    assert mock.index_revision.call_args.kwargs['tenant_id']=='a'
    reopened=IngestionService(root,svc.jobs_path,mock,FakeEmbedder)
    assert reopened.get('a',job['job_id'])==job
    with pytest.raises(JobNotFound): reopened.get('b',job['job_id'])


def test_failed_job(staging):
    svc,mock,_=staging; job=run(svc,'missing.pdf'); assert job['status']=='failed'; mock.index_revision.assert_not_called()
    mock.index_revision.side_effect=RuntimeError('private DSN')
    assert run(svc)['error']=='indexing_failed'


def test_path_and_symlink(staging):
    svc,mock,root=staging
    with pytest.raises(InvalidDocument): run(svc,'../b/policy.html')
    (root/'b'/'private.html').write_text('<p>private</p>')
    (root/'a'/'link.html').symlink_to(root/'b'/'private.html')
    assert run(svc,'link.html')['status']=='failed'
    mock.index_revision.assert_not_called()


def test_operator_api(staging,setup_chat):
    svc,mock,_=staging
    chat,a,b,c,knowledge,gen,verify,selector,esc=setup_chat
    oa='A'*43; ob='B'*43
    operators=TokenAuthenticator({token_digest(oa):Principal('admin-a','a'),token_digest(ob):Principal('admin-b','b')})
    app=create_app(chat._auth,chat,knowledge,chat._orders,esc,mode='offline-scripted',ingestion=svc,operator_auth=operators)
    with TestClient(app) as client:
        h={'Authorization':'Bearer '+oa}; foreign={'Authorization':'Bearer '+ob}
        body={'filename':'policy.html','document_id':'policy','version':1,'effective_from':'2026-01-01'}
        assert client.post('/v1/documents',headers={'Authorization':a},json=body).status_code==401
        assert client.post('/v1/documents',headers=h,json={**body,'tenant_id':'b'}).status_code==422
        assert client.post('/v1/documents',headers=h,content='{"version":1,"version":2}').status_code==422
        r=client.post('/v1/documents',headers=h,json=body); assert r.status_code==201
        path='/v1/jobs/'+r.json()['ingestion_job_id']
        assert client.get(path,headers=h).json()['status']=='indexed'
        assert client.get(path,headers=foreign).status_code==404
        assert client.get(path,headers={'Authorization':a}).status_code==401
        assert client.post('/v1/sessions',headers=h).status_code==401


def test_real_db_ingestion_revision(store,tmp_path):
    root=tmp_path/'stage'; root.mkdir(); (root/'a').mkdir(); (root/'b').mkdir()
    svc=IngestionService(root,tmp_path/'jobs.sqlite',store,FakeEmbedder)
    p=root/'a'/'policy.docx'; p.write_bytes(docx('water excluded'))
    first=svc.run('a',p.name,'policy',1,date(2026,1,1)); assert first['status']=='indexed'
    old=store.search('water',tenant_id='a',as_of=date(2026,2,1),embedder=FakeEmbedder())[0].chunk
    p.write_bytes(docx('water covered'))
    assert svc.run('a',p.name,'policy',1,date(2026,1,1))['status']=='failed'
    assert svc.run('a',p.name,'policy',2,date(2026,3,1))['status']=='indexed'
    assert store.get_source(old.chunk_id,tenant_id='a',as_of=date(2026,4,1)) is None
    assert store.get_source(old.chunk_id,tenant_id='b',as_of=date(2026,2,1)) is None
    assert store.get_source(old.chunk_id,tenant_id='a',as_of=date(2026,2,1))==old


def test_real_db_all_formats(store,tmp_path):
    root=tmp_path/'stage'; root.mkdir(); (root/'a').mkdir()
    model=FakeEmbedder(); svc=IngestionService(root,tmp_path/'jobs.sqlite',store,lambda:model)
    make_pdf(root/'a'/'fixture.pdf')
    (root/'a'/'fixture.docx').write_bytes(docx('water excluded'))
    (root/'a'/'fixture.html').write_text('<p>water covered</p>')
    for suffix in ('pdf','docx','html'):
        result=svc.run('a','fixture.'+suffix,'doc_'+suffix,1,date(2026,1,1))
        assert result['status']=='indexed'
    hits=store.search('water',tenant_id='a',as_of=date(2026,12,1),embedder=model,k=10)
    assert {h.chunk.source.filename for h in hits}=={'fixture.pdf','fixture.docx','fixture.html'}
    for h in hits:
        c=h.chunk
        assert store.get_source(c.chunk_id,tenant_id='a',as_of=date(2026,12,1))==c
        assert store.get_source(c.chunk_id,tenant_id='b',as_of=date(2026,12,1)) is None


def test_busy(staging):
    from atlasdesk.ingestion import IngestionBusy
    svc,_,_=staging
    with svc.lock,pytest.raises(IngestionBusy): run(svc)
