from datetime import date
import numpy as np
import pytest
from atlasdesk.advanced import adaptive_weights, select_candidates, rerank, retrieve, MiniLMReranker
from atlasdesk.dense import SearchHit
from atlasdesk.hybrid import HybridResult, fuse_rankings
from test_postgres import revision, store


def branches():
    a = revision(doc='a', text='E218 sensor')[0]
    b = revision(doc='b', text='E217 battery')[0]
    l = [SearchHit(a, 4), SearchHit(b, 1)]
    d = [SearchHit(b, .65), SearchHit(a, .64)]
    return a, b, HybridResult(l, d, fuse_rankings(l, d))


def test_adaptive_weights():
    assert adaptive_weights('Explain e218') == (.8, .2)
    assert adaptive_weights('PX-410 pages') == (.8, .2)
    assert adaptive_weights('When will my parcel arrive?') == (0, 1)
    with pytest.raises(ValueError): adaptive_weights(' ')


def test_adaptive_preserves_dense_only_and_corrects_tie():
    a,b,result = branches()
    assert select_candidates('E218', result, strategy='adaptive')[0].chunk == a
    assert select_candidates('parcel arrival', result, strategy='adaptive')[0].chunk == b
    assert select_candidates('E218', result, strategy='hybrid')[0].initial_score == pytest.approx(1/61+1/62)
    assert select_candidates('E218', result, strategy='dense')[0].chunk == b


@pytest.mark.parametrize('weights', [(0,0),(-1,1),(float('nan'),1),(float('inf'),1)])
def test_invalid_weights(weights):
    _,_,r = branches()
    with pytest.raises(ValueError): fuse_rankings(r.lexical,r.dense,weights=weights)


def test_zero_weight_does_not_add_candidates():
    a,b,r = branches()
    hits = fuse_rankings([SearchHit(a,1)], [SearchHit(b,1)], weights=(0,1))
    assert [h.chunk for h in hits] == [b]


class FakeScorer:
    def __init__(self, scores): self.scores=scores; self.calls=[]
    def score(self, pairs): self.calls.append(pairs); return np.asarray(self.scores)


def test_rerank_negative_scores_and_trace():
    a,b,r = branches()
    candidates = select_candidates('E218',r,strategy='dense')
    scorer = FakeScorer([-9,-7])
    hits = rerank('E218', candidates, scorer, k=1)
    assert hits[0].chunk == a and hits[0].initial_rank == 2
    assert hits[0].initial_score == .64 and hits[0].rerank_score == -7
    assert scorer.calls == [[('E218',b.text),('E218',a.text)]]


def test_rerank_ties_and_empty():
    _,_,r=branches(); c=select_candidates('E218',r,strategy='dense')
    s=FakeScorer([0,0]); assert [h.chunk for h in rerank('E218',c,s)] == [h.chunk for h in c]
    assert rerank('E218',[],s)==[] and len(s.calls)==1


@pytest.mark.parametrize('scores', [[1],[1,float('nan')],[[1],[2]]])
def test_invalid_scores(scores):
    _,_,r=branches(); c=select_candidates('E218',r,strategy='dense')
    with pytest.raises(ValueError): rerank('E218',c,FakeScorer(scores))


def test_pair_length_guard():
    class FakeModel:
        def tokenizer(self,*args,**kwargs): return {'input_ids':list(range(513))}
        def predict(self,*args,**kwargs): raise AssertionError('must not predict')
    scorer=MiniLMReranker.__new__(MiniLMReranker); scorer._model=FakeModel()
    with pytest.raises(ValueError,match='token limit'): scorer.score([('q','text')])


def test_retrieve_uses_one_eligible_snapshot():
    a,b,result=branches()
    class Store:
        calls=[]
        def search_hybrid(self,q,**kwargs): self.calls.append((q,kwargs)); return result
    store=Store(); scorer=FakeScorer([-7,-9]); model=object()
    hits=retrieve(store,'E218',tenant_id='a',as_of=date(2026,12,1),embedder=model,
                  strategy='adaptive',candidate_k=2,k=1,scorer=scorer)
    assert len(store.calls)==1 and store.calls[0][1]['tenant_id']=='a'
    assert hits[0].chunk==a and len(scorer.calls[0])==2


def test_real_db_reranker_only_sees_applicable_tenant(store):
    from test_postgres import FakeEmbedder, put
    model=FakeEmbedder()
    put(store,revision(text='water old E218'),model)
    put(store,revision(version=2,checksum='sha2',text='water excluded E218'),model,date(2026,6,1))
    put(store,revision('b',text='water SECRET E218'),model)
    put(store,revision(doc='future',text='water future E218'),model,date(2027,1,1))
    scorer=FakeScorer([-8])
    hits=retrieve(store,'water E218',tenant_id='a',as_of=date(2026,12,1),embedder=model,
                  strategy='adaptive',scorer=scorer)
    assert scorer.calls==[[('water E218','water excluded E218')]]
    assert len(hits)==1 and hits[0].chunk.source.version==2
