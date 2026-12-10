"""Pure retrieval evaluation metrics; rank lists contain unique chunk IDs."""
from collections import defaultdict
from statistics import mean


def metrics(retrieved, relevant, *, recall_k=5, mrr_k=10):
    if type(recall_k) is not int or recall_k < 1 or type(mrr_k) is not int or mrr_k < 1:
        raise ValueError('Positive integer cutoffs required')
    if len(retrieved) != len(set(retrieved)):
        raise ValueError('Duplicate retrieval IDs')
    if not relevant:
        raise ValueError('Unanswerable cases are evaluated separately')
    hits = len(set(retrieved[:recall_k]) & set(relevant))
    return {f'precision_at_{recall_k}': hits / recall_k,
            f'recall_at_{recall_k}': hits / len(set(relevant)),
            f'rr_at_{mrr_k}': next((1/i for i, cid in enumerate(retrieved[:mrr_k], 1) if cid in relevant), 0.0)}


def aggregate(rows):
    """Macro average of answerable questions; never count no-gold as zero recall."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r['method'], 'all', 'all')].append(r)
        groups[(r['method'], 'category', r['category'])].append(r)
        groups[(r['method'], 'tenant', r['tenant_id'])].append(r)
    result = []
    for (method, dimension, value), cases in sorted(groups.items()):
        answerable = [r for r in cases if r['answerable']]
        unsupported = [r for r in cases if not r['answerable']]
        result.append(dict(method=method, dimension=dimension, value=value,
            n=len(cases), n_answerable=len(answerable), n_unanswerable=len(unsupported),
            precision_at_5=mean(r['metrics']['precision_at_5'] for r in answerable) if answerable else None,
            recall_at_5=mean(r['metrics']['recall_at_5'] for r in answerable) if answerable else None,
            mrr_at_10=mean(r['metrics']['rr_at_10'] for r in answerable) if answerable else None,
            unanswerable_with_candidates=sum(bool(r['retrieved']) for r in unsupported)))
    return result


def validate_split(questions, split):
    dev, reserved = set(split['dev_groups']), set(split['reserved_groups'])
    if dev & reserved or not dev or not reserved:
        raise ValueError('Groups must be disjoint and nonempty')
    if len({q['id'] for q in questions}) != len(questions):
        raise ValueError('Duplicate question IDs')
    if {q['group'] for q in questions} != dev | reserved:
        raise ValueError('Split must cover every group')
    families = defaultdict(set)
    for q in questions:
        if bool(q['relevant']) != q['answerable']:
            raise ValueError('Inconsistent answerability')
        part = 'dev' if q['group'] in dev else 'reserved'
        for r in q['relevant']:
            families[(q['tenant_id'], r['document_id'])].add(part)
    if any(len(parts) > 1 for parts in families.values()):
        raise ValueError('Document family crosses splits')
    return [q for q in questions if q['group'] in dev]
