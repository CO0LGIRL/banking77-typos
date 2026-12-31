"""Recompute the two results tables from the published row-level predictions."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

OUT = Path('results/v3')
DATA = Path('dataset/banking_typos_385.csv')
PRIMARY = 'hybrid_repair'
METHODS = [m+'_'+k for m in ['svm','mini','bge','e5','mpnet','ensemble','space','hybrid']
           for k in ('raw','repair')]


def read(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def validate():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == Path('dataset/sha256.txt').read_text().split()[0]
    rows = read(DATA)
    assert len(rows) == 385 and len(set(r['intent'] for r in rows)) == 77
    assert set(Counter(r['intent'] for r in rows).values()) == {5}
    assert len({r[c] for r in rows for c in ('clean','typed')}) == 770
    for i,r in enumerate(rows,1):
        assert r['id'] == f'bt{i:03}'
        a, b = r['clean'], r['typed']
        j, k, l = (int(r[n]) for n in ('start','end_clean','end_typed'))
        assert 0 <= j < k <= len(a) and j < l <= len(b)
        assert a[:j] == b[:j] and a[k:] == b[l:]
        assert a[j:k] == r['source_span'] and b[j:l] == r['typed_span']
    return rows


def holm(p):
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(1, np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
    return result


def tables():
    rows = validate()
    pred = read(OUT/'predictions.csv')
    y = np.array([r['intent'] for r in rows])
    labels, groups = np.unique(y, return_inverse=True)
    label_set = set(labels)
    assert len(pred) == 2*len(rows)
    assert list(pred[0]) == ['id','condition','gold',*METHODS]
    for i,r in enumerate(pred):
        ref = rows[i % len(rows)]
        assert r['condition'] == ('clean' if i < len(rows) else 'typed')
        assert (r['id'],r['gold']) == (ref['id'],ref['intent'])
        assert all(r[m] in label_set for m in METHODS)

    scores, paired, hit = [], [], {}
    for model in METHODS:
        clean, typed = np.array([r[model] for r in pred]).reshape(2,-1)
        hit[model] = typed == y
        scores.append([model,int(sum(clean == y)),np.mean(clean == y),
                       int(sum(typed == y)),np.mean(typed == y),
                       f1_score(y,typed,average='macro'),f1_score(y,clean,average='macro')])
    draws = np.random.default_rng(2026).integers(0,77,size=(10000,77))
    for model in METHODS:
        if model == PRIMARY:
            continue
        diff = hit[PRIMARY].astype(int) - hit[model]
        wins, losses = int(sum(diff == 1)), int(sum(diff == -1))
        p = binomtest(wins,wins+losses).pvalue if wins+losses else 1.0
        sums = np.bincount(groups,weights=diff)
        lo,hi = np.quantile(sums[draws].sum(1)/len(rows), [.025,.975])
        paired.append([PRIMARY,model,diff.mean(),lo,hi,wins,losses,p])
    for row,p in zip(paired,holm([r[-1] for r in paired])):
        row.append(p)
    return {
        'scores': [['model','clean_correct','clean_accuracy','typed_correct','typed_accuracy',
                    'typed_macro_f1','clean_macro_f1'], *scores],
        'paired': [['primary','comparison','delta','low','high','wins','losses','p','p_holm'], *paired]
    }


def check(write=False):
    results = tables()
    for name,rows in results.items():
        path = OUT/(name+'.csv')
        if write:
            with path.open('w',newline='',encoding='utf8') as f:
                csv.writer(f,lineterminator='\n').writerows(rows)
        with path.open(encoding='utf8',newline='') as f:
            saved = list(csv.reader(f))
        assert saved[0] == rows[0] and len(rows) == len(saved)
        n = 1 if name == 'scores' else 2
        for a,b in zip(saved[1:],rows[1:]):
            assert a[:n] == b[:n]
            np.testing.assert_allclose(np.array(a[n:],float), b[n:], atol=1e-10,rtol=1e-9)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true',help='Regenerate both aggregate tables')
    results = check(parser.parse_args().write)
    for m,_,_,n,a,f,_ in sorted(results['scores'][1:], key=lambda r:-r[3]):
        print(f'{m:18} {n}/385   acc {a:.2%}   macro F1 {f:.2%}')
