"""Independent check of published aggregates, no model download required."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from corpus import CASES

def read(name):
    with (Path('results')/name).open() as f:
        return list(csv.DictReader(f))

def main():
    rows=read('predictions.csv')
    assert len(rows)==len(CASES)*3080
    models=list(rows[0])[3:]
    expected={(r['model'],r['case']):[float(r['accuracy']),float(r['macro_f1'])]
              for r in read('metrics.csv')}
    assert len(expected)==len(models)*(len(CASES)+1)
    draws=defaultdict(list)
    gold=None
    for case in CASES:
        part=[r for r in rows if r['case']==case]
        assert [int(r['index']) for r in part]==list(range(3080))
        y=[int(r['gold']) for r in part]
        if gold is None:
            gold=y
        assert gold==y and np.all(np.bincount(y)==40)
        for model in models:
            z=[int(r[model]) for r in part]
            assert min(z)>=0 and max(z)<77
            scores=[accuracy_score(y,z),f1_score(y,z,average='macro')]
            np.testing.assert_allclose(scores,expected[model,case],atol=1e-10)
            if case.startswith('two'):
                draws[model].append(scores)
    for model in models:
        np.testing.assert_allclose(np.mean(draws[model],axis=0),expected[model,'two_mean'],atol=1e-10)
    for row in read('paired.csv'):
        delta=expected[row['a'],'two_mean'][0]-expected[row['b'],'two_mean'][0]
        np.testing.assert_allclose(delta,float(row['delta']),atol=1e-10)
        assert float(row['low'])<=delta<=float(row['high'])
    assert [int(r['gold']) for r in read('shift.csv')]==gold
    print(f'Checked {len(rows):,} paired rows and {len(expected)} metric pairs.')

if __name__=='__main__':
    main()

