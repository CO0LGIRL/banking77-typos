"""Verify the second experiment from the public CSV files, without PyTorch."""
import csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from scipy.stats import binomtest

OUT=Path('results/v2')
def read(name):
    with (OUT/name).open(newline='') as f:
        return list(csv.DictReader(f))

def main():
    grid=read('search.csv')
    cfg=json.loads((OUT/'selection.json').read_text())
    assert len(grid)==30
    for row in grid:
        mean=sum(int(row[f'correct_{seed}']) for seed in cfg['seeds'])/3000
        assert np.isclose(mean,float(row['mean_accuracy']),atol=1e-10)
    winner=max(grid,key=lambda r:float(r['mean_accuracy']))
    assert cfg['spec']==[float(winner[k]) for k in ('C','sparse','neighbors')]
    rows=read('predictions.csv')
    cases=('clean','original_fixed','two0','two1','two2')
    assert len(rows)==len(cases)*3080
    models=list(rows[0])[3:]
    assert len(models)==len(read('scores.csv'))
    by_case=[[r for r in rows if r['case']==c] for c in cases]
    y=np.array([int(r['gold']) for r in by_case[0]])
    assert np.array_equal(np.bincount(y),np.full(77,40))
    for block in by_case:
        assert [int(r['index']) for r in block]==list(range(3080))
        assert np.array_equal([int(r['gold']) for r in block],y)
    with Path('results/predictions.csv').open() as f:
        assert np.array_equal(y,[int(r['gold']) for r in csv.DictReader(f) if r['case']=='clean'])
    correct={}
    for s in read('scores.csv'):
        name=s['model']
        z=np.array([[int(r[name]) for r in block] for block in by_case])
        assert z.min()>=0 and z.max()<77
        correct[name]=z==y
        acc=(z==y).mean(1)
        f1=[f1_score(y,v,average='macro') for v in z]
        expected=[(z[0]==y).sum(),acc[0],f1[0],*acc[1:],acc[2:].mean(),np.mean(f1[2:])]
        np.testing.assert_allclose(expected,[float(v) for v in list(s.values())[1:]],atol=1e-12)
    for row in read('paired.csv'):
        s=slice(0,1) if row['condition']=='clean' else slice(2,5)
        a,b=correct[row['a']][s],correct[row['b']][s]
        wins,losses=int((a & ~b).sum()),int((~a & b).sum())
        assert (wins,losses)==(int(row['wins']),int(row['losses']))
        assert np.isclose((wins-losses)/a.size,float(row['delta']),atol=1e-10)
        assert float(row['low'])<=float(row['delta'])<=float(row['high'])
        if row['mcnemar_exact']:
            assert np.isclose(binomtest(wins,wins+losses).pvalue,float(row['mcnemar_exact']))
    print('Verified',len(grid),'configurations,',len(rows),'rows,',len(correct),'systems.')

if __name__=='__main__':
    main()

