"""Evaluate the frozen v2 specification and save all individual predictions."""
import json,csv
import numpy as np
from sklearn.metrics import f1_score
from scipy.stats import binomtest
from benchmark_data import benchmark
from selection import std,OUT

def paired(a,b,y,ids):
    # Shape [draws, queries]. Resample distinct original texts, never separate their draws.
    diff=((a==y).astype(float)-(b==y)).mean(0)
    weights=np.bincount(ids)
    sums=np.bincount(ids,weights=diff)
    rng=np.random.default_rng(2026)
    boot=[]
    for _ in range(50):
        batch=rng.integers(0,len(sums),size=(100,len(sums)))
        boot.extend(sums[batch].sum(1)/weights[batch].sum(1))
    plus=int(np.count_nonzero((a==y)&(b!=y)))
    minus=int(np.count_nonzero((a!=y)&(b==y)))
    p=binomtest(plus,plus+minus).pvalue if len(a)==1 and plus+minus else ''
    return [diff.mean(),*np.quantile(boot,[.025,.975]),plus,minus,p]

def predictions():
    spec=json.loads((OUT/'selection.json').read_text())
    w=spec['space_fraction']
    full=np.load('.features/full.npz')
    filtered=np.load('.features/filtered.npz')
    space=np.load('.features/space.npz')
    keys=['clean','original_fixed','two0','two1','two2']
    base=np.stack([space[c] for c in keys])
    raw=np.stack([space[c+'_raw'] if c.startswith('two') else space['clean'] for c in keys])
    z=full['ensemble']
    joint=np.stack([(1-w)*std(c)+w*std(d) for c,d in zip(z,base)])
    scores={name:full[name] for name in full.files}
    scores.update(filtered=filtered['ensemble'],space_raw=raw,space=base,hybrid=joint)
    with np.load('.features/unrepaired.npz') as raw:
        for name in ('ensemble','hybrid'):
            scores[name+'_raw']=np.concatenate([scores[name][[0,0]],raw[name]],axis=0)
    return keys,{k:v.argmax(2) for k,v in scores.items()}

def main():
    x,y,_,cases,ty=benchmark()
    keys,pred=predictions()
    assert keys==list(cases)
    ids=np.unique(cases['clean'],return_inverse=True)[1]
    with (OUT/'predictions.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['case','index','gold',*pred])
        for j,c in enumerate(keys):
            for i,t in enumerate(ty):
                writer.writerow([c,i,t,*[z[j,i] for z in pred.values()]])
    with (OUT/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','clean_correct','clean','clean_f1','original_fixed','two0','two1','two2','mean_two','mean_two_f1'])
        for name,z in pred.items():
            a=(z==ty).mean(1)
            f1=[f1_score(ty,t,average='macro') for t in z]
            writer.writerow([name,int((z[0]==ty).sum()),a[0],f1[0],*a[1:],a[2:].mean(),np.mean(f1[2:])])
            print(name,int((z[0]==ty).sum()),*[round(100*v,3) for v in (a[0],a[1],a[2:].mean())])
    with (OUT/'paired.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['a','b','condition','delta','low','high','wins','losses','mcnemar_exact'])
        for a,b in [('hybrid','space'),('hybrid','ensemble'),('ensemble','space'),('ensemble','filtered'),
                    ('hybrid','space_raw'),('space','space_raw'),('hybrid','hybrid_raw'),('ensemble','ensemble_raw')]:
            for name,sl in [('clean',slice(0,1)),('two',slice(2,5))]:
                if name=='clean' and b.endswith('_raw'):
                    continue
                writer.writerow([a,b,name,*paired(pred[a][sl],pred[b][sl],ty,ids)])

if __name__=='__main__':
    main()

