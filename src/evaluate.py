"""Select the mixing weight on validation only. Keep the paired predictions."""
import argparse
import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from corpus import CASES, load

SPARSE = ['word','word_aug','char','char_aug','both','both_aug','repair']
REPEATS = ['two0','two1','two2']

def standard(z):
    return (z-z.mean(axis=1,keepdims=True))/np.maximum(z.std(axis=1,keepdims=True),1e-8)

def blend(a,b,w):
    return ((1-w)*standard(a)+w*standard(b)).argmax(axis=1)

def select(a,b,y):
    # In a tie, prefer the smaller contribution from the neural model.
    grid=[]
    for weight in np.arange(11)/10:
        scores=[np.mean(blend(a[c],b[c],weight)==y) for c in ['dev','dev2']]
        grid.append([weight,*scores,np.mean(scores)])
    return grid

def write(name,header,rows):
    with open(Path('results')/name,'w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

def comparison(a,b,y,test):
    """Paired bootstrap over unique texts, preserving all rows and noise draws."""
    diff=np.mean([(a[c]==y).astype(float)-(b[c]==y) for c in REPEATS],axis=0)
    _,idx=np.unique(test,return_inverse=True)
    total=np.bincount(idx,weights=diff)
    sizes=np.bincount(idx)
    rng=np.random.default_rng(77)
    means=[]
    for _ in range(50):
        ids=rng.integers(len(total),size=(100,len(total)))
        means.extend(total[ids].sum(1)/sizes[ids].sum(1))
    return [diff.mean(),*np.quantile(means,[.025,.975])]

def main(stage):
    _,(train,train_y),(_,vy),(test,y)=load()
    models=SPARSE.copy()
    if stage!='sparse':
        models+=['mini','mini_fixed']
    if stage=='full':
        models+=['distil']
    pred={'majority':{c:np.full(len(y),np.bincount(train_y).argmax()) for c in CASES}}
    for name in models:
        with np.load('.scores/'+name+'.npz') as raw:
            pred[name]={c:raw[c].argmax(1) for c in CASES}
    comparisons=[('repair','both_aug'),('both_aug','both'),('char_aug','word_aug')]
    if stage!='sparse':
        with np.load('.scores/repair.npz') as a, np.load('.scores/mini_fixed.npz') as b:
            grid=select(a,b,vy)
            w=max(grid,key=lambda r:r[-1])[0]
            print('weight',w)
            write('validation.csv',['mini_weight','clean','two','mean'],grid)
            pred['fusion']={c:blend(a[c],b[c],w) for c in CASES}
        with np.load('.scores/both_aug.npz') as a, np.load('.scores/mini.npz') as b:
            pred['raw_mix']={c:blend(a[c],b[c],w) for c in CASES}
        comparisons += [('fusion',x) for x in ['raw_mix','mini_fixed','repair','mini']]
        if stage=='full':
            comparisons.append(('fusion','distil'))
    write('predictions.csv',['case','index','gold',*pred],
          ([c,i,int(y[i]),*(int(p[c][i]) for p in pred.values())] for c in CASES for i in range(len(y))))
    rows=[]
    for name,case_pred in pred.items():
        scores={}
        for case,z in case_pred.items():
            scores[case]=[np.mean(z==y),f1_score(y,z,average='macro')]
            rows.append([name,case,*scores[case]])
        avg=np.mean([scores[c] for c in REPEATS],axis=0)
        rows.append([name,'two_mean',*avg])
        print(name,*[round(x*100,2) for x in [*scores['clean'],scores['one'][0],*avg]])
    write('metrics.csv',['model','case','accuracy','macro_f1'],rows)
    write('paired.csv',['a','b','delta','low','high'],
          ([a,b,*comparison(pred[a],pred[b],y,test)] for a,b in comparisons))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['sparse','pair','full'],default='full')
    main(parser.parse_args().stage)

