"""Sensitivity to training composition, keeping the public SPACE checkpoint fixed."""
import csv,json
import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from benchmark_data import benchmark
from selection import MODELS,SEEDS,heads,mix,std,OUT

def main():
    x,y,ids,cases,test=benchmark()
    cfg=json.loads((OUT/'selection.json').read_text())
    spec=cfg['spec']
    w=cfg['space_fraction']
    keys=list(cases)
    q={'texts':sum(cases.values(),[])}
    for k in MODELS:
        z=np.load('.features/'+k+'.npz')
        q[k]=(z['train'],np.vstack([z[c] for c in keys]))
    space=np.load('.features/space.npz')
    predictions={}
    for seed in SEEDS:
        fit,_=train_test_split(ids,test_size=1000,stratify=y[ids],random_state=seed)
        h=heads(x,y,fit,q,[spec[0]])
        raw=mix(h,spec).reshape(len(keys),-1,77)
        joint=np.stack([(1-w)*std(c)+w*std(space[k]) for k,c in zip(keys,raw)])
        for label,scores in [('standalone',raw),('hybrid',joint)]:
            p=scores[0].argmax(1)
            predictions[f'{label}_{seed}']=p
            print(label,seed,(p==test).sum(),flush=True)
    with (OUT/'stability.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['index','gold',*predictions])
        writer.writerows(zip(range(len(test)),test,*predictions.values()))

if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()

