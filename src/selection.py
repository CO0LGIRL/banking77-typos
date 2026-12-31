"""Fix hyperparameters from repeated validation on normalized training rows only."""
import csv,json,sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from sparse import features
from weights import MODELS
from benchmark_data import benchmark

OUT=Path('results/v2')
SEEDS=(77,123,2026)
REG=(5,50)
GRID=[(c,a,b) for c in REG for a in (0.,.1,.2,.3,.4) for b in (0.,.2,.4)]
def std(z):
    return (z-z.mean(1,keepdims=True))/np.maximum(z.std(1,keepdims=True),1e-8)

def dense_head(t,y,v,c):
    model=LogisticRegression(C=c,solver='lbfgs',max_iter=400,tol=1e-5)
    model.fit(t,y)
    return model.decision_function(v).astype('float32')

def heads(x,y,fit,queries,reg):
    vec=features('both').fit([x[i] for i in fit])
    train=normalize(vec.transform([x[i] for i in fit]))
    svc=LinearSVC(C=2,dual=True,max_iter=3000,random_state=77).fit(train,y[fit])
    text=queries['texts']
    sparse=std(svc.decision_function(normalize(vec.transform(text)))).astype('float32')
    dense={c:[] for c in reg}
    near=[]
    for name in MODELS:
        all_x=queries[name]
        ref,values=all_x[0][fit],all_x[1]
        mu=ref.mean(0)
        ref,values=normalize(ref-mu),normalize(values-mu)
        for c in reg:
            z=dense_head(ref,y[fit],values,c)
            dense[c].append(std(z))
        # Smooth vote among the nearest 32 training vectors, no test-test edges.
        votes=[]
        for i in range(0,len(values),256):
            s=values[i:i+256]@ref.T
            nn=np.argpartition(s,-32,axis=1)[:,-32:]
            sims=np.take_along_axis(s,nn,axis=1)
            w=np.exp((sims-sims.max(1,keepdims=True))/.08)
            vote=np.zeros((len(s),77),dtype=np.float32)
            np.add.at(vote,(np.arange(len(s))[:,None],y[fit][nn]),w)
            votes.append(vote)
        near.append(std(np.log1p(np.vstack(votes))))
        print('head',name,flush=True)
    return sparse,dense,np.mean(near,0)

def mix(heads,spec):
    sparse,dense,near=heads
    c,a,b=spec
    return (1-a-b)*np.mean(dense[c],axis=0)+a*sparse+b*near

def select():
    x,y,ids,_,_=benchmark()
    X={k:np.load('.features/'+k+'.npz')['train'] for k in MODELS}
    rows=[]
    for seed in SEEDS:
        fit,val=train_test_split(ids,test_size=1000,stratify=y[ids],random_state=seed)
        query={k:(v,v[val]) for k,v in X.items()}
        query['texts']=[x[i] for i in val]
        h=heads(x,y,fit,query,REG)
        rows.append([int(np.sum(mix(h,s).argmax(1)==y[val])) for s in GRID])
        print('split',seed,'best',max(rows[-1]),flush=True)
    scores=np.array(rows).T
    winner=GRID[scores.sum(1).argmax()]
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'search.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['C','sparse','neighbors',*[f'correct_{s}' for s in SEEDS],'mean_accuracy'])
        for cfg,line in zip(GRID,scores):
            writer.writerow([*cfg,*line,line.mean()/1000])
    (OUT/'selection.json').write_text(json.dumps({'spec':winner,'seeds':SEEDS,
        'space_fraction':1/3,'rule':'Maximize mean validation accuracy. Break ties in grid order.'},indent=2)+'\n')
    print(winner,scores.sum(1).max()/3000)

def predict():
    x,y,ids,cases,_=benchmark()
    spec=json.loads((OUT/'selection.json').read_text())['spec']
    query={'texts':sum(cases.values(),[])}
    for k in MODELS:
        z=np.load('.features/'+k+'.npz')
        query[k]=(z['train'],np.vstack([z[c] for c in cases]))
    for tag,fit in [('full',np.arange(len(x))),('filtered',ids)]:
        h=heads(x,y,fit,query,[spec[0]])
        out={'ensemble':mix(h,spec),'sparse':h[0],'nearest':h[2],**dict(zip(MODELS,h[1][spec[0]]))}
        np.savez('.features/'+tag,**{k:v.reshape(len(cases),-1,77) for k,v in out.items()})

if __name__=='__main__':
    with threadpool_limits(limits=3):
        if 'predict' not in sys.argv:
            select()
        if 'select' not in sys.argv:
            predict()

