"""Paired ablation. The same full-data classifier sees corrupted text without repair."""
from threadpoolctl import threadpool_limits
import numpy as np
import torch
import json
from benchmark_data import benchmark,unique_texts
from corpus import view
from embed import device,embed
from selection import MODELS,OUT,heads,mix,std

def main():
    x,y,_,cases,ty=benchmark()
    cfg=json.loads((OUT/'selection.json').read_text())
    spec,w=cfg['spec'],cfg['space_fraction']
    keys=['two0','two1','two2']
    raw={c:view(cases['clean'],c) for c in keys}
    unique,index=unique_texts([],raw)
    query={'texts':sum(raw.values(),[])}
    for k in MODELS:
        features=embed(k,unique)
        train=np.load('.features/'+k+'.npz')['train']
        query[k]=(train,np.vstack([features[index[c]] for c in keys]))
        if device()=='mps':
            torch.mps.empty_cache()
    with threadpool_limits(limits=3):
        h=heads(x,y,np.arange(len(y)),query,[spec[0]])
    base=mix(h,spec).reshape(len(keys),-1,77)
    space=np.load('.features/space.npz')
    joint=np.stack([(1-w)*std(z)+w*std(space[k+'_raw']) for k,z in zip(keys,base)])
    np.savez('.features/unrepaired',ensemble=base,hybrid=joint)
if __name__=='__main__':
    torch.set_num_threads(4)
    main()

