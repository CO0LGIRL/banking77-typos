"""Canonical ordering of the original training and evaluation inputs."""
import csv
from pathlib import Path
import numpy as np
from corpus import load,view
from repair import Lexicon

def benchmark():
    labels,(train,_),(dev,_),(test,ty)=load()
    with Path('data/train.csv').open(encoding='utf8',newline='') as f:
        rows=[(' '.join(r['text'].lower().split()),labels.index(r['category']))
              for r in csv.DictReader(f)]
    full=[r[0] for r in rows]
    y=np.array([r[1] for r in rows])
    first={}
    for i,t in enumerate(full):
        first.setdefault(t,i)
    filtered=np.array(sorted(first[t] for t in train+dev))
    assert len(filtered)==9992 and not set(full[i] for i in filtered).intersection(test)
    lex=Lexicon(full)
    cases={'clean':test, 'original_fixed':[lex(t) for t in test]}
    for c in ('two0','two1','two2'):
        cases[c]=[lex(t) for t in view(test,c)]
    return full,y,filtered,cases,ty

def unique_texts(train,cases):
    unique= list(dict.fromkeys(train+sum(list(cases.values()),[])))
    lookup={s:i for i,s in enumerate(unique)}
    return unique,{name:np.array([lookup[s] for s in rows]) for name,rows in
                   {'train':train,**cases}.items()}

