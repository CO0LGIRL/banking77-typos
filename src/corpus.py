"""BANKING77 and paired, deterministic noise. Run scripts from the repo root."""
import csv
import hashlib
import json
import random
import re
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

HASHES = {
    'categories.json': '53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63',
    'train.csv': 'b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b',
    'test.csv': 'd12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d'}
DATA = Path('data')
KINDS = ('swap', 'delete', 'insert', 'neighbor', 'space')
CASES = ['clean', 'one', 'two0', 'two1', 'two2', *KINDS]
KEYS = {c: row[max(0,i-1):i]+row[i+1:i+2] for row in
        ('qwertyuiop','asdfghjkl','zxcvbnm') for i,c in enumerate(row)}

def load():
    for name, digest in HASHES.items():
        if hashlib.sha256((DATA/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Checksum failed: {name}')
    labels = json.loads((DATA/'categories.json').read_text())
    def read(split):
        with (DATA/f'{split}.csv').open(encoding='utf8', newline='') as f:
            rows = [(' '.join(r['text'].lower().split()), labels.index(r['category']))
                    for r in csv.DictReader(f)]
        return [r[0] for r in rows], np.array([r[1] for r in rows])
    x,y = read('train')
    test = read('test')
    held = set(test[0])
    seen = set()
    keep = []
    for i, t in enumerate(x):
        if t not in held and t not in seen:
            keep.append(i)
        seen.add(t)
    tr,va = train_test_split(keep, test_size=0.1, stratify=y[keep], random_state=77)
    def take(ids):
        return [x[i] for i in ids], y[ids]
    return labels, take(tr), take(va), test

def perturb(text, rng, n=1, kind=None):
    """Sample distinct original words. No changes to digits or punctuation."""
    spans = list(re.finditer(r'\b[a-z]{3,}\b', text))
    if kind == 'swap':
        spans = [s for s in spans if len(set(s.group())) > 1]
    edits = []
    for span in sorted(rng.sample(spans, min(n,len(spans))), key=lambda m:-m.start()):
        w = span.group()
        op = kind or rng.choice(KINDS)
        if op == 'swap':
            idx = [j for j in range(len(w)-1) if w[j] != w[j+1]]
            if not idx:
                continue
            j = rng.choice(idx)
            v = w[:j]+w[j:j+2][::-1]+w[j+2:]
        elif op == 'space':
            j = rng.randrange(1,len(w))
            v = w[:j]+' '+w[j:]
        else:
            j = rng.randrange(len(w))
            repl = {'delete':'', 'insert':w[j]*2,
                    'neighbor':rng.choice(KEYS[w[j]])}[op]
            v = w[:j]+repl+w[j+1:]
        text = text[:span.start()]+v+text[span.end():]
        edits.append((op,w,v))
    return text, edits

def view(texts, case, split='test', trace=False):
    if case == 'clean':
        return texts
    rng = random.Random(f'bank77/{split}/{case}')
    pairs = [perturb(t, rng, 2 if case.startswith('two') else 1,
                     case if case in KINDS else None) for t in texts]
    return pairs if trace else [p[0] for p in pairs]

if __name__ == '__main__':
    labels,train,val,test = load()
    for x,y in (train,val,test):
        print(len(x), len(set(x)),len(set(y)),np.min(np.bincount(y)),np.max(np.bincount(y)),np.mean([len(t.split()) for t in x]))
    for c in CASES[1:]:
        print(c,np.bincount([len(ed) for t,ed in view(test[0],c,trace=True)]))

