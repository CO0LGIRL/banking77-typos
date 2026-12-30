"""Training-only lexicon and sparse classifier on the repaired view."""
import re
from collections import Counter
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from corpus import CASES, KEYS, load, view
from sparse import features

WORD = re.compile(r'\b[a-z]+\b')
PAIR = re.compile(r'\b([a-z]+) ([a-z]+)\b')

def variants(word):
    for j,c in enumerate(word):
        prefix, suffix = word[:j], word[j+1:]
        yield prefix+suffix
        yield prefix+c+c+suffix
        for d in KEYS[c]:
            yield prefix+d+suffix
        if suffix and suffix[0]!=c:
            yield prefix+suffix[0]+c+suffix[1:]

class Lexicon:
    def __init__(self, train):
        freq = Counter(w for text in train for w in WORD.findall(text))
        self.known = set(freq)
        self.index = {}
        # First match wins, with deterministic tie breaking.
        for w in sorted(freq,key=lambda w:(-freq[w],w)):
            if len(w)>=3 and freq[w]>=2:
                for v in variants(w):
                    if v not in freq:
                        self.index.setdefault(v,w)

    def __call__(self,text):
        # Greedily rejoin a split word only if at least one piece is unknown.
        def merge(m):
            a,b = m.groups()
            if a+b in self.known and (a not in self.known or b not in self.known):
                return a+b
            return m[0]
        spans = list(WORD.finditer(text))
        pieces, prev = [], 0
        for a,b in zip(spans,spans[1:]):
            if a.start()<prev or text[a.end():b.start()]!=' ':
                continue
            pair = text[a.start():b.end()]
            merged = PAIR.sub(merge,pair)
            if pair!=merged:
                pieces.extend((text[prev:a.start()],merged))
                prev=b.end()
        pieces.append(text[prev:])
        return WORD.sub(lambda m:self.index.get(m[0],m[0]),''.join(pieces))

def main():
    _, (train,y), (dev,_), (test,ty) = load()
    lex = Lexicon(train)
    vec = features('both').fit(train)
    X = normalize(vec.transform(train+view(train,'two0','train')))
    clf = LinearSVC(C=2, dual=True, random_state=77, max_iter=3000)
    clf.fit(X,np.tile(y,2),sample_weight=np.full(2*len(y),.5))
    scores = {}
    for c in ['dev','dev2']+CASES:
        texts = dev if c=='dev' else view(dev,'two0','dev') if c=='dev2' else view(test,c)
        fixed = [lex(t) for t in texts]
        scores[c] = clf.decision_function(normalize(vec.transform(fixed))).astype('float32')
        if c in CASES:
            print(c,np.mean(scores[c].argmax(1)==ty),sum(a!=b for a,b in zip(texts,fixed)),
                  sum(a==b for a,b in zip(test,fixed)),flush=True)
    np.savez_compressed('.scores/repair',**scores)

if __name__ == '__main__':
    main()

