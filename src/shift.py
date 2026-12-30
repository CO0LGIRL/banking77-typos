"""Additional stress check with insertions the repair channel does not model."""
import random
import re
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from repair import Lexicon
from sparse import features
from corpus import load,view

def shift(text,rng):
    spans=list(re.finditer(r'\b[a-z]{3,}\b', text))
    for s in sorted(rng.sample(spans,min(2,len(spans))), key=lambda m:-m.start()):
        j=rng.randrange(s.start()+1,s.end())
        options=sorted(set('abcdefghijklmnopqrstuvwxyz')-set(text[j-1:j+1]))
        text=text[:j]+rng.choice(options)+text[j:]
    return text

def main():
    _,(train,y),_,(test,ty)=load()
    rng=random.Random(301)
    noisy=[shift(t,rng) for t in test]
    lex=Lexicon(train)
    pred={}
    for channel in ['both','char']:
        vec=features(channel).fit(train)
        X=normalize(vec.transform(train+view(train,'two0','train')))
        clf=LinearSVC(C=2,dual=True,random_state=77,max_iter=3000)
        clf.fit(X,np.tile(y,2),sample_weight=np.full(2*len(y),.5))
        for tag,texts in [('raw',noisy),('fixed',[lex(s) for s in noisy])]:
            name=channel+'_'+tag
            pred[name]=clf.predict(normalize(vec.transform(texts)))
            print(name,np.mean(ty==pred[name]),flush=True)
    np.savetxt('results/shift.csv',np.column_stack([ty,*pred.values()]),fmt='%d',delimiter=',',
               header='gold,'+','.join(pred),comments='')

if __name__=='__main__':
    main()

