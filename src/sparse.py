"""Controlled factorial experiment. All IDF weights are learned on clean training data."""
from time import perf_counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from corpus import CASES, load, view

def features(name):
    parts = [('word', TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),
             ('char', TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True,min_df=2))]
    return FeatureUnion([p for p in parts if name in (p[0],'both')])

def main():
    labels, (train,y), (dev,dy), (test,ty) = load()
    for name in ['word','char','both']:
        vec = features(name).fit(train)
        X = normalize(vec.transform(train+view(train,'two0','train')))
        n = len(y)
        print(name,X.shape,flush=True)
        models = {}
        for tag in [name,name+'_aug']:
            aug = tag.endswith('_aug')
            start = perf_counter()
            # Same total sample weight for each original training utterance.
            clf = LinearSVC(C=2, dual=True, random_state=77, max_iter=3000)
            if aug:
                clf.fit(X,np.tile(y,2),sample_weight=np.full(2*n,.5))
            else:
                clf.fit(X[:n],y)
            models[tag] = clf
            print(tag,'fit seconds',round(perf_counter()-start,2),flush=True)
        scores = {k:{} for k in models}
        for c in ['dev','dev2']+CASES:
            texts = dev if c=='dev' else view(dev,'two0','dev') if c=='dev2' else view(test,c)
            mat = normalize(vec.transform(texts))
            for tag,clf in models.items():
                scores[tag][c] = clf.decision_function(mat).astype('float32')
        for tag,z in scores.items():
            np.savez_compressed('.scores/'+tag,**z)
            print(tag,[(k,round(float(np.mean(z[k].argmax(1)==ty)),4)) for k in CASES[:5]],flush=True)

if __name__ == '__main__':
    main()

