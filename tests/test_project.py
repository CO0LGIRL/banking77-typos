import random
import numpy as np
import pytest
from corpus import CASES, KINDS, load, perturb, view
from repair import Lexicon
from sparse import features

@pytest.fixture(scope='module')
def dataset():
    return load()

def test_disjoint_partitions(dataset):
    labels,(train,y),(dev,v),(test,t) = dataset
    assert (len(train),len(dev),len(test))==(8992,1000,3080)
    assert not (set(train)&set(dev) or set(dev)&set(test) or set(train)&set(test))
    assert len(labels)==77 and set(y)==set(v)==set(t)==set(range(77))
    assert np.all(np.bincount(t)==40)

@pytest.mark.parametrize('kind',KINDS)
def test_edit_semantics(kind):
    s,edits=perturb('card 123!',random.Random(42),kind=kind)
    assert s.endswith(' 123!') and edits[0][:2]==(kind,'card')
    assert s!='card 123!'
    delta={'swap':0,'neighbor':0,'space':1,'insert':1,'delete':-1}
    assert len(s)-len('card 123!')==delta[kind]

@pytest.mark.parametrize('case',CASES[1:])
def test_reproducibility_and_edit_counts(dataset,case):
    test=dataset[-1][0]
    pairs=view(test,case,trace=True)
    assert [s for s,_ in pairs]==view(test,case)
    assert all(len(edits)==(2 if case.startswith('two') else 1) for _,edits in pairs)

def test_short_and_repeated():
    assert perturb('a 7!!', random.Random(1))==('a 7!!',[])
    assert perturb('aaa', random.Random(1),kind='swap')==('aaa',[])

def test_lexicon():
    f=Lexicon(['card card cash cash car'])
    assert f('cadr ccard ca sh')=='card card cash'
    assert f('car')=='car'

def test_heldout_words_are_not_learned():
    vec=features('both').fit(['pay by card','card and cash'])
    assert vec.transform(['zzzzzz']).nnz==0

