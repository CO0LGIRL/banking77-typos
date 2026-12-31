import numpy as np
from benchmark_data import benchmark,unique_texts
from selection import std,mix
from benchmark import paired

def test_full_protocol_and_removed_overlap():
    x,y,keep,cases,t=benchmark()
    assert len(x)==len(y)==10003 and len(keep)==9992
    assert len(set(x[i] for i in keep))==len(keep)
    assert not set(x[i] for i in keep).intersection(cases['clean'])
    assert all(len(v)==len(t)==3080 for v in cases.values())

def test_embedding_cache_preserves_order_and_multiplicity():
    unique,ids=unique_texts(['b','a','b'],{'clean':['d','a','z','z']})
    assert [unique[i] for i in ids['train']]==['b','a','b']
    assert [unique[i] for i in ids['clean']]==['d','a','z','z']

def test_scaling_per_query():
    x=np.array([[1.,2.,3.],[4.,4.,4.]])
    np.testing.assert_allclose(std(x),std(3*x+4))
    assert np.isfinite(std(x)).all()
    np.testing.assert_allclose(std(x)[1],0)

def test_mix_weights():
    block=np.ones((5,77))
    h=(block*11,{50:[block*3,block*5]},block*2)
    np.testing.assert_allclose(mix(h,[50,0.,.2]),block*3.6)

def test_paired_rows_and_draws():
    a=np.array([[0,1,1],[0,0,1]])
    b=np.array([[1,1,0],[1,1,1]])
    delta,lo,hi,w,l,p=paired(a,b,np.array([0,0,1]),np.array([0,0,1]))
    assert (w,l,p)==(4,0,'')
    assert lo<=delta<=hi
    np.testing.assert_allclose(delta,4/6)

