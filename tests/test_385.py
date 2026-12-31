import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark_data import benchmark
from check_385 import validate, holm, check, PRIMARY
from repair import Lexicon


def test_new_labels_and_disjoint_texts():
    rows = validate()
    assert set(r['intent'] for r in rows) == set(json.loads(Path('data/categories.json').read_text()))
    train, _, _, cases, _ = benchmark()
    def normalize(s):
        return re.sub('[^a-z0-9]', '', s.lower())
    original = {normalize(t) for t in train + cases['clean']}
    assert all(normalize(r[k]) not in original for r in rows for k in ('typed', 'clean'))


def test_spans_and_repair():
    rows = validate()
    assert Counter(r['edit_family'] for r in rows) == {
        'swap':106,'deletion':85,'substitution':73,'repeat':59,
        'split':57,'insertion':4,'compound':1}
    lex = Lexicon(benchmark()[0])
    assert sum(lex(r['typed']) == r['clean'] for r in rows) == 273
    assert sum(lex(r['clean']) != r['clean'] for r in rows) == 12


def test_holm_in_input_order():
    np.testing.assert_allclose(holm([.03,.01,.02,.4]), [.06,.04,.06,.4])


def test_published_tables():
    data = check()
    scores = {r[0]:r[3] for r in data['scores'][1:]}
    assert len(scores) == 16 and len(data['paired']) == 16
    for _,other,delta,lo,hi,wins,losses,p,adjusted in data['paired'][1:]:
        assert scores[PRIMARY] - scores[other] == wins - losses
        assert np.isclose(delta, (wins-losses)/385)
        assert lo <= delta <= hi and p <= adjusted <= 1

