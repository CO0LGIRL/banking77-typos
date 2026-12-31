"""Frozen-model inference on Banking Typos 385. Run from the repository root."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from transformers import BertTokenizerFast

from benchmark_data import benchmark
from embed import device, embed
from repair import Lexicon
from selection import MODELS, heads, mix, std
from space import load_state, logits, folder

OUT = Path('results/v3')


@torch.inference_mode()
def space_scores(texts):
    target = device()
    state = load_state(target)
    tok = BertTokenizerFast(vocab_file=str(folder/'vocab.txt'), do_lower_case=True)
    ids = [[13] + row[-50:] + [7] for row in tok(texts, add_special_tokens=False)['input_ids']]
    result = np.empty((len(texts), 77), dtype=np.float32)
    sizes = np.array([len(row) for row in ids])
    for lo, hi in zip((0, 16, 24, 32, 40), (16, 24, 32, 40, 52)):
        indices = np.flatnonzero((sizes > lo) & (sizes <= hi))
        for start in range(0, len(indices), 96):
            idx = indices[start:start+96]
            data = torch.tensor([ids[j]+[0]*(hi-len(ids[j])) for j in idx], device=target)
            result[idx] = logits(data, state).cpu().numpy()
    assert np.isfinite(result).all()
    return result


def predict(inputs):
    torch.set_num_threads(4)
    cfg = json.loads(Path('results/v2/selection.json').read_text())
    spec, w = cfg['spec'], cfg['space_fraction']
    assert spec == [50, 0, 0.2] and w == 1/3
    x, y, _, _, _ = benchmark()
    lex = Lexicon(x)
    texts = inputs + [lex(t) for t in inputs]
    unique, index = np.unique(texts, return_inverse=True)
    queries = {'texts': unique.tolist()}
    for key in MODELS:
        train = np.load('.features/'+key+'.npz')['train']
        queries[key] = (train, embed(key, queries['texts']))
        if device() == 'mps':
            torch.mps.empty_cache()
    with threadpool_limits(limits=3):
        h = heads(x, y, np.arange(len(y)), queries, [spec[0]])
    ensemble = mix(h, spec)
    space = space_scores(queries['texts'])
    scores = {'svm': h[0], **dict(zip(MODELS, h[1][spec[0]])),
              'ensemble': ensemble, 'space': space,
              'hybrid': (1-w)*std(ensemble) + w*std(space)}
    labels = np.array(json.loads(Path('data/categories.json').read_text()))
    return {key+'_'+mode: labels[z.argmax(1)[part]]
            for key, z in scores.items()
            for mode, part in zip(('raw', 'repair'), np.split(index, 2))}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with open('dataset/banking_typos_385.csv', encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    pairs = [(r, case) for case in ('clean', 'typed') for r in rows]
    predictions = predict([r[case] for r, case in pairs])
    with (OUT/'predictions.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['id', 'condition', 'gold', *predictions])
        for i, (r, case) in enumerate(pairs):
            writer.writerow([r['id'], case, r['intent'], *[p[i] for p in predictions.values()]])


if __name__ == '__main__':
    main()
