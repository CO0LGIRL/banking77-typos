"""Create a self-contained offline review form with no per-row labels or predictions."""
import csv
import json
from pathlib import Path


def build():
    with Path('dataset/banking_typos_385.csv').open(encoding='utf8',newline='') as f:
        rows = list(csv.DictReader(f))
    tasks = [[r['id'],r['typed']] for r in rows]
    labels = sorted({r['intent'] for r in rows}, key=str.lower)
    template = Path('dataset/review_template.html').read_text(encoding='utf8')
    data = json.dumps([tasks,labels],ensure_ascii=True).replace('<',r'\u003c')
    output = Path('.cache/review_385.html')
    output.parent.mkdir(exist_ok=True)
    output.write_text(template.replace('/*DATA*/null',data),encoding='utf8')
    print(output.resolve())


if __name__ == '__main__':
    build()
