"""Download public data and optionally pinned model files. No tokens required."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from corpus import HASHES

MODELS = {
    'sentence-transformers/all-MiniLM-L6-v2':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
    'distilbert/distilbert-base-uncased':'12040accade4e8a0f71eabdb258fecc2e7e948be'}
def get(url,path,sha):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==sha:
        return
    tmp = path.with_suffix(path.suffix+'.part')
    subprocess.run(['curl','-fsSL','--retry','3',url,'-o',str(tmp)],check=True)
    if hashlib.sha256(tmp.read_bytes()).hexdigest()!=sha:
        raise ValueError(f'Checksum failed for {path}')
    tmp.replace(path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',action='store_true')
    args = parser.parse_args()
    for folder in ['results','.scores','report']:
        Path(folder).mkdir(exist_ok=True)
    for name,digest in HASHES.items():
        get('https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/'+name,
            Path('data')/name,digest)
    if args.models:
        for record in Path('models.sha256').read_text().splitlines():
            sha,rel = record.split()
            path = Path(rel)
            repo = next(r for r in MODELS if r.split('/')[-1]==path.parent.name)
            get(f'https://huggingface.co/{repo}/resolve/{MODELS[repo]}/{path.name}',path,sha)

