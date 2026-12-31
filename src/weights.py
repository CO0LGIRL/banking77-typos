"""Fetch only data files from fixed public Hugging Face model revisions."""
import subprocess
from pathlib import Path
import sys
MODELS={
 'mini':('sentence-transformers/all-MiniLM-L6-v2','1110a243fdf4706b3f48f1d95db1a4f5529b4d41'),
 'bge':('BAAI/bge-base-en-v1.5','a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'),
 'e5':('intfloat/e5-base-v2','f52bf8ec8c7124536f0efb74aca902b2995e5bcd'),
 'mpnet':('sentence-transformers/all-mpnet-base-v2','e8c3b32edf5434bc2275fc9bab85f82640a19130')}
def get(key):
    repo,rev=MODELS[key]
    folder=Path('.models')/repo.split('/')[-1]
    folder.mkdir(exist_ok=True,parents=True)
    for name in ('config.json','tokenizer_config.json','tokenizer.json','vocab.txt','model.safetensors'):
        f=folder/name
        if not f.exists():
            tmp=f.with_suffix(f.suffix+'.part')
            subprocess.run(['curl','-fsSL','--retry','3','--max-time','420',
                            f'https://huggingface.co/{repo}/resolve/{rev}/{name}','-o',str(tmp)],check=True)
            tmp.replace(f)
    print(key,'ready',flush=True)
if __name__=='__main__':
    for key in sys.argv[1:] or MODELS:
        get(key)

