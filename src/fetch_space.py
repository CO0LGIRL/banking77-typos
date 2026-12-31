"""Download SPACE-3 in resumable parts and check ModelScope's published digest."""
from pathlib import Path
import concurrent.futures
import hashlib,subprocess
ROOT='https://www.modelscope.cn/models/damo/nlp_space_dialog-intent-prediction/resolve/master/'
DIGEST='645cea1a1ab52e32739096896ecf723472575f0edeb4e6afba884749302ccd80'
SIZE=440771398
folder=Path('.models/space')
weights=folder/'pytorch_model.bin'

def check():
    return (weights.exists() and weights.stat().st_size==SIZE and
            hashlib.sha256(weights.read_bytes()).hexdigest()==DIGEST)

def fetch(bounds):
    lo,hi=bounds
    dst=folder/f'{lo}-{hi}.part'
    if not dst.exists() or dst.stat().st_size!=hi-lo:
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','360','--range',f'{lo}-{hi-1}',
                        ROOT+weights.name,'-o',str(dst)],check=True)
    assert dst.stat().st_size==hi-lo
    print('part',lo,hi,flush=True)
    return dst

if __name__=='__main__':
    folder.mkdir(parents=True,exist_ok=True)
    for name in ('vocab.txt','configuration.json','categories.json'):
        if not (folder/name).exists():
            subprocess.run(['curl','-fsSL','--retry','3',ROOT+name,'-o',str(folder/name)],check=True)
    if not check():
        start=weights.stat().st_size if weights.exists() and weights.stat().st_size<SIZE else 0
        chunks=[(i,min(i+32000000,SIZE)) for i in range(start,SIZE,32000000)]
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            parts=list(pool.map(fetch,chunks))
        with weights.open('ab' if start else 'wb') as out:
            for part in parts:
                out.write(part.read_bytes())
        if not check():
            raise ValueError('SPACE checkpoint SHA-256 mismatch')
    print('SPACE verified')
