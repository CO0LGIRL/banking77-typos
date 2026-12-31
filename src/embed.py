"""Cache embeddings, without training or evaluating on the test labels."""
import sys,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
from weights import MODELS
from benchmark_data import benchmark,unique_texts

def device():
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

@torch.inference_mode()
def embed(key,texts):
    path=Path('.models')/MODELS[key][0].split('/')[-1]
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModel.from_pretrained(path,local_files_only=True,use_safetensors=True).eval()
    target=device()
    if target!='cpu':
        model.half()
    model.to(target)
    print(key,len(texts),target,flush=True)
    if key=='e5':
        texts=['query: '+t for t in texts]
    enc=tok(texts,truncation=True,max_length=96,padding=False)
    lengths=np.array(list(map(len,enc['input_ids'])))
    Z=np.zeros((len(texts),model.config.hidden_size),dtype='float32')
    start=time.monotonic()
    for lo,hi in zip((0,16,24,32,48,64),(16,24,32,48,64,96)):
        ids=np.where((lengths>lo)&(lengths<=hi))[0]
        if not len(ids):
            continue
        for offset in range(0,len(ids),128):
            idx=ids[offset:offset+128]
            batch={k:torch.tensor([list(v[i])+[tok.pad_token_id if k=='input_ids' else 0]*(hi-len(v[i])) for i in idx],device=target)
                   for k,v in enc.items()}
            hidden=model(**batch).last_hidden_state.float()
            mask=batch['attention_mask'].unsqueeze(-1)
            pooled=hidden[:,0] if key=='bge' else (hidden*mask).sum(1)/mask.sum(1)
            Z[idx]=torch.nn.functional.normalize(pooled,dim=1).cpu().numpy()
        print('length',hi,len(ids),round(time.monotonic()-start,1),flush=True)
    assert np.isfinite(Z).all() and np.min(np.linalg.norm(Z,axis=1))>.99
    return Z

if __name__=='__main__':
    torch.set_num_threads(4)
    train,_,_,cases,_=benchmark()
    texts,indices=unique_texts(train,cases)
    Path('.features').mkdir(exist_ok=True)
    for name in sys.argv[1:] or MODELS:
        Z=embed(name,texts)
        np.savez('.features/'+name,**{k:Z[idx] for k,idx in indices.items()})
        print(name,'saved',flush=True)
        if device()=='mps':
            torch.mps.empty_cache()

