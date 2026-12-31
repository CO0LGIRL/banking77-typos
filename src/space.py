"""Independent inference for the public ModelScope SPACE intent checkpoint.

Single-turn benchmark serialization, not the interactive duplicate-query pipeline.
See the pinned ModelScope 1.25.0 intent_field.py and unified_transformer.py.
"""
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import BertTokenizerFast
from benchmark_data import benchmark,unique_texts
from corpus import view
from fetch_space import folder,weights,check
from embed import device

def load_state(target):
    if not check():
        raise ValueError('Run python src/fetch_space.py first')
    for f,digest in [('vocab.txt','07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'),
                     ('categories.json','53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63')]:
        assert hashlib.sha256((folder/f).read_bytes()).hexdigest()==digest
    data=torch.load(weights,map_location='cpu',weights_only=True)
    return {k.removeprefix('module.'):v.float().to(target) for k,v in data.items()
            if isinstance(v,torch.Tensor) and 'mlm' not in k}

def logits(ids,state):
    def linear(x,p):
        return F.linear(x,state[p+'.weight'],state[p+'.bias'])
    def norm(x,p):
        return F.layer_norm(x,(768,),state[p+'.weight'],state[p+'.bias'],1e-12)
    B,S=ids.shape
    d=ids.device
    prompt=torch.arange(29,34,device=d).expand(B,-1)
    w=state['embedder.token_embedding.weight']
    src=F.embedding(ids,w)+state['embedder.pos_embedding.weight'][:S]
    src=src+state['embedder.type_embedding.weight'][1]+state['embedder.turn_embedding.weight'][1]
    h=norm(torch.cat([src,F.embedding(prompt,w)],dim=1),'embed_layer_norm')
    n=S+5
    i=torch.arange(n,device=d)
    permit=(i[None,:]<S) | (i[:,None]>=i[None,:])
    valid=torch.cat([ids!=0,prompt!=0],dim=1)
    attend=permit[None,None,:,:] & valid[:,None,None,:]
    for depth in range(12):
        p=f'layers.{depth}.'
        packed=linear(h,p+'attn.linear_qkv').reshape(B,n,3,12,64)
        q,k,v=packed.permute(2,0,3,1,4).unbind(0)
        ctx=F.scaled_dot_product_attention(q,k,v,attn_mask=attend)
        att=linear(ctx.transpose(1,2).reshape(B,n,768),p+'attn.linear_out')
        h=norm(h+att,p+'attn_norm')
        ff=linear(F.gelu(linear(h,p+'ff.linear_hidden.0')),p+'ff.linear_out')
        h=norm(h+ff,p+'ff_norm')
    return linear(h[:,-1],'intent_classifier')

@torch.inference_mode()
def run():
    target=device()
    state=load_state(target)
    tok=BertTokenizerFast(vocab_file=str(folder/'vocab.txt'),do_lower_case=True)
    _,_,_,cases,_=benchmark()
    for c in ('two0','two1','two2'):
        cases[c+'_raw']=view(cases['clean'],c)
    probes=['what do i need to do for the card activation?',
            'if i make a mistake can i cancel the transaction?',
            'what can i do if my card still hasn\'t arrived after 2 weeks?',
            'my card is lost! please help me!','can you help me track my card?',
            'how do i add an existing card to the app?']
    texts,index=unique_texts(probes,cases)
    ids=[[13]+row[-50:]+[7] for row in tok(texts,add_special_tokens=False)['input_ids']]
    result=np.empty((len(texts),77),dtype=np.float32)
    sizes=np.array([len(row) for row in ids])
    for lo,hi in zip((0,16,24,32,40),(16,24,32,40,52)):
        indices=np.flatnonzero((sizes>lo)&(sizes<=hi))
        for start in range(0,len(indices),96):
            idx=indices[start:start+96]
            data=torch.tensor([ids[j]+[0]*(hi-len(ids[j])) for j in idx],device=target)
            result[idx]=logits(data,state).cpu().numpy()
        print('length',hi,len(indices),flush=True)
    assert np.isfinite(result).all()
    import json
    labels=json.loads((folder/'categories.json').read_text())
    print('model-card checks',[labels[i] for i in result[index['train']].argmax(1)])
    np.savez('.features/space',**{k:result[v] for k,v in index.items() if k!='train'})

if __name__=='__main__':
    run()

