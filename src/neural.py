"""One neural run. Weights are loaded only from local safetensors."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
from corpus import CASES, load, view

def main(mode, epochs):
    torch.manual_seed(77)
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(device, mode, flush=True)
    labels, (train,y), (dev,dy), (test,ty) = load()
    mini = mode.startswith('mini')
    path = Path('.models')/('all-MiniLM-L6-v2' if mini else 'distilbert-base-uncased')
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    def encode(texts):
        return tok(texts, padding='max_length', truncation=True, max_length=48, return_tensors='pt')
    if mini:
        model = AutoModel.from_pretrained(path, use_safetensors=True).to(device)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            path, num_labels=len(labels), use_safetensors=True).to(device)

    @torch.no_grad()
    def infer(texts):
        model.eval()
        enc = encode(texts)
        reps = []
        for j in range(0,len(texts),96):
            args = {k:v[j:j+96].to(device) for k,v in enc.items()}
            out = model(**args)
            if mini:
                mask = args['attention_mask'].unsqueeze(-1)
                z = (out.last_hidden_state*mask).sum(1)/mask.sum(1)
                z = torch.nn.functional.normalize(z,dim=1)
            else:
                z = out.logits
            reps.append(z.cpu().numpy())
        return np.vstack(reps)

    tick = time.perf_counter()
    if mini:
        X = infer(train)
        clf = LogisticRegression(C=20, max_iter=500).fit(X,y)
        def predict(texts):
            return clf.decision_function(infer(texts))
    else:
        batch = 32
        enc = encode(train)
        target = torch.tensor(y,dtype=torch.long)
        opt = torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.01)
        steps = epochs*((len(y)+batch-1)//batch)
        sched = torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min((s+1)/(.1*steps), (steps-s)/(.9*steps)))
        best = -1
        for e in range(epochs):
            model.train()
            for b,idx in enumerate(torch.randperm(len(y)).split(batch)):
                opt.zero_grad(set_to_none=True)
                out = model(**{k:v[idx].to(device) for k,v in enc.items()}, labels=target[idx].to(device))
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                sched.step()
                if b%50 == 0:
                    print(e+1,b,round(out.loss.item(),3),round(time.perf_counter()-tick,1),flush=True)
            acc = np.mean(infer(dev).argmax(1)==dy)
            print('epoch',e+1,'dev',acc,flush=True)
            if acc > best:
                best = acc
                state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(state)
        predict = infer
    print('fit seconds',time.perf_counter()-tick,flush=True)
    if mode == 'mini_fixed':
        from repair import Lexicon
        lex = Lexicon(train)
    scores = {}
    cache = {}
    for case in ['dev','dev2']+CASES:
        texts = dev if case=='dev' else view(dev,'two0','dev') if case=='dev2' else view(test,case)
        start = time.perf_counter()
        if mode == 'mini_fixed':
            texts = [lex(t) for t in texts]
            unique = list(dict.fromkeys(t for t in texts if t not in cache))
            if unique:
                cache.update(zip(unique,predict(unique)))
            scores[case] = np.asarray([cache[t] for t in texts],dtype='float32')
        else:
            scores[case] = predict(texts).astype('float32')
        print(case, np.mean(scores[case].argmax(1)==(dy if case.startswith('dev') else ty)),
              time.perf_counter()-start,flush=True)
    np.savez_compressed('.scores/'+mode,**scores)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['mini','mini_fixed','distil'])
    parser.add_argument('--epochs',type=int,default=5)
    args = parser.parse_args()
    main(args.mode,args.epochs)

