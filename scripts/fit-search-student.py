"""Distill the 4x visit distribution and top action into a shared normal-search reranker."""
import hashlib
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/runs/f60-search-student-v1'


def read(p): return json.loads(p.read_bytes())


def fit():
    start=time.monotonic()
    assert read(RUN/'collection.json')['games']==1024
    files=sorted((RUN/'examples').glob('*.json'))
    assert len(files)==1024
    groups=sorted({f.stem.rsplit('-',1)[0] for f in files},key=lambda s:hashlib.sha256(('f60-dev/'+s).encode()).digest())
    assert len(groups)==512
    validation=set(groups[:102])
    X=[]; targets=[]; legal=[]; groups_valid=[]; teacher=[]; fast=[]
    for file in files:
        for r in read(file):
            x=np.zeros((14,52),np.float32)
            ok=np.zeros(14,bool)
            for a,v in r['inputs'].items():
                x[int(a)]=v; ok[int(a)]=True
            assert ok[r['fast']]
            t=np.array([r['target'].get(str(a),0.) for a in range(14)])
            t=t/t.sum()*.65
            t[r['teacher']]+=.35
            t*=ok
            X.append(x);targets.append(t);legal.append(ok);groups_valid.append(file.stem.rsplit('-',1)[0] in validation)
            teacher.append(r['teacher']);fast.append(r['fast'])
    X=np.stack(X); legal=np.array(legal);targets=np.array(targets,dtype=np.float32)
    val=np.array(groups_valid);teacher=np.array(teacher); fast=np.array(fast)
    mass=targets.sum(1)
    targets=targets/np.maximum(1e-10,mass[:,None])
    validrows=val & (mass>0)
    train_ids=np.where(~val & (mass>0))[0]
    raw=X[~val][legal[~val]].astype(np.float64)
    mean=raw.mean(0).astype(np.float32); scale=np.maximum(.02,raw.std(0)).astype(np.float32)
    base=X[:,:,0].copy()
    X=(X-mean)/scale
    rng=np.random.default_rng(60001)
    params=(jnp.asarray(rng.normal(0,1/math.sqrt(52),(52,24)),dtype=jnp.float32),jnp.zeros(24),jnp.zeros(24))
    m=jax.tree.map(jnp.zeros_like,params);v=jax.tree.map(jnp.zeros_like,params)
    def logits(p,x,b,mask):
        w,bias,out=p
        return jnp.where(mask,b+jnp.tanh(x@w+bias)@out,-1e8)
    def loss(p,x,b,mask,t):
        return -jnp.mean(jnp.sum(t*jax.nn.log_softmax(logits(p,x,b,mask),axis=1),axis=1))
    @jax.jit
    def step(p,m,v,n,x,b,mask,t):
        g=jax.grad(loss)(p,x,b,mask,t)
        m=jax.tree.map(lambda u,h:.9*u+.1*h,m,g)
        v=jax.tree.map(lambda u,h:.999*u+.001*h*h,v,g)
        p=jax.tree.map(lambda w,a,c:w-.0015*(a/(1-.9**n))/(jnp.sqrt(c/(1-.999**n))+1e-8),p,m,v)
        return p,m,v
    calc=jax.jit(logits)
    def validation_metrics(p):
        out=np.asarray(calc(p,X[val],base[val],legal[val]))
        y=targets[val]
        norm=out.max(1,keepdims=True);logp=out-norm-np.log(np.exp(out-norm).sum(1,keepdims=True))
        return dict(loss=float(-(logp*y).sum(1)[mass[val]>0].mean()),
                    agreement=float((out.argmax(1)==teacher[val]).mean()))
    history=[dict(epoch=0,**validation_metrics(params))]
    best=None; n=0
    for epoch in range(1,33):
        ids=rng.permutation(train_ids)
        for j in range(0,len(ids),128):
            batch=ids[j:j+128];n+=1
            params,m,v=step(params,m,v,n,X[batch],base[batch],legal[batch],targets[batch])
        metrics=validation_metrics(params)
        history.append(dict(epoch=epoch,**metrics))
        if best is None or metrics['loss']<best[0]:
            best=(metrics['loss'],epoch,jax.tree.map(np.array,params))
    _,epoch,(w,b,o)=best
    model=dict(hidden_columns=w.T.tolist(),bias=b.tolist(),output=o.tolist(),mean=mean.tolist(),scale=scale.tolist())
    with (RUN/'model.json').open('x') as f: json.dump(model,f,allow_nan=False)
    report=dict(train_examples=len(train_ids),validation_examples=int(val.sum()),all_examples=len(X),train_pairs=410,validation_pairs=len(validation),
                examples_without_teacher_mass=int((mass<=0).sum()),validation_teacher_top_available=float(legal[val,teacher[val]].mean()),
                original_top_agreement=float((fast[val]==teacher[val]).mean()),selected_epoch=epoch,history=history,
                parameters=int(w.size+b.size+o.size),validation_families=sorted(validation),seconds=time.monotonic()-start,
                selected_by='minimum validation soft-label cross-entropy over 32 trained epochs')
    with (RUN/'training.json').open('x') as f: json.dump(report,f,allow_nan=False)
    print(len(X),'examples, epoch',epoch,history[epoch],flush=True)


if __name__=='__main__': fit()
