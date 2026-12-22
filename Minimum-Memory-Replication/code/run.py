"""CPU-only restart experiment. From the archive root run python code/run.py --help."""
from pathlib import Path
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, DynamicCache
import torch as t
import time, csv, itertools, os, argparse, json, sys, platform, hashlib
from time import perf_counter as clock

MODELS={'pilot':'EleutherAI/pythia-70m','gpt':'openai-community/gpt2',
        'instruct':'HuggingFaceTB/SmolLM-135M-Instruct','base':'HuggingFaceTB/SmolLM2-135M',
        'coder':'Qwen/Qwen2.5-Coder-0.5B-Instruct'}
LAYOUTS=['ABCD','EFGH','IJKL','MNOP','QRST']
PERMS=[(1,3,0,2),(2,0,3,1),(3,2,1,0),(1,0,3,2),(2,3,0,1)]
def data(layout,family):
    keys=LAYOUTS[layout]
    words=list(itertools.product([0,1],repeat=2 if family=='repeat' else 4))
    if family=='repeat': words=[w+w for w in words]
    ps=[''.join(f'{k}={v}\n' for k,v in zip(keys,w)) for w in words]
    if family=='alias':
        perm=PERMS[layout]
        ps=[s+''.join(f'{k} = {keys[i]}\n' for k,i in zip('WXYZ',perm)) for s in ps]
        words=[tuple(w[j] for j in perm) for w in words]
        keys='WXYZ'
    return ps,words,keys
def nbytes(x): return x.untyped_storage().nbytes()
def total(xs): return sum(map(nbytes,xs))
def tensorfile(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def dyn(x):
    return DynamicCache.from_legacy_cache(tuple((layer[0],layer[1]) for layer in x))
def pack(c):
    return t.stack([t.stack((k,v)) for k,v in c])
def blocks(x):
    # [layer, K/V, batch, kv-head, time, dimension] -> [layer*2*head, batch*time, dimension]
    l,o,b,h,n,d=x.shape
    return x.transpose(2,3).reshape(l*o*h,b*n,d)
def unblock(x,L,B,H):
    return x.reshape(L,2,H,B,-1,x.shape[-1]).transpose(2,3).contiguous()
def square(x): return x.transpose(1,2) @ x
def desc(x):
    v,U=t.linalg.eigh(x)
    return v.flip(-1),U.flip(-1)

class Frozen:
    def __init__(self,p):
        self.tok=Tokenizer.from_file(str(p/'tokenizer.json'))
        self.m=AutoModelForCausalLM.from_pretrained(str(p),torch_dtype=t.float32,
                     attn_implementation='eager',local_files_only=True).eval().requires_grad_(False)
        self.head=self.m.get_output_embeddings().weight[self.ids(['0','1'])[:,0]]
        assert self.ids(['0','1']).shape==(2,1)
    def ids(self,seq):
        return t.tensor([self.tok.encode(s,add_special_tokens=False).ids for s in seq])
    def pre(self,ps):
        return pack(self.m.base_model(input_ids=self.ids(ps),use_cache=True).past_key_values)
    def forward(self,x,ids,start):
        # x is freshly restored. Only the fixed prefix length and new tokens are provided.
        pos=t.arange(start,start+ids.shape[1]).unsqueeze(0)
        out=self.m.base_model(input_ids=ids,position_ids=pos,past_key_values=dyn(x) if x.shape[-2] else None,
                              use_cache=True)
        logits=out.last_hidden_state[:,-1] @ self.head.T
        return logits.softmax(-1)[:,1]
    def suffix(self,keys,style):
        return self.ids([('' if style=='plain' else '# ')+k+'=' for k in keys])
    def reconstruct(self,x,ps):
        n=x.shape[-2]
        prompt='Repeat the previous text:\n'
        ids=t.cat((self.ids([prompt]*len(ps)),self.ids(ps)),dim=1)
        a=self.m.base_model(input_ids=ids,past_key_values=dyn(x),use_cache=True,
                            output_attentions=True).attentions
        # Teacher-forced repeat. Max over predicting positions and query heads in group.
        L,_,B,H,_,_=x.shape
        a=t.stack(a)[:,:,:,-n-1:-1,:n].reshape(L,B,H,-1,n)
        return a.amax(dim=-2)
    def uncut(self,ps,keys,style):
        seq=[p+('' if style=='plain' else '# ')+k+'=' for p in ps for k in keys]
        z=self.ids(seq)
        assert t.equal(z,t.cat((self.ids(ps).repeat_interleave(4,dim=0),
                                self.suffix(keys,style).repeat(len(ps),1)),dim=1))
        out=self.m.base_model(input_ids=z,use_cache=False)
        return (out.last_hidden_state[:,-1]@self.head.T).softmax(-1)[:,1].reshape(-1,4)
    def fit(self):
        S=SS=GG=N=0
        for family in ('direct','repeat','alias'):
            ps,_,keys=data(0,family)
            x=self.pre(ps)
            X=blocks(x).double()
            N+=X.shape[1]
            S=S+X.sum(1,keepdim=True)
            SS=SS+square(X)
            # Each row has its own differentiable prefix copy. Gradients do not mix questions.
            for j in range(0,len(ps),4):
                u=x[:,:,j:j+4].repeat_interleave(4,dim=2).detach().requires_grad_()
                p=self.forward(u,self.suffix(keys,'plain').repeat(4,1),x.shape[-2])
                g,=t.autograd.grad(p.sum(),u)
                GG=GG+square(blocks(g).double())
        mu=S/N
        C=SS/N-square(mu)
        lam,U=desc(C)
        D=C.shape[-1]
        I=t.eye(D,dtype=t.float64)
        GG=GG/(4*N)
        ridge=0.01*GG.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-30)
        ev,R=desc(GG+ridge[:,None,None]*I)
        W=(R*ev.sqrt().unsqueeze(1)) @ R.transpose(1,2)
        Wi=(R*ev.rsqrt().unsqueeze(1)) @ R.transpose(1,2)
        _,V=desc(W @ C @ W)
        rand=t.linalg.qr(t.randn(C.shape,dtype=t.float64,generator=t.Generator().manual_seed(1729))).Q
        self.energy={str(d): float(lam[:,:d].sum()/lam.sum()) for d in (D//8,D//4,D//2,D)}
        self.mu=mu.float()
        self.bases={'pca':(U.float(),None),'random':(rand.float(),None),
                    'shade':((W@V).float(),(Wi@V).float())}
        return D
    def atoms(self,name,r):
        if name not in self.bases: return ()
        a,b=self.bases[name]
        # Freeze physically compact global matrices once for a given codec.
        return (self.mu,a[:,:,:r].contiguous())+(() if b is None else (b[:,:,:r].contiguous(),))
    def encode(self,name,r,x,ps,atoms):
        L,_,B,H,n,D=x.shape
        if name=='none': return (t.empty((L,2,B,H,0,D)),)
        if name=='native': return (x.clone(),)
        if name=='half': return (x.half(),)
        if name in ('pca','shade','random'):
            mu,A=atoms[:2]
            return (unblock((blocks(x)-mu)@A,L,B,H),)
        if name=='quant':
            lo=x.amin(-1,keepdim=True)
            scale=(x.amax(-1,keepdim=True)-lo)/(2**r-1)
            q=((x-lo)/scale.clamp_min(1.e-30)).round().clamp_(0,2**r-1).byte()
            if r==4: q=q[...,::2] | (q[...,1::2]<<4)
            return q.contiguous(),lo,scale
        keep=n//r
        if name=='tail': return (x[..., -keep:,:].clone(),)
        if name=='recon':
            top=self.reconstruct(x,ps).topk(keep,dim=-1).indices.sort(-1).values
            # Keys are already position-encoded. No indices are consulted after packing.
            return (x.gather(-2,top[:,None,:,:,:,None].expand(L,2,B,H,keep,D)),)
        raise ValueError(name)

def restore(name,r,payload,atoms):
    u=payload[0]
    L,_,B,H,n,D=u.shape
    if name=='quant':
        q,lo,scale=payload
        if r==4: q=t.stack([q&15,q>>4],-1).flatten(-2)
        return q.float()*scale+lo
    if atoms:
        return unblock(blocks(u) @ atoms[-1].transpose(1,2)+atoms[0],L,B,H)
    return u.float()
def restart(model,name,r,payload,atoms,start,questions):
    # No old KV cache, prefix ids, labels, nor row IDs enter this function.
    a=clock()
    restored=restore(name,r,payload,atoms)
    b=clock()
    B=restored.shape[2]
    score=model.forward(restored.repeat_interleave(4,dim=2),questions.repeat(B,1),start)
    end=clock()
    return score.reshape(B,4), b-a, end-b

def run(args,key):
    t.manual_seed(1729)
    path=Path(args.weights)/MODELS[key].split('/')[-1]
    target=Path(args.out)/key
    target.mkdir(exist_ok=True,parents=True)
    start=clock()
    h={p.name:tensorfile(p) for p in path.iterdir() if p.name in ('config.json','tokenizer.json','model.safetensors')}
    m=Frozen(path)
    a=clock()
    D=m.fit()
    cfg={'model':MODELS[key],'torch':t.__version__,'threads':t.get_num_threads(),'python':platform.python_version(),
         'nparam':sum(z.numel() for z in m.m.parameters()),'files':h,'head_width':D,
         'pca_energy':m.energy,'fit_seconds':clock()-a}
    print(key, cfg,flush=True)
    (target/'config.json').write_text(json.dumps(cfg,indent=2))
    methods=[('native',0),('none',0),('half',0),('quant',4),('quant',8)]+[
           (mth,d) for mth in ['random','pca','shade'] for d in (D//8,D//4,D//2)]+[
           (mth,d) for mth in ['tail','recon'] for d in (2,4)]
    with (target/'predictions.csv').open('w') as f, (target/'timing.csv').open('w') as ft:
        w=csv.writer(f); w.writerow('layout family style row question answer method rate p'.split())
        wt=csv.writer(ft); wt.writerow('layout family method rate nrows length pre_s pack_s restore_s answer_s bytes shared'.split())
        with t.no_grad():
            for j in range(5):
                for fam in ('direct','repeat','alias'):
                    ps,values,keys=data(j,fam)
                    styles=['plain'] if j==0 else ['plain','comment']
                    t0=clock()
                    full=m.pre(ps)
                    pretime=clock()-t0
                    L,_,B,H,n,d=full.shape
                    assert n==(32 if fam=='alias' else 16)
                    order=t.randperm(len(methods),generator=t.Generator().manual_seed(2026+3*j+len(fam))).tolist()
                    # Create all immutable payloads before drawing any test question. Drop original.
                    packed={}
                    for i in order:
                        name,r=methods[i]
                        atoms=m.atoms(name,r)
                        t0=clock()
                        payload=m.encode(name,r,full,ps,atoms)
                        enc=clock()-t0
                        assert all(z.data_ptr()!=full.data_ptr() for z in payload)
                        assert total(payload)==sum(z.numel()*z.element_size() for z in payload)
                        packed[i]=(payload,enc)
                    del full
                    def save(name,r,style,probs):
                        assert t.isfinite(probs).all()
                        for row,group in enumerate(probs.tolist()):
                            for q,p in enumerate(group):
                                w.writerow([j,fam,style,row,q,values[row][q],name,r,p])
                    for i in order:
                        name,r=methods[i]
                        atoms=m.atoms(name,r)
                        payload,enc=packed.pop(i)
                        rs=ans=0
                        for style in styles:
                            probs,tr,ta=restart(m,name,r,payload,atoms,n,m.suffix(keys,style))
                            rs+=tr; ans+=ta
                            save(name,r,style,probs)
                        wt.writerow([j,fam,name,r,B,n,pretime,enc,rs/len(styles),ans/len(styles),total(payload)//B,total(atoms)])
                        del payload
                    if j in (0,1):
                        for style in styles:
                            save('uncut',0,style,m.uncut(ps,keys,style))
                    f.flush();ft.flush()
                    print(key,j,fam,'elapsed',round(clock()-start,2),flush=True)
    (target/'complete').write_text('ok\n')

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--weights',default='weights')
    a.add_argument('--out',default='results')
    a.add_argument('--threads',type=int,default=5)
    a.add_argument('models',nargs='+',choices=list(MODELS))
    args=a.parse_args()
    t.set_num_threads(args.threads)
    for k in args.models: run(args,k)
