"""Decision-time probes, sealed forecasts, and delayed KV deletion experiments.
Run from the archive root. No model or dataset downloads from this script.
"""
import argparse,csv,hashlib,json,os,platform,time
from pathlib import Path
import numpy as np
import torch as t
import transformers as tr
from tokenizers import Tokenizer
from design import MODELS, ROOT,NAMES,ACTIONS, context,ix,sha,weight,changes,route

def dump(file,records):
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def storage(c):
    return sum(y.untyped_storage().nbytes()for pair in c for y in pair)
def hf(c):
    return tr.DynamicCache.from_legacy_cache(c)
class Model:
    def __init__(self,path,mock):
        self.tk=Tokenizer.from_file(str(path/'tokenizer.json'))
        cfg=tr.AutoConfig.from_pretrained(str(path),local_files_only=True)
        if mock:
            cfg.num_hidden_layers=2;cfg.hidden_size=256;cfg.intermediate_size=384
            cfg.num_attention_heads=4;cfg.num_key_value_heads=2;cfg.head_dim=64
            self.net=tr.AutoModelForCausalLM.from_config(cfg,attn_implementation='eager').bfloat16()
        else:
            self.net=tr.AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,torch_dtype=t.bfloat16,attn_implementation='eager')
        self.net.requires_grad_(False).eval()
        self.emb=self.net.get_output_embeddings()
        assert self.emb.bias is None
        self.h=self.emb.weight[self.ids(['0','1'],1).flatten()].float()
    def ids(self,s,n):
        ids=t.tensor([self.tk.encode(z,add_special_tokens=False).ids for z in s])
        assert ids.shape==(len(s),n)
        return ids
    def advance(self,cache,s,n,pos,att=False):
        # Physical cache positions stay compact for causal masking, absolute RoPE
        # indices stay on the original clock. Past keys already carry rotation.
        return self.net.base_model(input_ids=self.ids(s,n),past_key_values=hf(cache) if cache else None,
            use_cache=True,position_ids=t.arange(pos,pos+n,dtype=t.long)[None,:],
            output_attentions=att)
    def read(self,out):
        p=t.softmax(out.last_hidden_state[:,-1].float()@self.h.T,dim=-1)[:,1]
        assert t.isfinite(p).all()
        return p.tolist()
    def prefill(self,ids):
        out=self.advance(None,[context(i) for i in ids],19,0,True)
        cache=out.past_key_values.to_legacy_cache()
        mass=sum(z.float().sum((1,2)) for z in out.attentions)[:,3:].reshape(-1,4,4).sum(2)
        energy=sum(z.float().square().sum((1,3))for pair in cache for z in pair)[:,3:].reshape(-1,4,4).sum(2)
        return cache,mass.tolist(),energy.tolist()
def pack(cache,rows,cols):
    # rows and deleted blocks can differ within a batch. Materialize compact
    # key and value tensors without a parent-storage view.
    rr=t.tensor(rows);cc=t.tensor(cols)
    def one(z):
        v=z.permute(0,2,1,3)[rr[:,None],cc].transpose(1,2).contiguous()
        assert v.data_ptr()!=z.data_ptr() and v.shape[2]==cc.size(1)
        return v
    return tuple((one(k),one(v))for k,v in cache)
def batches(seed,n,batch):
    for aa in [[-1],list(range(4))]:
        tasks=[(i,a,j)for i in range(n)for a in aa for j in range(4)]
        for start in range(0,len(tasks),batch):
            items=tasks[start:start+batch]
            v=pack(seed,[i for i,a,j in items],[ix(a) for i,a,j in items])
            assert storage(v)*n*19==storage(seed)*len(items)*len(ix(aa[0]))
            yield items,v

def decision(m,seed,n,batch,mass,norm,out):
    direct=[];pv=np.zeros((n,5,4))
    for items,x in batches(seed,n,batch):
        q=[NAMES[i//16][j]+'='for i,a,j in items]
        native=items[0][1]==-1
        z=m.advance(x,q,2,19,native)
        vals=m.read(z)
        if native:
            att=sum(h.float()[:,:,-1,:].sum(1)for h in z.attentions)[:,3:19].reshape(-1,4,4).sum(2).tolist()
        for r,(i,a,j) in enumerate(items):
            row=dict(i=i,a=a,j=j,p=vals[r])
            for k in range(4):
                row['att'+str(k)]=att[r][k] if native else ''
                row['mass'+str(k)]=mass[i][k] if native else ''
                row['norm'+str(k)]=norm[i][k] if native else ''
            direct.append(row);pv[i,a+1,j]=vals[r]
        del z,x
    dump(out/'direct.csv',direct)
    proxy=weight(changes(pv));walk=weight(changes(route(pv)))
    dump(out/'forecasts.csv',[dict(i=i,priority=l,a=a,direct=proxy[i,l,a],walk=walk[i,l,a])
         for i in range(n)for l in range(4)for a in range(4)])
    seal={name:sha(out/name) for name in ['forecasts.csv','direct.csv']}
    (out/'seal.json').write_text(json.dumps(seal,indent=2))
    return seal

def evaluate(m,seed,n,batch,out):
    rows=[];t0=time.monotonic()
    for items,x in batches(seed,n,batch):
        keys=[NAMES[i//16][j] for i,a,j in items]
        z=m.advance(x,['W = '+k+'\nX = W\nX='for k in keys],10,19)
        alias=m.read(z);del z
        z=m.advance(x,['S=0\nT=1\n'+k+'='for k in keys],10,19)
        prob=[m.read(z)]
        loc=[[j for i,a,j in items]]
        for h in range(2):
            digits=[int(p>.5) for p in prob[-1]]
            l=[(2*j+v)%4 for j,v in zip(loc[-1],digits)]
            loc.append(l)
            text=[str(v)+'\n'+NAMES[i//16][j]+'=' for (i,_,_),v,j in zip(items,digits,l)]
            z=m.advance(z.past_key_values.to_legacy_cache(),text,4,29+4*h)
            prob.append(m.read(z))
        for r,(i,a,j) in enumerate(items):
            rows.append(dict(i=i,a=a,j=j,delay=prob[0][r],alias=alias[r],walk=prob[2][r],
                             second=prob[1][r],j1=loc[1][r],j2=loc[2][r]))
        del x,z
        print('future',len(rows),'elapsed',round(time.monotonic()-t0,2),flush=True)
    dump(out/'future.csv',rows)

@t.inference_mode()
def run(key,opt):
    repo,revision,digest=MODELS[key];path=Path(opt.weights)/repo.split('/')[-1]
    out=Path(opt.out)/key
    if opt.mock:out=Path(opt.out)/('mock-'+key)
    out.mkdir(parents=True,exist_ok=False)
    t.manual_seed(2201);t.set_num_threads(opt.threads)
    hashes={f:sha(path/f)for f in ['tokenizer.json','config.json']}
    if not opt.mock:
        hashes['model.safetensors']=sha(path/'model.safetensors')
        assert hashes['model.safetensors']==digest
    m=Model(path,opt.mock)
    n=4 if opt.mock else 64
    start=time.monotonic()
    seed,mass,norm=m.prefill(range(n))
    # Check that absolute use of the public clock matches intact split inference.
    test=[context(i)+NAMES[i//16][0]+'=' for i in range(n)]
    full=m.read(m.advance(None,test,21,0))
    split=m.read(m.advance(seed,[NAMES[i//16][0]+'='for i in range(n)],2,19))
    metadata=dict(checkpoint=repo,revision=revision,files=hashes,mock=opt.mock,
        parameters=sum(p.numel()for p in m.net.parameters()),torch=t.__version__,transformers=tr.__version__,
        python=platform.python_version(),batch=opt.batch,threads=opt.threads,model_dtype=str(seed[0][0].dtype),
        kept_bytes=storage(seed)//n,deleted_bytes=storage(seed)//n//19*15,uncut_max=float(max(abs(np.array(full)-split))))
    print(key,metadata,flush=True)
    metadata['prefill_and_checks_seconds']=time.monotonic()-start
    now=time.monotonic()
    seal=decision(m,seed,n,opt.batch,mass,norm,out)
    metadata['forecast_seconds']=time.monotonic()-now
    print('forecast sealed',seal,metadata['forecast_seconds'],flush=True)
    now=time.monotonic()
    evaluate(m,seed,n,opt.batch,out)
    metadata['evaluation_seconds']=time.monotonic()-now
    assert all(sha(out/f)==h for f,h in seal.items())
    (out/'config.json').write_text(json.dumps(metadata,indent=2))
    print('Done',key,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=list(MODELS));p.add_argument('--weights',default='weights')
    p.add_argument('--out',default=str(ROOT));p.add_argument('--threads',type=int,default=8)
    p.add_argument('--batch',type=int,default=128);p.add_argument('--mock',action='store_true')
    o=p.parse_args();run(o.model,o)
