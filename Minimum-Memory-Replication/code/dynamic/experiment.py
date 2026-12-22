"""Five-boundary KV compression experiment. Use from the replication root."""
import sys,os,itertools,math,hashlib,json,csv,time,argparse,platform
from pathlib import Path
import torch as t
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, DynamicCache
import transformers
from tree import MODELS,REV,LAYOUT,PATHS,GRID,children,sha,ROOT

def kv(c):
    return t.stack([t.stack((k,v)) for k,v in c])
def hf(x):
    return DynamicCache.from_legacy_cache(tuple((k,v)for k,v in x))
def size(z):return sum(u.untyped_storage().nbytes() for u in z)
def encode(x,b):
    if b==32:return (x.clone(),)
    lo=x.amin(-1,keepdim=True);scale=(x.amax(-1,keepdim=True)-lo)/((1<<b)-1)
    a=((x-lo)/scale.clamp_min(1.e-30)).round().clamp_(0,(1<<b)-1).byte()
    if b==4:a=a[...,::2]|(a[...,1::2]<<4)
    if b==6:
        h=a[...,3::4]
        a=t.stack((a[...,0::4]|((h&3)<<6),a[...,1::4]|(((h>>2)&3)<<6),a[...,2::4]|((h>>4)<<6)),dim=-1).flatten(-2)
    return a.contiguous(),lo,scale
def restore(z,b):
    if b==32:return z[0]
    a,lo,scale=z
    if b==4:a=t.stack([a&15,a>>4],-1).flatten(-2)
    if b==6:
        x,y,w=a[...,::3],a[...,1::3],a[...,2::3]
        h=(x>>6)|((y>>6)<<2)|((w>>6)<<4)
        a=t.stack((x&63,y&63,w&63,h),-1).flatten(-2)
    return a.float()*scale+lo

def observe(x):
    # Per-history feature is computed before the question, without labels.
    u=x if x.shape[-2]==16 else x[...,-4:,:]
    v=restore(encode(u,4),4)
    axes=(0,1,3,4,5)
    return ((v-u).square().sum(axes)/u.square().sum(axes).clamp_min(1.e-30)).tolist()
def encoded(m,s):return m.tk.encode(s,add_special_tokens=False).ids
class Net:
    def __init__(self,path):
        self.tk=Tokenizer.from_file(str(path/'tokenizer.json'))
        self.net=AutoModelForCausalLM.from_pretrained(str(path),torch_dtype=t.float32,attn_implementation='eager',local_files_only=True).eval().requires_grad_(False)
        assert all(len(encoded(self,str(k)))==1 for k in (0,1))
        self.head=self.net.get_output_embeddings().weight[[encoded(self,str(k))[0] for k in (0,1)]]
    def ids(self,lines,expected):
        a=t.tensor([encoded(self,s) for s in lines],dtype=t.long)
        assert a.shape==(len(lines),expected)
        return a
    def advance(self,x,ids):
        cache=hf(x) if x is not None else None
        return self.net.base_model(input_ids=ids,past_key_values=cache,use_cache=True)
    def ask(self,x,questions):
        out=self.advance(x,self.ids(questions,2))
        p=((out.last_hidden_state[:,-1]@self.head.T).softmax(-1)[:,1])
        assert t.isfinite(p).all()
        return p, out.past_key_values
def controls(layout_ids):
    names=[LAYOUT[l] for l in layout_ids for i in range(16)]
    initial=[l for l in layout_ids for i in range(16)]
    return names,initial
def setup(m,layout_ids):
    names,initial=controls(layout_ids)
    ps=[''.join(k+'='+v+'\n' for k,v in zip(name,format(i%16,'04b'))) for i,name in enumerate(names)]
    x=kv(m.advance(None,m.ids(ps,16)).past_key_values)
    return x
def hop(m,x,mode,names,initial,addr,j):
    if mode=='chain':
        key=[name[a] if j==0 else 'WXYZ'[j-1] for name,a in zip(names,initial)]
        sentinel=[n[(a+2)%4] for n,a in zip(names,initial)]
        q=[k+'=' for pair in zip(key,sentinel) for k in pair]
        ps,c=m.ask(x.repeat_interleave(2,dim=2),q)
        del c
        out=None
        if j<4:
            lines=['WXYZ'[j]+' = '+k+'\n' for k in key]
            out=kv(m.advance(x,m.ids(lines,4)).past_key_values)
        return ps.reshape(-1,2).tolist(),out,addr
    q=[name[i]+'=' for name,i in zip(names,addr)]
    ps,c=m.ask(x,q)
    pred=(ps>.5).long().tolist()
    nxt=[(2*i+v)%4 for i,v in zip(addr,pred)]
    out=None
    if j<4:
        tail=[str(v)+'\n' for v in pred]
        ids=m.ids(tail,2)
        assert t.equal(t.cat((m.ids(q,2),ids),1),m.ids([a+b for a,b in zip(q,tail)],4))
        out=kv(m.net.base_model(input_ids=ids,past_key_values=c,use_cache=True).past_key_values)
    return ps.reshape(-1,1).tolist(),out,nxt
def run_tree(m,seed,mode,ls,writer):
    names,initial=controls(ls)
    B=len(names)
    # All schedules use the same batch order. Sibling branches serve only as comparisons.
    def step(x,addr,prefix):
        j=len(prefix); n=16+4*j
        assert x.shape[2]==B and x.shape[-2:]==(n,64)
        feature=observe(x)
        for token in children(prefix):
            b=32 if token=='F' else int(token)
            key=prefix+token
            a=time.perf_counter()
            z=encode(x,b)
            pack_s=time.perf_counter()-a
            assert all(v.data_ptr()!=x.data_ptr() for v in z)
            per=size(z)//B
            assert per*B==(256 if b==32 else 8*b+8)*(x.numel()//64)
            a=time.perf_counter()
            r=restore(z,b)
            unpack_s=time.perf_counter()-a
            a=time.perf_counter()
            p,next_x,next_a=hop(m,r,mode,names,initial,addr,j)
            elapsed=time.perf_counter()-a
            for i,v in enumerate(p):
                writer.writerow([mode,ls[i//16],i%16,j,key,addr[i],feature[i],v[0],v[1] if len(v)>1 else '',per,pack_s,unpack_s,elapsed,B])
            del r,z
            if j<4:
                step(next_x,next_a,key)
                del next_x
    step(seed,initial,'')
def tests():
    for v in (t.zeros(2,64),t.randn((4,2,3,2,6,64)),t.arange(64).float()[None,:]):
        for b in [4,6,8,32]:
            packet=encode(v,b); restored=restore(packet,b)
            if b==32:assert t.equal(v,restored);continue
            lo=v.amin(-1,keepdim=True);s=(v.amax(-1,keepdim=True)-lo)/(2**b-1)
            target=((v-lo)/s.clamp_min(1.e-30)).round().clamp(0,2**b-1)*s+lo
            assert t.equal(target,restored)
            assert size(packet)==v.numel()//64*(8*b+8)
    print('PASS packing tests',flush=True)

@t.no_grad()
def run(opt,key):
    target=Path(opt.out)/key
    target.mkdir(exist_ok=True,parents=True)
    p=Path(opt.weights)/MODELS[key].split('/')[-1]
    m=Net(p); t0=time.time()
    cfg=dict(checkpoint=MODELS[key],revision=REV[key],threads=t.get_num_threads(),parameters=sum(z.numel()for z in m.net.parameters()),
       torch=t.__version__,transformers=transformers.__version__,python=platform.python_version(),
       files={k:sha(p/k) for k in ['config.json','model.safetensors','tokenizer.json']})
    print(key,cfg,flush=True)
    (target/'config.json').write_text(json.dumps(cfg,indent=2))
    with (target/'branches.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('mode layout row step path address feature main other bytes pack_s unpack_s step_s batch'.split())
        for ls in ([0,1,2,3],) if not opt.pilot else ([0],):
            x=setup(m,ls)
            print('seed',x.shape,flush=True)
            for mode in ['chain','walk']:
                run_tree(m,x,mode,ls,w); f.flush()
                print(key,mode,'elapsed',time.time()-t0,flush=True)
    (target/'complete').write_text('completed\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',default='weights')
    parser.add_argument('--out',default=str(ROOT))
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('keys',nargs='+',choices=list(MODELS))
    opt=parser.parse_args()
    t.manual_seed(115);t.set_num_threads(opt.threads)
    tests()
    for k in opt.keys: run(opt,k)
