from pathlib import Path
import numpy as np
import hashlib
MODELS={'qwen':('Qwen/Qwen2.5-1.5B','8faed761d45a263340a0528343f099c05c9a4323','a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796'),
        'smol':('HuggingFaceTB/SmolLM2-1.7B','effd688a12921b4cc83e3312b6feb579f70f9c71','1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0')}
NAMES=('ABCD','EFGH','IJKL','MNOP')
TASKS=('delay','alias','walk')
ACTIONS=(-1,0,1,2,3)
WEIGHTS=np.eye(4)*.6+.1
ROOT=Path('results/forget')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def context(i):
    return '# data\n'+''.join(k+'='+v+'\n' for k,v in zip(NAMES[i//16],format(i%16,'04b')))
def ix(a):
    return [j for j in range(19) if a==-1 or (j-3)//4!=a]
def route(probs):
    # Axis -1 is the menu of four possible starting locations.
    k=np.broadcast_to(np.arange(4),probs.shape)
    for _ in range(2):
        k=(2*k+(np.take_along_axis(probs,k,axis=-1)>.5))%4
    return np.take_along_axis(probs,k,axis=-1)
def changes(v):
    return abs(v[:,1:,:]-v[:,:1,:])
def weight(d):
    # Average over address, array order history x priority x deleted block.
    return np.einsum('ibj,aj->iab',d,WEIGHTS)
