from pathlib import Path
from itertools import product
import hashlib
ROOT=Path('results/dynamic')
MODELS={'check':'openai-community/gpt2','distil':'distilbert/distilgpt2','neo':'EleutherAI/gpt-neo-125m',
        'smol':'HuggingFaceTB/SmolLM-135M','qbase':'Qwen/Qwen2.5-0.5B'}
REV={'check':'607a30d783dfa663caf39e06633721c8d4cfcd7e','distil':'2290a62682d06624634c1f46a6ad5be0f47f38aa',
     'neo':'21def0189f5705e2521767faed922f1f15e7d7db','smol':'1d461723eec654e65efdc40cf49301c89c0c92f4',
     'qbase':'060db6499f32faf8b98477b0a26969ef7d8b9987'}
LAYOUT=['ABCD','EFGH','IJKL','MNOP']
GRID=[''.join(i) for i in product('468',repeat=5) if sum(int(v)*(16+4*t) for t,v in enumerate(i))==720]
PATHS=GRID+['44444','88888','FFFFF','FFFF4','FFFF6','FFFF8']
def children(pre,universe=PATHS):return sorted({a[len(pre)] for a in universe if a.startswith(pre)})
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
