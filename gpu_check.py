import sys, subprocess, argparse, json, datetime
from pathlib import Path
import torch
from lab.assets import ROOT
p=argparse.ArgumentParser()
p.add_argument('--bf16',action='store_true')
p.add_argument('--quick',action='store_true')
a=p.parse_args()
if not torch.cuda.is_available():sys.exit('CUDA unavailable. Install CUDA-enabled PyTorch and check your NVIDIA driver. No CPU fallback was used.')
if a.bf16 and not torch.cuda.is_bf16_supported():sys.exit('BF16 unavailable')
dest=ROOT/'runs'/datetime.datetime.now(datetime.timezone.utc).strftime('gpu-%Y%m%dT%H%M%S%fZ')
dest.mkdir(parents=True)
def call(*args):
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)
call('-m','lab','check')
for precision in (['fp32','bf16'] if a.bf16 else ['fp32']):
    for cap in ([1,33] if a.quick else [1,9,33,129]):
        out=dest/f'{precision}-{cap}'
        call('-m','lab','bench','--device','cuda','--cap',cap,'--precision',precision,'--out',out,*(['--limit','12'] if a.quick else []))
        if cap!=1:call('compare.py',dest/f'{precision}-1',out)
        if cap==33 and not a.quick:call('compare.py',ROOT/'evidence/pooled33',out)
        if precision=='bf16':call('compare.py',dest/f'fp32-{cap}',out)
print(dest)
