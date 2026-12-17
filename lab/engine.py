import sys, os
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from omegaconf import OmegaConf
from .assets import ROOT,VENDOR,ensure
from .sudoku import CELLS,transform,invert
sys.path.insert(0,str(VENDOR))
from utils.generation import Generator
LEVELS=[1,2,4,6,9,13,18,26,37,50,67,89]
def settings(ids,scheme):
    temps=[];noise=[];hard=[]
    vary=[3.75,2.5,5.0,3.,4.5,6.5,1.75,3.75]
    for cid in ids:
        if cid==0 or scheme=='symmetry':
            temps.append(3.75); noise.append(0.); hard.append(False)
        else:
            temps.append(vary[(cid-1)%len(vary)]);noise.append([0.,.15,.25,.0][(cid-1)%4])
            hard.append(scheme=='soft_hard' and cid%4==0)
    return torch.tensor(temps)[:,None,None],torch.tensor(noise)[:,None,None],torch.tensor(hard)[:,None,None]

class Engine:
    def __init__(self,device='auto',precision='fp32',threads=4):
        ensure(group='artifacts')
        if device=='auto': device='cuda' if torch.cuda.is_available() else 'cpu'
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Check torch build and NVIDIA driver.')
        if precision=='bf16' and (device!='cuda' or not torch.cuda.is_bf16_supported()):raise RuntimeError('BF16 requires a supported CUDA GPU')
        if threads<1: raise ValueError('threads must be positive')
        os.environ['NCM_DEVICE']=device
        torch.set_num_threads(threads)
        self.device=torch.device(device)
        self.precision=precision
        cfg=OmegaConf.load(VENDOR/'config/eval/sudoku-hard.yaml')
        opts=SimpleNamespace(precision=precision,kv_cache=True,resize_matmul=True,compile=False,cuda_graphs=False)
        self.r=Generator(cfg,ROOT/'artifacts/sudoku/hard',opts)
        self.m=self.r.model
        self.codec=self.r.tokenizer.vqvae
        self.vq=self.codec.vq
        if list(self.m.levels)!=LEVELS or self.m.use_post_upsample_conv: raise ValueError('Unsupported checkpoint')
        self.m._cfg=None
        with torch.inference_mode():
            self.pos=self.m.transformer.wle(self.m.lvl_1L)
        self.offsets=np.cumsum([0]+LEVELS[:-1]).tolist()
    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
    def prefix_batch(self,p):
        m=self.m
        pref=m.transformer.wte(self.codec.encoder.wte(p))
        q=m.transformer.wte(m.build_l0_query_input(len(p),pref.dtype))+self.pos[:,:LEVELS[0]]
        assert not m.use_post_upsample_conv
        x=torch.cat([pref,q],dim=1)
        P=m.prefix_len
        mask=torch.zeros(1,1,P+1,P+1,device=self.device);mask[:,:,:P,P:]=-torch.inf
        h,kv=m._kv_prefix(x,mask,(m.rope_cos_gen_0,m.rope_sin_gen_0))
        l0=m.lm_heads[0](m.transformer.ln_f(h)[:,P:])
        return l0,[(k[:,:,:P].contiguous(),v[:,:,:P].contiguous()) for k,v in kv]
    def expand(self,z,k,kv):
        m=self.m
        L=LEVELS[k]
        x=F.interpolate(z.transpose(-1,-2),size=L,mode='area').transpose(-1,-2)
        if m.use_post_upsample_conv:
            x=m._apply_post_upsample_conv_single(x,k)
        x=m.transformer.wte(x)+self.pos[:,self.offsets[k]:self.offsets[k]+L]
        b=z.shape[0]
        cache=[(a.expand(b,-1,-1,-1),c.expand(b,-1,-1,-1)) for a,c in kv]
        mask=torch.zeros(1,1,L,m.prefix_len+L,device=self.device)
        return m._kv_level(x,cache,mask,(getattr(m,f'rope_cos_gen_{k}'),getattr(m,f'rope_sin_gen_{k}')),k)
    @torch.inference_mode()
    def batch(self,p,seed,scheme,ids,guidance=False):
        x,maps=zip(*(transform(p,c,seed) for c in ids))
        pref=torch.as_tensor(np.stack(x),device=self.device,dtype=torch.long)
        if scheme=='symmetry' and not guidance:
            return invert(self.r.generate_tokens(pref).cpu().numpy(),maps),None
        if guidance and list(ids)!=[0]:raise ValueError('Only the identity candidate can guide repair')
        with self.r.autocast():
            if scheme=='symmetry':
                _,z=self.m.generate(None,pref,**self.r.sampling)
            else:
                z=self.extended(pref,seed,scheme,ids)
            logits=self.r.decoder(z)
            raw=self.r.pick_tokens(logits)
        prob=logits[0].float().softmax(-1).cpu().numpy()[CELLS,:10] if guidance else None
        return invert(raw.cpu().numpy(),maps),prob
    def extended(self,pref,seed,scheme,ids):
        l0,kv=self.prefix_batch(pref)
        z=torch.zeros(len(ids),89,256,device=self.device)
        temps,noise,hard=[a.to(self.device) for a in settings(ids,scheme)]
        perturb=[]
        for c in ids:
            r=torch.Generator().manual_seed(seed*1009+c*137+312)
            u=torch.rand((12,89,16),generator=r).clamp_(1e-6,1-1e-6)
            perturb.append(-torch.log(-torch.log(u)))
        g=torch.stack(perturb).to(self.device)
        for k,L in enumerate(LEVELS):
            logits=l0 if k==0 else self.expand(z,k,kv)
            # As in the vendor's _soft_code_embedding: FP32 even under BF16 autocast.
            with torch.autocast(self.device.type,enabled=False):
                scaled=logits.float()/temps+noise*g[:,k,:L]
                probs=scaled.softmax(-1)
                indicator=(scaled.argmax(-1,keepdim=True)==torch.arange(16,device=self.device)).float()
                probs=torch.where(hard,indicator,probs)
                emb=probs @ self.vq.embeddings[k].weight.float()
            z,_=self.vq.get_next_autoregressive_input(k,z,emb)
        return z
