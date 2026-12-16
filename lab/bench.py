import json,platform,sys,time
import numpy as np
from .assets import ROOT,dataset,digest
from .policy import solve,schedule
from .sudoku import CELLS,string
SPLITS=json.loads((ROOT/'history/splits.json').read_text())
def hardware(e):
    meta=dict(python=platform.python_version(),system=platform.platform(),numpy=np.__version__,device='cpu',precision='integer')
    if e:
        import torch
        meta.update(device=str(e.device),precision=e.precision,torch=str(torch.__version__),threads=torch.get_num_threads(),
                    cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(e.device) if e.device.type=='cuda' else None)
    return meta
def benchmark(engine,mode,cap,split,limit,dest):
    puzzles,refs=dataset()
    ids=SPLITS[split]
    if limit is not None:
        if not 1<=limit<=len(ids): raise ValueError('Invalid board count')
        ids=ids[:limit]
    dest.mkdir(exist_ok=False,parents=True)
    meta=dict(hardware=hardware(engine),mode=mode,cap=cap if mode!='classical' else 0,split=split,ids=ids,
              files={f.name:digest(f) for f in sorted((ROOT/'lab').glob('*.py'))},seed_base=81729,
              checkpoint_manifest=digest(ROOT/'checksums.txt'),start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (dest/'protocol.json').write_text(json.dumps(meta,indent=2))
    if engine:
        for group,scheme in schedule(cap):
            engine.batch(puzzles[SPLITS['pilot'][0]],81729,scheme,group,guidance=mode=='hybrid' and group.start==0)
        engine.sync()
        if engine.device.type=='cuda':
            import torch
            torch.cuda.reset_peak_memory_stats()
    rows=[]
    with (dest/'raw.jsonl').open('x') as out:
        for i in ids:
            b=string(np.array(puzzles[i])[1+CELLS])
            r=solve(engine,b,mode,cap,81729+i)
            r.update(index=i,exact=r['answer']==string(np.array(refs[i])[CELLS]))
            rows.append(r)
            print(json.dumps(r),file=out,flush=True)
            if len(rows)%20==0:print(f'{len(rows)}/{len(ids)}',file=sys.stderr)
    ms=[r['ms'] for r in rows]
    summary=dict(hardware=meta['hardware'],mode=mode,cap=meta['cap'],split=split,n=len(rows),exact=sum(r['exact'] for r in rows),
                 mismatches=sum(r['solved'] and not r['exact'] for r in rows),abstain=sum(not r['solved'] for r in rows),
                 mean_ms=np.mean(ms).item(),max_ms=max(ms),mean_candidates=np.mean([r['candidates'] for r in rows]).item())
    summary.update({f'p{q}_ms':np.percentile(ms,q).item() for q in (50,95,99)})
    if engine and engine.device.type=='cuda':summary['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    if summary['mismatches']:raise RuntimeError('Reference mismatch. Inspect raw.jsonl')
    return summary
