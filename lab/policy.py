import time
import numpy as np
from .sudoku import CELLS,valid,string,bounded_solver,parse
CAPS=(1,5,9,17,33,65,97,129)
MODES=('neural','hybrid','classical')
def schedule(cap):
    if type(cap)!=int or cap not in CAPS:raise ValueError(f'Choose a candidate cap from {CAPS}')
    for lo,hi in zip((0,)+CAPS,CAPS):
        yield range(lo,hi),('symmetry' if hi<=65 else 'varied_soft' if hi==97 else 'soft_hard')
        if hi==cap: break

def solve(engine,board,mode='neural',cap=33,seed=81729):
    if mode not in MODES:raise ValueError('Unknown policy')
    if type(seed)!=int or not 0<=seed<2**32:raise ValueError('Expected an unsigned 32-bit seed')
    if mode!='classical':engine.sync()
    start=time.perf_counter()
    p=parse(board)
    clues=p[1+CELLS]
    stages=[]
    count=0
    def finish(method,result=None):
        if result is not None and not valid(result,clues):raise RuntimeError('Verification failure')
        answer=string(np.asarray(result)[CELLS]) if result is not None else None
        if mode!='classical':engine.sync()
        return dict(mode=mode,cap=cap if mode!='classical' else 0,seed=seed,solved=answer is not None,
                    method=method,answer=answer,candidates=count,stages=stages,ms=1000*(time.perf_counter()-start))
    def repair(label,prob,budget):
        t=time.perf_counter()
        r=bounded_solver(clues,prob,budget)
        stages.append(dict(strategy=label,nodes=r['nodes'],verified=int(r['solved']),ms=1000*(time.perf_counter()-t)))
        return r['board']
    if mode=='classical':
        answer=repair('classical',None,256)
        return finish('classical' if answer else 'abstain',answer)
    for ids,scheme in schedule(cap):
        t=time.perf_counter()
        initial=ids.start==0
        predictions,prob=engine.batch(p,seed,scheme,ids,guidance=initial and mode=='hybrid')
        if len(predictions)!=len(ids):raise RuntimeError('Incorrect batch size')
        accepted=[i for i,x in enumerate(predictions) if valid(x,clues)]
        count+=len(ids)
        stages.append(dict(strategy='identity' if initial else scheme,width=len(ids),verified=len(accepted),
                           ms=1000*(time.perf_counter()-t)))
        if accepted:return finish('single' if initial else 'neural_retry',predictions[accepted[0]])
        if initial and mode=='hybrid':
            for label,guide in [('guided_repair',prob),('unguided_repair',None)]:
                answer=repair(label,guide,64)
                if answer:return finish(label,answer)
    return finish('abstain')
