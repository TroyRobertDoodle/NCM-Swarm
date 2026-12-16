import time
import numpy as np
CELLS=np.array([i for i in range(89) if i%10!=9])
SEPS=np.arange(9,89,10)
GRID=np.arange(81).reshape(9,9)
UNITS=np.concatenate([GRID,GRID.T,GRID.reshape(3,3,3,3).transpose(0,2,1,3).reshape(9,9)])
def parse(board):
    if not isinstance(board,str):raise ValueError('Expected a string of 81 digits')
    s=''.join(board.split()).replace('.','0')
    if len(s)!=81 or any(d not in '0123456789' for d in s):raise ValueError('Enter 81 digits using 0 or . for blanks')
    b=np.array(list(s),dtype=np.int64)
    for unit in b[UNITS]:
        given=unit[unit!=0]
        if len(set(given))!=len(given): raise ValueError('Conflicting clues in a row, column or box')
    p=np.full(91,10,dtype=np.int64)
    p[0]=p[-1]=11
    p[1+CELLS]=b
    return p
def string(values):
    return ''.join(map(str,values))
def valid(tokens,clues):
    a=np.asarray(tokens)
    if a.shape!=(89,) or a.dtype.kind not in 'iu' or not np.all(a[SEPS]==10):return False
    board=a[CELLS]
    return bool(np.all((clues==0)|(board==clues)) and np.all(np.sort(board[UNITS],axis=1)==np.arange(1,10)))
def transform(p,cid,seed):
    x=np.asarray(p).copy();b=x[1+CELLS]
    if cid==0:return x,(np.arange(81),np.arange(10))
    rng=np.random.default_rng(np.random.SeedSequence([seed,cid,111]))
    rows=np.concatenate([3*r+rng.permutation(3) for r in rng.permutation(3)])
    cols=np.concatenate([3*c+rng.permutation(3) for c in rng.permutation(3)])
    grid=np.arange(81).reshape(9,9)
    if rng.integers(2):grid=grid.T
    perm=grid[np.ix_(rows,cols)].reshape(-1)
    digits=np.r_[0,rng.permutation(np.arange(1,10))]
    x[1+CELLS]=digits[b[perm]]
    return x,(perm,np.argsort(digits))

def bounded_solver(clues,prob=None,cap=64):
    a=np.array(clues,dtype=np.int8).reshape(81).copy()
    rows=[0]*9;cols=[0]*9;boxes=[0]*9;used=0
    t=time.perf_counter()
    for i,n in enumerate(a):
        if n:
            r=i//9;c=i%9;b=(r//3)*3+c//3;m=1<<int(n)
            if (rows[r]|cols[c]|boxes[b])&m:return {'solved':False,'nodes':0,'ms':0,'board':None}
            rows[r]|=m;cols[c]|=m;boxes[b]|=m
    def dfs():
        nonlocal used
        at=-1;possible=0;size=10
        for i,n in enumerate(a):
            if n:continue
            r=i//9;c=i%9;b=(r//3)*3+c//3
            mask=0x3fe&~(rows[r]|cols[c]|boxes[b]);k=mask.bit_count()
            if k==0:return False
            if k<size:
                at=i;possible=mask;size=k
                if k==1:break
        if at<0:return True
        r=at//9;c=at%9;b=(r//3)*3+c//3
        digits=[d for d in range(1,10) if possible&(1<<d)]
        if prob is not None:digits.sort(key=lambda d:(-float(prob[at,d]),d))
        for d in digits:
            if used>=cap:return False
            used+=1;m=1<<d
            a[at]=d;rows[r]|=m;cols[c]|=m;boxes[b]|=m
            if dfs():return True
            a[at]=0;rows[r]^=m;cols[c]^=m;boxes[b]^=m
        return False
    solved=dfs()
    if solved:
        out=np.full(89,10,dtype=int);out[CELLS]=a
        if not valid(out,np.asarray(clues)): raise RuntimeError("Invalid solver result")
    return {'solved':solved,'nodes':used,'ms':(time.perf_counter()-t)*1000,'board':out.tolist() if solved else None}

def invert(tokens,maps):
    result=np.asarray(tokens).copy()
    for i,(perm,inv) in enumerate(maps):
        row=result[i,CELLS].copy()
        mask=(row>=0)&(row<=9)
        row[mask]=inv[row[mask]]
        result[i,CELLS[perm]]=row
    return result
