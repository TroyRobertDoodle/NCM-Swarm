import argparse,contextlib,json,sys
from pathlib import Path
from .assets import ensure,ROOT
def main():
    parser=argparse.ArgumentParser(prog='python -m lab')
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('fetch')
    sub.add_parser('check')
    for action in ('solve','bench','serve'):
        p=sub.add_parser(action)
        p.add_argument('--device',choices=('cpu','cuda','auto'),default='auto')
        p.add_argument('--precision',choices=('fp32','bf16'),default='fp32')
        p.add_argument('--threads',type=int,default=4)
        if action=='serve':
            p.add_argument('--port',type=int,default=8765)
            continue
        p.add_argument('--mode',choices=('neural','hybrid','classical'),default='neural')
        p.add_argument('--cap',type=int,choices=(1,5,9,17,33,65,97,129),default=33)
        if action=='solve':
            p.add_argument('board',nargs='?')
            p.add_argument('--seed',type=int)
        if action=='bench':
            p.add_argument('--split',choices=('pooled','pilot','hybrid'),default='pooled')
            p.add_argument('--limit',type=int)
            p.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    if a.action in ('fetch','check'):
        ensure(fetch=a.action=='fetch')
        print('Model and dataset hashes verified')
        return
    from .policy import solve
    from .bench import benchmark,hardware
    engine=None
    if getattr(a,'mode',None)!='classical':
        with contextlib.redirect_stdout(sys.stderr):
            from .engine import Engine
            engine=Engine(a.device,a.precision,a.threads)
    if a.action=='serve':
        from .server import serve
        return serve(engine,a.port)
    if a.action=='bench':result=benchmark(engine,a.mode,a.cap,a.split,a.limit,a.out)
    else:
        demo=json.loads((ROOT/'web/examples.json').read_text())[0]
        seed=a.seed if a.seed is not None else (81729 if a.board is not None else demo['seed'])
        result=solve(engine,a.board if a.board is not None else demo['board'],a.mode,a.cap,seed)
        result['hardware']=hardware(engine)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
