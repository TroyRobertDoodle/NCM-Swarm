import json,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
def rows(path):
    return [json.loads(line) for line in path.splitlines()]
def require(ok,why):
    if not ok:raise ValueError(why)
with zipfile.ZipFile(root/'history/NCM_Maximum_Accuracy_Experiment.zip') as z:
    old=rows(z.read('v3_results/test.jsonl'))+rows(z.read('v3_confirmation/test.jsonl'))
    hybrid=rows(z.read('v3_hybrid_live/live.jsonl'))
def verify(name,prior):
    source=root/'evidence'/name
    current=rows((source/'raw.jsonl').read_bytes())
    protocol=json.loads((source/'protocol.json').read_text())
    require([r['index'] for r in current]==protocol['ids']==[r['index'] for r in prior],name+' ordering')
    for before,after in zip(prior,current):
        stages=[s for s in before['stages'] if max(s['ids'])<protocol['cap']]
        passed=any(any(s['valid']) for s in stages)
        if name=='hybrid129':
            passed=before['solved']
            require(after['method']==before['method'],f"Method mismatch at {after['index']}")
        require(after['solved']==passed==after['exact'],f"Validity mismatch at {after['index']}")
        require(after['candidates']==sum(len(s['ids']) for s in stages),f"Width mismatch at {after['index']}")
        if passed:
            result=before['answer'] if name=='hybrid129' else next(o for s in stages for o,v in zip(s['outputs'],s['valid']) if v)
            require(after['answer']==''.join(str(d) for i,d in enumerate(result) if i%10!=9),f"Answer mismatch at {after['index']}")
        else:require(after['answer'] is None,'Abstention returned an answer')
    print(name,len(current),'matched decisions, candidate counts and accepted answers')
verify('pooled33',old)
verify('hybrid129',hybrid)
