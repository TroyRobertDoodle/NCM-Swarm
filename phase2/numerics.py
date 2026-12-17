"""Numerical deviation of the extended sampler (caps 97 and 129) against its FP32 reference.

Usage: python phase2/numerics.py <checkout-root> <device> <precision> <out.json> [boards]
Compares Engine(device, precision) with Engine(device, 'fp32') on the same device, seeds and
candidate IDs. Reports, per extended stage (varied_soft ids 65-96, soft_hard ids 97-128):
latent max/mean absolute deviation, decoded-token disagreement, and how many candidates pass the
verifier in each precision. Run once from the unpatched checkout and once from the M1 checkout;
the difference between those two files is the effect of the M1 correction.

It exercises the same code path as lab.engine.Engine.extended and changes nothing in it.
"""
import json, os, sys, time
root, device, precision, out = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
extra = [int(x) for x in sys.argv[5].split(',')] if len(sys.argv) > 5 else None
os.chdir(root); sys.path.insert(0, root)
import numpy as np, torch
from lab.assets import dataset
from lab.bench import SPLITS
from lab.engine import Engine
from lab.sudoku import CELLS, parse, transform, valid, invert

puzzles, refs = dataset()
boards = extra or ([28, 1736, 952, 174] + SPLITS['pooled'][:12])
ref = Engine(device, 'fp32')
tst = Engine(device, precision)
groups = [('varied_soft', list(range(65, 97))), ('soft_hard', list(range(97, 129)))]


def run(engine, p, seed, scheme, ids):
    x, maps = zip(*(transform(p, c, seed) for c in ids))
    pref = torch.as_tensor(np.stack(x), device=engine.device, dtype=torch.long)
    with torch.inference_mode(), engine.r.autocast():
        z = engine.extended(pref, seed, scheme, ids)
        logits = engine.r.decoder(z)
        raw = engine.r.pick_tokens(logits)
    return z.float().cpu(), raw.cpu().numpy(), maps


rows = []
for i in boards:
    from lab.sudoku import string
    board = string(np.array(puzzles[i])[1 + CELLS])
    p = parse(board)
    clues = p[1 + CELLS]
    seed = 81729 + i
    for scheme, ids in groups:
        za, ta, ma = run(ref, p, seed, scheme, ids)
        zb, tb, mb = run(tst, p, seed, scheme, ids)
        d = (za - zb).abs()
        va = [valid(x, clues) for x in invert(ta, ma)]
        vb = [valid(x, clues) for x in invert(tb, mb)]
        rows.append(dict(board=i, scheme=scheme, latent_max_abs=d.max().item(), latent_mean_abs=d.mean().item(),
                         token_disagree_frac=float((ta != tb).mean()), cand_with_any_token_diff=int((ta != tb).reshape(len(ids), -1).any(1).sum()),
                         verified_ref=int(sum(va)), verified_test=int(sum(vb)),
                         verified_set_equal=bool(va == vb)))
agg = {}
for scheme, _ in groups:
    r = [x for x in rows if x['scheme'] == scheme]
    agg[scheme] = dict(boards=len(r), latent_max_abs=max(x['latent_max_abs'] for x in r),
                       latent_mean_abs=float(np.mean([x['latent_mean_abs'] for x in r])),
                       token_disagree_frac_mean=float(np.mean([x['token_disagree_frac'] for x in r])),
                       boards_with_any_verified_difference=sum(not x['verified_set_equal'] for x in r),
                       verified_ref_total=sum(x['verified_ref'] for x in r), verified_test_total=sum(x['verified_test'] for x in r))
meta = dict(checkout=root, device=device, precision=precision, torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            engine_py_sha256=__import__('hashlib').sha256(open(os.path.join(root, 'lab/engine.py'), 'rb').read()).hexdigest(),
            boards=boards, seeds='81729 + board index', utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
json.dump(dict(meta=meta, aggregate=agg, rows=rows), open(out, 'w'), indent=2)
print(json.dumps(dict(meta={k: meta[k] for k in ('device', 'precision', 'torch', 'engine_py_sha256')}, aggregate=agg), indent=1))
