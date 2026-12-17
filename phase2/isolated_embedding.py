"""Isolate the operation M1 changes: the soft code embedding `probs @ E_k` under BF16 autocast.

Usage: python phase2/isolated_embedding.py <checkout-root> <device> <out.json>
For real boards and the real extended-sampler settings, at every level k, the same logits are turned
into an embedding twice: once inside the BF16 autocast context (what the unpatched engine does) and once
with autocast disabled (what the vendor and the M1 patch do). The FP32 embedding is carried forward, so
both are compared on identical inputs. Reports max/mean absolute difference and relative error, and
how often the hard (argmax) code differs. This measures the numerical size of M1 itself, separately from
all other BF16 noise in the transformer.
"""
import json, os, sys
root, device, out = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
os.chdir(root); sys.path.insert(0, root)
import numpy as np, torch
from lab.assets import dataset
from lab.bench import SPLITS
from lab.engine import Engine, LEVELS, settings
from lab.sudoku import CELLS, parse, string, transform

puzzles, _ = dataset()
e = Engine(device, 'bf16' if device == 'cuda' else 'fp32')
if device != 'cuda':
    e.r._use_bf16 = True  # CPU autocast emulation, as in tests/test_review.py
boards = [28, 1736, 952, 174] + SPLITS['pooled'][:12]
groups = [('varied_soft', list(range(65, 97))), ('soft_hard', list(range(97, 129)))]
per = {s: [dict(max=0.0, sum=0.0, n=0, ref_max=0.0) for _ in LEVELS] for s, _ in groups}
with torch.inference_mode():
    for i in boards:
        board = string(np.array(puzzles[i])[1 + CELLS]); p = parse(board); seed = 81729 + i
        for scheme, ids in groups:
            x, _m = zip(*(transform(p, c, seed) for c in ids))
            pref = torch.as_tensor(np.stack(x), device=e.device, dtype=torch.long)
            with e.r.autocast():
                l0, kv = e.prefix_batch(pref)
                z = torch.zeros(len(ids), 89, 256, device=e.device)
                temps, noise, hard = [a.to(e.device) for a in settings(ids, scheme)]
                perturb = []
                for c in ids:
                    r = torch.Generator().manual_seed(seed * 1009 + c * 137 + 312)
                    u = torch.rand((12, 89, 16), generator=r).clamp_(1e-6, 1 - 1e-6)
                    perturb.append(-torch.log(-torch.log(u)))
                g = torch.stack(perturb).to(e.device)
                for k, L in enumerate(LEVELS):
                    logits = l0 if k == 0 else e.expand(z, k, kv)
                    scaled = logits.float() / temps + noise * g[:, k, :L]
                    probs = scaled.softmax(-1)
                    ind = (scaled.argmax(-1, keepdim=True) == torch.arange(16, device=e.device)).float()
                    probs = torch.where(hard, ind, probs)
                    emb_bf16 = probs @ e.vq.embeddings[k].weight.float()          # unpatched: inside autocast
                    with torch.autocast(e.device.type, enabled=False):
                        emb_fp32 = probs @ e.vq.embeddings[k].weight.float()      # vendor / M1
                    d = (emb_bf16.float() - emb_fp32.float()).abs()
                    a = per[scheme][k]
                    a['max'] = max(a['max'], d.max().item()); a['sum'] += d.sum().item(); a['n'] += d.numel()
                    a['ref_max'] = max(a['ref_max'], emb_fp32.abs().max().item())
                    a['dtype_unpatched'] = str(emb_bf16.dtype)
                    z, _ = e.vq.get_next_autoregressive_input(k, z, emb_fp32)
res = {s: dict(per_level=[dict(level=k, max_abs=a['max'], mean_abs=a['sum'] / a['n'], max_abs_relative_to_max_embedding=a['max'] / a['ref_max'],
                                unpatched_dtype=a['dtype_unpatched']) for k, a in enumerate(v)],
               overall_max_abs=max(a['max'] for a in v), overall_mean_abs=sum(a['sum'] for a in v) / sum(a['n'] for a in v)) for s, v in per.items()}
meta = dict(checkout=root, device=device, torch=torch.__version__, boards=boards,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
json.dump(dict(meta=meta, result=res), open(out, 'w'), indent=1)
for s, r in res.items():
    print(s, 'overall max abs %.4g, mean abs %.4g' % (r['overall_max_abs'], r['overall_mean_abs']),
          '| max relative to embedding scale %.4g' % max(x['max_abs_relative_to_max_embedding'] for x in r['per_level']),
          '| unpatched dtype', r['per_level'][0]['unpatched_dtype'])
