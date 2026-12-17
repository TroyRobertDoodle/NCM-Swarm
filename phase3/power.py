"""Power analysis for the Phase 3 criteria. Pure numpy/stdlib. Usage: python phase3/power.py <out.json>
Inputs come only from already-used data (Phase 1/2): pooled 320 boards, neural 33 = 316/320, classical 256 = 314/320,
discordant boards 5 (neural only) and 3 (classical only). No held-out board is involved."""
import json, math, sys
import numpy as np

SEED = 20261217
rng = np.random.default_rng(SEED)


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def binom_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def c1_power(n, p, reps=20000):
    k = rng.binomial(n, p, reps)
    ok = sum(1 for x in k if wilson(int(x), n)[0] >= 0.95 and x / n >= 0.97)
    return ok / reps


def mcnemar_power(n, p10, p01, alpha, reps=4000):
    hit = 0
    for _ in range(reps):
        cnt = rng.multinomial(n, [p10, p01, 1 - p10 - p01])
        if binom_two_sided(int(cnt[0]), int(cnt[1])) < alpha and cnt[0] > cnt[1]:
            hit += 1
    return hit / reps


out = dict(seed=SEED, c1={}, c2={}, c4={})
for n in (320, 1000, 2000):
    out['c1'][str(n)] = {f'{p:.4f}': c1_power(n, p) for p in (0.9875, 0.98, 0.975, 0.97, 0.965, 0.96)}
disc = 0.025  # observed discordant fraction on the pooled boards (8/320)
for n in (1360, 2000, 4000, 8000):
    out['c2'][str(n)] = {}
    for d in (0.003, 0.006, 0.01, 0.015):  # true difference in solve rate (neural minus classical)
        p10, p01 = (disc + d) / 2, (disc - d) / 2
        out['c2'][str(n)][f'diff={d}'] = dict(alpha_0_05=mcnemar_power(n, p10, p01, 0.05), alpha_0_025=mcnemar_power(n, p10, p01, 0.025))
# C4: neural 33 vs neural 1 on pooled boards: 316 vs 289 solved; assume discordance 27 one-way + 3 other-way
for n in (2000,):
    p10, p01 = 30 / 320, 3 / 320
    out['c4'][str(n)] = dict(alpha_0_025=mcnemar_power(n, p10, p01, 0.025))
open(sys.argv[1], 'w', newline='\n').write(json.dumps(out, indent=1))
print('C1 power by n and true solve rate (needs lower Wilson bound >= 95% and point >= 97%):')
for n, r in out['c1'].items(): print(' n=%s' % n, {k: round(v, 3) for k, v in r.items()})
print('C2 power by n and true difference (discordant fraction 2.5%):')
for n, r in out['c2'].items(): print(' n=%s' % n, {k: (round(v['alpha_0_05'], 2), round(v['alpha_0_025'], 2)) for k, v in r.items()})
print('C4', out['c4'])
