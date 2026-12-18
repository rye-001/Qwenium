#!/usr/bin/env python3
"""Summarize hybrid-gate jsonl: tok/s per set and region, and each arm over copy with a
95% interval resampled over prompts. usage: hybrid_gate_sum.py OUT.jsonl..."""
import json, sys, random, collections
R = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
arms = sorted({r['arm'] for r in R}, key=lambda a: (a != 'copy', a))
REG = ['thinking', 'text', 'tool']
def rate(rows, region=None):
    if region is None: n = sum(r['n'] for r in rows); ms = sum(r['ms'] for r in rows)
    else: n = sum(r['reg_tokens'][region] for r in rows); ms = sum(r['reg_ms'][region] for r in rows)
    return (1000 * n / ms if ms else float('nan')), n
def ratio(by, arm, region=None, B=4000):
    names = [k for k in by[arm] if k in by['copy']]
    def one(pick):
        a = [r for k in pick for r in by[arm][k]]; c = [r for k in pick for r in by['copy'][k]]
        return rate(a, region)[0] / rate(c, region)[0]
    rng = random.Random(1); xs = []
    for _ in range(B):
        v = one([rng.choice(names) for _ in names])
        if v == v: xs.append(v)
    xs.sort()
    return one(names), xs[int(.025 * len(xs))], xs[int(.975 * len(xs))]
for s in sorted({r['set'] for r in R}) + ['all']:
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R:
        if s in ('all', r['set']): by[r['arm']][r['set'] + r['name']].append(r)
    for a in arms:
        rows = [r for v in by[a].values() for r in v]
        if not rows: continue
        line = '%-3s %-7s prompts %2d runs %3d tok %6d | %.1f tok/s tok/step %.2f' % (s, a, len(by[a]), len(rows), rate(rows)[1], rate(rows)[0], sum(r['n'] for r in rows) / sum(r['steps'] for r in rows))
        if a != 'copy' and 'copy' in by:
            line += ' | vs copy %.3f [%.3f, %.3f]' % ratio(by, a)
            line += ' | drafter steps %.0f%%, accepted %.2f of %.2f' % (100 * sum(r['dsteps'] for r in rows) / sum(r['steps'] for r in rows), sum(r['daccepted'] for r in rows) / max(1, sum(r['dsteps'] for r in rows)), sum(r['ddrafted'] for r in rows) / max(1, sum(r['dsteps'] for r in rows)))
        print(line)
        for i, g in enumerate(REG):
            v, n = rate(rows, i)
            if not n: continue
            line = '      %-8s tok %6d %.1f tok/s' % (g, n, v)
            if a != 'copy' and 'copy' in by and rate([r for x in by['copy'].values() for r in x], i)[1]:
                line += ' | vs copy %.3f [%.3f, %.3f]' % ratio(by, a, i)
            print(line)
