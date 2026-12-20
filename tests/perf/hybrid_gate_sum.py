#!/usr/bin/env python3
"""Summarize hybrid-gate jsonl (numbers only).

usage: hybrid_gate_sum.py [--ref ARM] [--sets AB|C|ABC] [--reply N] OUT.jsonl...

Per arm: tok/s, tokens/step, ms/step, acceptance (all guesses, and the drafter's
own), then the same per region (thinking, text, tool call); ratios to --ref with
95% intervals resampled over conversations; the head's extra prefill, and the
ratio for a whole request (prefill + a reply of N tokens at the arm's rate).
"""
import json, sys, random, collections, argparse

ap = argparse.ArgumentParser()
ap.add_argument('--ref', default='copy')
ap.add_argument('--sets', default='ABC')
ap.add_argument('--reply', type=int, default=600)
ap.add_argument('files', nargs='+')
a = ap.parse_args()
rows = [json.loads(l) for f in a.files for l in open(f)]
runs = [r for r in rows if r.get('kind', 'run') == 'run' and r['set'] in a.sets]
prep = {(r['set'], r['name']): r for r in rows if r.get('kind') == 'prepare'}
arms = sorted({r['arm'] for r in runs}, key=lambda x: (x != 'copy', x))
REG = ['thinking', 'text', 'tool']
by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in runs: by[r['arm']][(r['set'], r['name'])].append(r)

def rate(rs, reg=None):
    n = sum(r['n'] if reg is None else r['reg_tokens'][reg] for r in rs)
    ms = sum(r['ms'] if reg is None else r['reg_ms'][reg] for r in rs)
    return (1000 * n / ms if ms else float('nan')), n

def prefill_ms(arm, key, rs):
    """Whole-prompt prefill of one conversation for this arm: head + tail. The
    "on" lane carries the MTP head's catch-up; only an mtp arm pays for it."""
    p = prep.get(key)
    if not p or not rs: return None
    mtp = arm.startswith('mtp') or arm.startswith('calib.mtp')
    off = arm == 'copy'
    head = p['off_ms'] if off else p['on_ms'] - (0 if mtp else p['on_catchup_ms'])
    tail = sum(r['runup_ms'] - (0 if (mtp or off) else r['runup_catchup_ms']) for r in rs) / len(rs)
    return head + tail

def boot(fn, names, B=4000):
    rng = random.Random(1); xs = []
    for _ in range(B):
        v = fn([rng.choice(names) for _ in names])
        if v == v: xs.append(v)
    xs.sort()
    return fn(names), xs[int(.025 * len(xs))], xs[int(.975 * len(xs))]

def ratio(arm, ref, reg=None, whole=False):
    names = [k for k in by[arm] if k in by[ref]]
    def one(pick):
        A = [r for k in pick for r in by[arm][k]]; R = [r for k in pick for r in by[ref][k]]
        if not whole: return rate(A, reg)[0] / rate(R, reg)[0]
        ta = tr = 0
        for k in pick:
            pa, pr = prefill_ms(arm, k, by[arm][k]), prefill_ms(ref, k, by[ref][k])
            if pa is None or pr is None: return float('nan')
            ta += pa + a.reply / rate(by[arm][k])[0] * 1000
            tr += pr + a.reply / rate(by[ref][k])[0] * 1000
        return tr / ta   # time ratio inverted: > 1 means the arm is faster
    return boot(one, names) if names else (float('nan'),) * 3

for s in a.sets if len(a.sets) == 1 else [a.sets]:
    print('=== sets %s, %d conversations, ref %s' % (s, len({k for v in by.values() for k in v}), a.ref))
    for arm in arms:
        rs = [r for v in by[arm].values() for r in v]
        if not rs: continue
        ts = sum(r['steps'] for r in rs); ms = sum(r['ms'] for r in rs)
        dr = sum(r['ddrafted'] + r['cdrafted'] for r in rs); ac = sum(r['daccepted'] + r['caccepted'] for r in rs)
        dd = sum(r['ddrafted'] for r in rs); da = sum(r['daccepted'] for r in rs)
        line = '%-40s runs %3d tok %6d | %.1f tok/s  %.2f tok/step  %.1f ms/step | accept %.3f (drafter %.3f of %d)' % (
            arm, len(rs), rate(rs)[1], rate(rs)[0], rate(rs)[1] / ts, ms / ts, ac / max(1, dr), da / max(1, dd), dd)
        if arm != a.ref and a.ref in by:
            line += ' | vs %s %.3f [%.3f, %.3f]' % ((a.ref,) + ratio(arm, a.ref))
        print(line)
        if arm != a.ref and a.ref in by:
            w = ratio(arm, a.ref, whole=True)
            if w[0] == w[0]: print('%-40s whole request (prefill + %d tokens) %.3f [%.3f, %.3f]' % ('', a.reply, *w))
        for i, g in enumerate(REG):
            v, n = rate(rs, i)
            if not n: continue
            st = sum(r['reg_steps'][i] for r in rs); d_ = sum(r['reg_drafted'][i] for r in rs); a_ = sum(r['reg_accepted'][i] for r in rs)
            l2 = '    %-8s tok %6d %.1f tok/s %.2f tok/step accept %.3f' % (g, n, v, n / max(1, st), a_ / max(1, d_))
            if arm != a.ref and a.ref in by and rate([r for x in by[a.ref].values() for r in x], i)[1]:
                l2 += ' | vs %s %.3f [%.3f, %.3f]' % ((a.ref,) + ratio(arm, a.ref, i))
            print(l2)
mt = [p for p in prep.values() if p['set'] in a.sets and p['on_catchup_ms'] > 0]
if mt:
    tok = sum(p['head'] for p in mt)
    print('MTP head prefill: %.1f s over %d head tokens (%.0f us/token), %.1f%% of the prefill of the same tokens' % (
        sum(p['on_catchup_ms'] for p in mt) / 1e3, tok, 1e3 * sum(p['on_catchup_ms'] for p in mt) / tok,
        100 * sum(p['on_catchup_ms'] for p in mt) / sum(p['off_ms'] for p in mt)))
