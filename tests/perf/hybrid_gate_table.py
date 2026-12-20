#!/usr/bin/env python3
"""A 3 x 7 acceptance table from a hybrid-gate calibration file ("depth bucket hit n"
lines). Cells with fewer than MIN guesses take the value of the nearest cell below
them in the same row that has enough, else the fallback file's. usage:
hybrid_gate_table.py CALIB [FALLBACK] [MIN]   -> 21 numbers, one row per line (stderr: counts)"""
import sys
MIN = int(sys.argv[3]) if len(sys.argv) > 3 else 40
hit = [[0] * 7 for _ in range(3)]; n = [[0] * 7 for _ in range(3)]
for l in open(sys.argv[1]):
    d, b, h, c = map(int, l.split()); hit[d][b] += h; n[d][b] += c
fb = [list(map(float, l.split())) for l in open(sys.argv[2])] if len(sys.argv) > 2 else None
for d in range(3):
    row = []
    for b in range(7):
        if n[d][b] >= MIN: v = hit[d][b] / n[d][b]
        else:
            src = [hit[d][k] / n[d][k] for k in range(b - 1, -1, -1) if n[d][k] >= MIN]
            v = src[0] if src else (fb[d][b] if fb else 0.5)
        row.append(v)
    for b in range(1, 7): row[b] = max(row[b], row[b - 1])   # a surer guess is never worse
    print(' '.join('%.3f' % v for v in row))
    print(d, 'n', n[d], file=sys.stderr)
