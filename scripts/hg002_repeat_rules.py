"""Repeats on human reads: (1) how much of the recall gap is repeats, (2) no-retrain rules that should reduce repeat false pairs, scored offline on saved votes (hg002_zeroshot_pairs.py).
Repeat annotation = UCSC hg38 rmsk (RepeatMasker + TRF), read from /data/nirai/ref/rmsk.txt.gz; repeat share of a pair's overlap = share of the shared reference interval covered by rmsk.
Rules (K=3 neighbour ranks, tol 0.1 + 600 samples slack, same consistency as before): baseline = >=3 consistent matches with hard crowd filter (gap > 0.08).  New:
  soft  : each match weighs min(1, gap/G)  (a crowded chunk counts little, a unique chunk full)
  hub   : weight also divided by sqrt(number of different query chunks that picked the same bank chunk)
  span  : the consistent chain must cover at least SPAN samples of the query read (a repeat island is short; 12.5 samples per base)
A pair is reported when the best chain's weight sum >= T (and span ok).   usage: VOTES=... hg002_repeat_rules.py -> results/nirai_seeder_hg002_repeat_rules.txt"""
import os, sys, gzip, pickle, collections, numpy as np
d = pickle.load(open(os.environ.get('VOTES', '/data/nirai/hg002_time/zs_votes_v3.pkl'), 'rb')); votes, ext, inreg = d['votes'], d['ext'], np.array(d['inreg']); CH = d['chrom']
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_hg002_repeat_rules.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
TAG = os.environ.get('TAG', 'v3, 3x')
ch = np.array([e[0] for e in ext]); sd = np.array([e[1] for e in ext]); a = np.array([e[2] for e in ext]); b = np.array([e[3] for e in ext])
L = int(b[inreg].max()) + 10 ** 5; m = np.zeros(L + 1, np.int32)
for l in gzip.open('/data/nirai/ref/rmsk.txt.gz', 'rt'):
    c = l.split('\t')
    if c[5] == CH and int(c[7]) < L: m[int(c[6])] += 1; m[int(c[7])] -= 1
cum = np.r_[0, np.cumsum(np.minimum(np.cumsum(m)[:-1] if False else (np.cumsum(m) > 0), 1))]
def repshare(lo, hi): lo, hi = max(0, int(lo)), min(L, int(hi)); return (cum[hi] - cum[lo]) / max(1, hi - lo)
reg = np.flatnonzero(inreg); tp = {}
for k, i in enumerate(reg):
    js = reg[:k]; ok = (sd[js] == sd[i]) & (ch[js] == ch[i]) & (np.minimum(b[js], b[i]) - np.maximum(a[js], a[i]) > 0)
    for j in js[ok]: tp[(int(i), int(j))] = (int(min(b[i], b[j]) - max(a[i], a[j])), repshare(max(a[i], a[j]), min(b[i], b[j])))
P(f'\n=== repeat rules on saved votes ({TAG}), region {CH}: reads {len(ext)}, region reads {int(inreg.sum())}, true region pairs {len(tp)}; genome share in rmsk on {CH} {100*cum[-1]/L:.1f}% ===')
reps = np.array([v[1] for v in tp.values()]); lens = np.array([v[0] for v in tp.values()])
P('true pairs by repeat share of their overlap (<0.1 / 0.1-0.5 / >=0.5), for overlaps >= 2 kb: ' + ' / '.join(f'{int(((reps >= lo) & (reps < hi) & (lens >= 2000)).sum())}' for lo, hi in ((0, .1), (.1, .5), (.5, 1.01))))
hubc = collections.Counter()
for i, tg in votes.items():
    for j, vv in tg.items():
        for r in vv:
            if r[2] < 3: hubc[(j, int(r[1]) // 500)] += 1
def chain(v, W, tol=0.1, slack=600):
    best = (0.0, 0)
    for x in range(len(v)):
        used = {v[x][0]: W[x]}; lo = hi = v[x][0]
        for y in range(x + 1, len(v)):
            di, dj = v[y][0] - v[x][0], v[y][1] - v[x][1]
            if di > 0 and dj > 0 and abs(dj - di) <= tol * di + slack: used[v[y][0]] = max(used.get(v[y][0], 0), W[y]); hi = max(hi, v[y][0])
        w = sum(used.values())
        if w > best[0]: best = (w, hi - lo)
    return best
def run(G, hub, T, SPAN):
    rep = set()
    for i, tg in votes.items():
        for j, vv in tg.items():
            u = sorted({(int(r[0]), int(r[1])): r for r in vv if r[2] < 3}.values(), key=lambda r: (r[0], r[1]))
            if len(u) < 3: continue
            W = [(1.0 if G == 0 and r[4] > 0.08 else 0.0 if G == 0 else min(1.0, r[4] / G)) / (np.sqrt(hubc[(j, int(r[1]) // 500)]) if hub else 1) for r in u]
            w, sp = chain([(int(r[0]), int(r[1])) for r in u], W)
            if w >= T and sp >= SPAN: rep.add((i, j))
    return rep
bins = [(300, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]
def report(tag, R):
    if not R: P(f'{tag}: nothing reported'); return
    pr = np.mean([(ch[i] == ch[j]) and (sd[i] == sd[j]) and min(b[i], b[j]) - max(a[i], a[j]) >= 100 for i, j in R])
    rc = [100 * np.mean([k in R for k, v in tp.items() if lo <= v[0] < hi]) for lo, hi in bins]
    big = [(k in R, v[1]) for k, v in tp.items() if v[0] >= 2000]; lowr = np.mean([x for x, r in big if r < .1]); hir = np.mean([x for x, r in big if r >= .5]) if any(r >= .5 for _, r in big) else float('nan')
    P(f'{tag}: reported {len(R):>6} precision {100*pr:5.1f}% | recall 300-500 {rc[0]:.1f} 500-1k {rc[1]:.1f} 1-2k {rc[2]:.1f} 2-4k {rc[3]:.1f} 4k+ {rc[4]:.1f} | >=2kb pairs: repeat-poor (<10% rmsk) {100*lowr:.1f}%, repeat-rich (>=50%) {100*hir:.1f}%')
report('baseline hard crowd 0.08, V=3 ', run(0, False, 3, 0))
for G in (0.08, 0.15):
    for hub in (False, True):
        for T in (1.5, 2.0, 3.0):
            for SPAN in (0, 4000, 8000, 16000): report(f'soft G={G} hub={int(hub)} T={T} span>={SPAN}', run(G, hub, T, SPAN))
for T in (3,):
    for SPAN in (4000, 8000, 16000): report(f'hard crowd 0.08 V={T} span>={SPAN}', run(0, False, T, SPAN))
P('REPEATRULES_DONE')
