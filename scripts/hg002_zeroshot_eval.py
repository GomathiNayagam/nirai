"""Offline scoring of saved HG002 votes (hg002_zeroshot_pairs.py) under many pair rules.  Rule = K (neighbour ranks used), floor (minimum similarity), crowd d (drop a query chunk when its 10th neighbour is within d of its best; 0 = off),
(tol, slack) offset check, V (consistent matches needed), LMAX (a target read may collect at most this many pairs per query read: 0 = off, else keep best-voted LMAX).  Truth = aligned extents (same chrom+strand, overlap >= 100 bases);
recall over pairs of region reads.  usage: hg002_zeroshot_eval.py -> results/nirai_seeder_hg002_zeroshot.txt"""
import os, sys, pickle, itertools, numpy as np
d = pickle.load(open(os.environ.get('VOTES', '/data/nirai/hg002_time/zs_votes.pkl'), 'rb')); votes, ext, inreg = d['votes'], d['ext'], np.array(d['inreg']); CH = d['chrom']
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_hg002_zeroshot.txt'), 'a'); P0 = None
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
ch = np.array([e[0] for e in ext]); sd = np.array([e[1] for e in ext]); a = np.array([e[2] for e in ext]); b = np.array([e[3] for e in ext])
def consistent(v, tol, slack):
    v = sorted(set(v)); best = 0
    for x in range(len(v)):
        c = 1
        for y in range(x + 1, len(v)):
            di, dj = v[y][0] - v[x][0], v[y][1] - v[x][1]
            if di > 0 and dj > 0 and abs(dj - di) <= tol * di + slack: c += 1
        best = max(best, c)
    return best
reg = np.flatnonzero(inreg); tp = {}
for k, i in enumerate(reg):
    js = reg[:k]; ok = (sd[js] == sd[i]) & (ch[js] == ch[i]) & (np.minimum(b[js], b[i]) - np.maximum(a[js], a[i]) > 0)
    for j in js[ok]: tp[(int(i), int(j))] = int(min(b[i], b[j]) - max(a[i], a[j]))
bins = [(300, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]
P(f'\\n=== offline rules on saved votes, region {CH}: reads {len(ext)}, region reads {int(inreg.sum())}, true same-strand pairs among region reads {len(tp)} ===')
def run(K, floor, crowd, tol, slack, V, LMAX):
    rep = []
    for i, tg in votes.items():
        cand = []
        for j, vv in tg.items():
            u = [(ci, cj) for ci, cj, rk, sim, gap in vv if rk < K and sim >= floor and (crowd == 0 or gap > crowd)]
            if len(u) >= V:
                c = consistent(u, tol, slack)
                if c >= V: cand.append((c, j))
        if LMAX and len(cand) > LMAX: cand = sorted(cand, reverse=True)[:LMAX]
        rep += [(i, j) for _, j in cand]
    R = set(rep)
    if not R: return None
    pr = np.mean([(ch[i] == ch[j]) and (sd[i] == sd[j]) and min(b[i], b[j]) - max(a[i], a[j]) >= 100 for i, j in R])
    rc = [100 * np.mean([p in R for p, o in tp.items() if lo <= o < hi]) if any(lo <= o < hi for o in tp.values()) else float('nan') for lo, hi in bins]
    return len(R), 100 * pr, rc
for K, floor, crowd, (tol, slack), V, LMAX in itertools.product((3,), (0, .9, .95), (0, .08), ((.1, 600), (.05, 200)), (3, 5), (0, 5)):
    r = run(K, floor, crowd, tol, slack, V, LMAX)
    if r: P(f'K={K} floor={floor} crowd={crowd} tol={tol} slack={slack} V={V} LMAX={LMAX}: reported {r[0]} precision {r[1]:.1f}% | recall 300-500 {r[2][0]:.1f} 500-1k {r[2][1]:.1f} 1-2k {r[2][2]:.1f} 2-4k {r[2][3]:.1f} 4k+ {r[2][4]:.1f}')
P('EVAL_DONE')
